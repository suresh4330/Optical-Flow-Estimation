"""Single-command automated optical flow benchmark orchestrator for Google Colab T4.

Workflow (non-destructive, idempotent, preserves trained weights and partial archives):
  1. Resolve and create storage directories; verify GPU, CUDA, and free disk space.
  2. Read-only audit of existing Hybrid checkpoint (default `pilot_2048/best.pt`) & PWC-Net weights.
  3. Idempotent FlyingChairs check -> single CRC check (or Range resume) -> extract -> split manifest.
  4. Run held-out FlyingChairs val512 benchmark (`indices 128..639`; excludes pilot 128).
  5. Detect (and optionally resume/extract) MPI-Sintel & KITTI 2015 and benchmark them honestly.
  6. Generate Markdown, LaTeX, CSV tables, Wilcoxon stats, failure cases, and plots for ALL runs.
  7. Render qualitative flow comparison grids & diverging ΔEPE maps for top failure/improvement cases.
  8. Package a lightweight commit-safe export bundle (+ `.zip`) under Google Drive `results/`.
"""

from __future__ import annotations

import json
import logging
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from flowbench.cli import generate_report_for_run
from flowbench.config import PathsConfig, load_yaml, resolve_paths
from flowbench.data.base import build_dataset
from flowbench.data.dataset_prep import ensure_kitti_ready, ensure_sintel_ready
from flowbench.data.flying_chairs import FlyingChairsDataset
from flowbench.data.flying_chairs_prep import (
    OFFICIAL_FLYING_CHAIRS_ZIP_URL,
    is_flying_chairs_extracted,
    prepare_flying_chairs_from_zip,
    verify_zip_integrity,
)
from flowbench.device import diagnose_cuda_environment, format_cuda_diagnosis
from flowbench.evaluation.runner import run_benchmark_suite
from flowbench.exceptions import CheckpointMismatchError, DeviceUnavailableError
from flowbench.io.download import download_with_resume, probe_remote_size
from flowbench.methods.base import create_estimator
from flowbench.methods.hybrid.estimator import audit_hybrid_checkpoint
from flowbench.reproducibility import collect_environment_info, compute_sha256
from flowbench.visualization.comparisons import plot_delta_epe_map, plot_qualitative_grid

logger = logging.getLogger(__name__)


def _free_gb(path: Path) -> float | None:
    cur = path
    while not cur.exists() and cur != cur.parent:
        cur = cur.parent
    if not cur.exists():
        return None
    return round(shutil.disk_usage(cur).free / 1e9, 2)


def _resolve_weight_path(raw: str | Path, weights_root: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (weights_root / p)


def _export_flying_chairs_split_manifests(data_root: Path, results_root: Path) -> dict[str, Any]:
    fc_data = data_root / "FlyingChairs_release" / "data"
    fc_split = data_root / "FlyingChairs_release" / "FlyingChairs_train_val.txt"
    ds_all = FlyingChairsDataset(fc_data, split_file=fc_split, split="val")
    ds_pilot128 = FlyingChairsDataset(fc_data, split_file=fc_split, split="val", start_index=0, max_samples=128)
    ds_heldout512 = FlyingChairsDataset(fc_data, split_file=fc_split, split="val", start_index=128, max_samples=512)

    ids_all = ds_all.sample_ids()
    ids_128 = ds_pilot128.sample_ids()
    ids_512 = ds_heldout512.sample_ids()
    if len(ids_all) != 640:
        raise RuntimeError(f"Expected 640 official FlyingChairs val pairs, got {len(ids_all)}.")
    if not set(ids_128).isdisjoint(set(ids_512)):
        raise RuntimeError("Overlap detected between pilot 128 and held-out 512 val IDs!")
    if ids_128 + ids_512 != ids_all:
        raise RuntimeError("Partition pilot128 + heldout512 does not match full 640 official val IDs!")

    splits_dir = results_root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    p128 = splits_dir / "flying_chairs_val_pilot128_ids.txt"
    p512 = splits_dir / "flying_chairs_val_heldout512_ids.txt"
    p128.write_text("\n".join(ids_128) + "\n", encoding="utf-8")
    p512.write_text("\n".join(ids_512) + "\n", encoding="utf-8")
    return {
        "pilot128_file": str(p128),
        "heldout512_file": str(p512),
        "pilot128": ds_pilot128.manifest_summary(),
        "heldout512": ds_heldout512.manifest_summary(),
    }


def _ensure_flying_chairs_ready(
    data_root: Path,
    zip_path: Path,
    *,
    allow_download: bool,
    max_retries: int,
    timeout_s: int,
) -> dict[str, Any]:
    fc_dir = data_root / "FlyingChairs_release"
    status = is_flying_chairs_extracted(fc_dir)
    if status["ready"]:
        logger.info("FlyingChairs already extracted and verified — skipping download/extraction.")
        return {"ready": True, "action": "already_extracted", "verification": status}

    local_bytes = zip_path.stat().st_size if zip_path.is_file() else 0
    probe = probe_remote_size(OFFICIAL_FLYING_CHAIRS_ZIP_URL, timeout_s=min(timeout_s, 30))
    remote_bytes = probe.get("total_bytes")
    logger.info(
        "FlyingChairs status: local_zip=%.2f GB (%d B), remote=%s, free_space=%.2f GB, accept_ranges=%s",
        local_bytes / 1e9,
        local_bytes,
        f"{remote_bytes / 1e9:.2f} GB" if remote_bytes else "unknown",
        _free_gb(zip_path.parent) or -1.0,
        probe.get("accept_ranges"),
    )

    crc_already_verified = False
    need_resume = True
    if zip_path.is_file() and remote_bytes is not None and local_bytes == remote_bytes:
        logger.info("ZIP size matches remote — running single CRC integrity scan before extraction...")
        verify_zip_integrity(zip_path, check_crc=True)
        crc_already_verified = True
        need_resume = False

    dl_report: dict[str, Any] | None = None
    if need_resume:
        if not allow_download:
            return {
                "ready": False,
                "action": "skipped_missing",
                "reason": (
                    f"FlyingChairs not extracted at '{fc_dir}', archive incomplete/missing at '{zip_path}' "
                    f"({local_bytes / 1e9:.2f} GB), and download is disabled."
                ),
            }
        dl_report = download_with_resume(
            OFFICIAL_FLYING_CHAIRS_ZIP_URL,
            zip_path,
            use_part_suffix=False,
            timeout_s=timeout_s,
            max_retries=max_retries,
            backoff_s=2.0,
            max_backoff_s=60.0,
            allow_restart_on_200=False,
            check_free_space=True,
        )

    # Pass verify_crc=False ONLY when verify_zip_integrity(check_crc=True) literally just passed above.
    prep_report = prepare_flying_chairs_from_zip(
        zip_path,
        fc_dir,
        download_split_file=True,
        verify_crc=(not crc_already_verified),
        check_free_space=True,
    )
    final_status = is_flying_chairs_extracted(fc_dir)
    if not final_status["ready"]:
        raise RuntimeError(f"FlyingChairs post-extraction verification failed: {final_status}")
    return {
        "ready": True,
        "action": "prepared",
        "download": dl_report,
        "preparation": prep_report,
        "verification": final_status,
    }


def _render_qualitative_for_run(
    run_dir: Path,
    *,
    project_root: Path,
    datasets_cfg_path: Path,
    paths: PathsConfig,
    hybrid_ckpt_path: Path,
    pwc_weights_path: Path,
    only_methods: list[str] | None = None,
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")

    tables_dir = run_dir / "report_assets" / "tables"
    vis_root = run_dir / "report_assets" / "figures" / "qualitative"
    ds_yaml = load_yaml(datasets_cfg_path)
    saved: list[str] = []

    fail_csvs = sorted(tables_dir.glob("*_failure_cases.csv"))
    if not fail_csvs:
        return saved

    specs: list[tuple[str, str, str | None, str, dict[str, Any] | None]] = [
        ("Farneback", "configs/methods/farneback.yaml", "large_motion", "cpu", None),
        ("DIS-Med", "configs/methods/dis.yaml", "medium", "cpu", None),
        ("RAFT-S", "configs/methods/raft.yaml", "raft_small_zero_shot", "auto", {"allow_download": False}),
        ("RAFT-L", "configs/methods/raft.yaml", "raft_large_zero_shot", "auto", {"allow_download": False}),
        (
            "PWC-Net",
            "configs/methods/pwc_net.yaml",
            None,
            "auto",
            {"weights_filename": str(pwc_weights_path), "allow_download": False, "allow_random_init": False},
        ),
        (
            "Hybrid",
            "configs/methods/hybrid_dis_cnn.yaml",
            None,
            "auto",
            {
                "checkpoint_filename": str(hybrid_ckpt_path),
                "use_checkpoint_config": True,
                "allow_random_init": False,
            },
        ),
    ]
    if only_methods:
        allowed_lower = {m.lower() for m in only_methods}
        specs = [
            s
            for s in specs
            if (
                ("farneback" in s[0].lower() and any("farneback" in a for a in allowed_lower))
                or ("dis" in s[0].lower() and any("dis" in a for a in allowed_lower))
                or ("raft-s" in s[0].lower() and any("raft_small" in a for a in allowed_lower))
                or ("raft-l" in s[0].lower() and any("raft_large" in a for a in allowed_lower))
                or ("pwc" in s[0].lower() and any("pwc" in a for a in allowed_lower))
                or ("hybrid" in s[0].lower() and any("hybrid" in a for a in allowed_lower))
            )
        ]

    ests: dict[str, Any] = {}
    for label, cfg_rel, variant, dev, ov in specs:
        try:
            est = create_estimator(
                project_root / cfg_rel,
                variant=variant,
                device=dev,
                paths=paths,
                param_overrides=ov,
            )
            est.prepare()
            ests[label] = est
        except Exception as exc:
            logger.info("Skipping %s in qualitative grid: %s", label, exc)

    if not ests:
        return saved

    for fail_csv in fail_csvs:
        ds_name = fail_csv.name.replace("_failure_cases.csv", "")
        df = pd.read_csv(fail_csv, dtype={"sample_id": str, "sequence": str})
        if df.empty or "sample_id" not in df.columns:
            continue

        chosen: list[tuple[str, str]] = []
        seen_ids: set[str] = set()
        for cat in ("best_improvements", "worst_regressions", "worst_aepe"):
            sub = df[df["category"] == cat]
            if not sub.empty:
                sid = str(sub.iloc[0]["sample_id"])
                if sid not in seen_ids:
                    chosen.append((cat, sid))
                    seen_ids.add(sid)
        if not chosen:
            continue

        split = "val" if ds_name == "flying_chairs" else "all"
        try:
            ds = build_dataset(ds_name, paths.data_root, ds_yaml, split=split)
        except Exception as exc:
            logger.warning("Skipping qualitative render for '%s': %s", ds_name, exc)
            continue

        id_to_idx: dict[str, int] = {}
        if hasattr(ds, "sample_ids"):
            id_to_idx = {sid: i for i, sid in enumerate(ds.sample_ids())}
        elif hasattr(ds, "_entries"):
            id_to_idx = {e.sample_id: i for i, e in enumerate(ds._entries)}

        ds_vis_dir = vis_root / ds_name
        for cat, sid in chosen:
            if sid not in id_to_idx:
                continue
            sample = ds[id_to_idx[sid]]
            preds = {lbl: est.predict(sample.img1, sample.img2).flow for lbl, est in ests.items()}
            g_path = ds_vis_dir / f"{cat}_{sid}.png"
            plot_qualitative_grid(
                sample.img1,
                sample.flow_gt,
                sample.valid_mask,
                preds,
                g_path,
                title=f"{ds_name} — {cat} ({sid})",
            )
            saved.append(str(g_path))
            if "DIS-Med" in preds and "Hybrid" in preds:
                d_path = ds_vis_dir / f"delta_{cat}_{sid}.png"
                plot_delta_epe_map(
                    sample.img1,
                    sample.flow_gt,
                    sample.valid_mask,
                    preds["DIS-Med"],
                    preds["Hybrid"],
                    d_path,
                )
                saved.append(str(d_path))
    return saved


def _create_export_bundle(
    run_dirs: list[Path],
    results_root: Path,
    summary_payload: dict[str, Any],
    *,
    timestamp: str,
) -> dict[str, str]:
    """Copy ONLY lightweight commit-safe artifacts into Drive export bundle + zip."""
    bundle_dir = results_root / "export_bundle" / f"fb_{timestamp}"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    allowed_suffixes = {".json", ".csv", ".md", ".tex", ".png", ".txt"}

    splits_dir = results_root / "splits"
    if splits_dir.is_dir():
        dst_splits = bundle_dir / "splits"
        dst_splits.mkdir(parents=True, exist_ok=True)
        for item in sorted(splits_dir.iterdir()):
            if item.is_file() and item.suffix.lower() in allowed_suffixes:
                shutil.copy2(item, dst_splits / item.name)

    for run_dir in run_dirs:
        dst_run = bundle_dir / "runs" / run_dir.name
        dst_run.mkdir(parents=True, exist_ok=True)
        for top_name in ("run_manifest.json", "summary_metrics.json", "per_pair_metrics.csv"):
            src = run_dir / top_name
            if src.is_file():
                shutil.copy2(src, dst_run / top_name)
        assets_dir = run_dir / "report_assets"
        if assets_dir.is_dir():
            for src in sorted(assets_dir.rglob("*")):
                if src.is_file() and src.suffix.lower() in allowed_suffixes:
                    rel = src.relative_to(assets_dir)
                    dst = dst_run / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)

    (bundle_dir / "EXPORT_SUMMARY.json").write_text(
        json.dumps(summary_payload, indent=2, default=str), encoding="utf-8"
    )
    readme_lines = [
        "# FlowBench Verified Export Bundle",
        "",
        f"- **Timestamp (UTC):** `{timestamp}`",
        f"- **Overall Status:** `{summary_payload.get('overall_status')}`",
        f"- **GPU:** `{summary_payload.get('environment', {}).get('hardware', {}).get('gpu_name')}`",
        f"- **Hybrid Checkpoint SHA-256:** `{(summary_payload.get('hybrid_checkpoint') or {}).get('sha256')}`",
        "",
        "Contains **only** lightweight commit-safe files (JSON manifests, CSV/MD/LaTeX tables, PNG figures, split ID lists). ",
        "Contains **zero** model checkpoints (`.pt`/`.pth`), **zero** raw datasets, and **zero** credentials.",
    ]
    (bundle_dir / "EXPORT_README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

    zip_out = results_root / "export_bundle" / f"flowbench_export_{timestamp}.zip"
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src in sorted(bundle_dir.rglob("*")):
            if src.is_file():
                zf.write(src, src.relative_to(bundle_dir.parent))
    return {"bundle_dir": str(bundle_dir), "bundle_zip": str(zip_out)}


def run_colab_benchmark_pipeline(
    *,
    project_root: str | Path,
    data_root: str | Path | None = None,
    weights_root: str | Path | None = None,
    cache_root: str | Path | None = None,
    results_root: str | Path | None = None,
    datasets_config: str | Path = Path("configs/datasets.yaml"),
    hybrid_checkpoint: str | Path = Path("hybrid_runs/pilot_2048/best.pt"),
    pwc_weights: str | Path = Path("pwc_net/network-default.pytorch"),
    flying_chairs_zip: str | Path = Path("/content/FlyingChairs.zip"),
    skip_flying_chairs: bool = False,
    download_flying_chairs: bool = True,
    download_optional_datasets: bool = False,
    skip_sintel_kitti: bool = False,
    remove_optional_zips_after_verify: bool = False,
    skip_qualitative: bool = False,
    skip_export_bundle: bool = False,
    allow_download_for_raft: bool = True,
    allow_cpu: bool = False,
    max_samples: int | None = None,
    only_methods: list[str] | None = None,
    max_retries: int = 30,
    timeout_s: int = 120,
) -> dict[str, Any]:
    """Run the full reproducible benchmark workflow end-to-end without retraining."""
    root = Path(project_root).resolve()
    ds_cfg_path = Path(datasets_config)
    if not ds_cfg_path.is_absolute():
        ds_cfg_path = root / ds_cfg_path

    paths = resolve_paths(
        root,
        data_root=data_root,
        weights_root=weights_root,
        cache_root=cache_root,
        results_root=results_root,
    )
    for d in (paths.data_root, paths.cache_root, paths.weights_root, paths.results_root):
        d.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    env = collect_environment_info()
    cuda_diag = diagnose_cuda_environment(verify_tensor_op=True)
    cuda_ok = bool(cuda_diag["cuda_available"])
    if not cuda_ok and not allow_cpu:
        raise DeviceUnavailableError(
            "CUDA GPU is NOT available. " + format_cuda_diagnosis(cuda_diag)
        )
    if not cuda_ok and allow_cpu:
        logger.warning("Running in CPU mode (--allow-cpu). %s", format_cuda_diagnosis(cuda_diag))
    logger.info(
        "Environment verified | GPU=%s | CUDA=%s | Diag=%s | Free disk: data=%.2f GB, weights=%.2f GB, results=%.2f GB",
        env["hardware"]["gpu_name"] or "CPU-only",
        env["hardware"]["cuda_version"],
        cuda_diag["diagnosis"],
        _free_gb(paths.data_root) or -1.0,
        _free_gb(paths.weights_root) or -1.0,
        _free_gb(paths.results_root) or -1.0,
    )

    # 1. Read-only audit of existing trained Hybrid checkpoint & optional PWC-Net weights.
    hybrid_ckpt_path = _resolve_weight_path(hybrid_checkpoint, paths.weights_root)
    pwc_weights_path = _resolve_weight_path(pwc_weights, paths.weights_root)

    hybrid_audit = audit_hybrid_checkpoint(hybrid_ckpt_path, weights_root=paths.weights_root)
    logger.info(
        "Hybrid checkpoint VERIFIED (read-only): %s (%.2f MB, sha256=%s, epoch=%s, best_val_aepe=%s, params=%d)",
        hybrid_audit["path"],
        hybrid_audit["size_mb"],
        hybrid_audit["sha256"][:16] + "...",
        hybrid_audit["epoch"],
        hybrid_audit["best_val_aepe"],
        hybrid_audit["total_params"],
    )

    pwc_status: dict[str, Any]
    if pwc_weights_path.is_file():
        pwc_status = {
            "found": True,
            "path": str(pwc_weights_path),
            "sha256": compute_sha256(pwc_weights_path),
            "allow_download": False,
            "allow_random_init": False,
        }
        logger.info("PWC-Net weights FOUND: %s (sha256=%s)", pwc_weights_path, pwc_status["sha256"][:16] + "...")
    else:
        pwc_status = {
            "found": False,
            "path": str(pwc_weights_path),
            "allow_download": False,
            "allow_random_init": False,
            "note": "Skipped honestly (allow_download=false, never randomly initialized).",
        }
        logger.warning("PWC-Net weights MISSING at '%s' — will be skipped honestly.", pwc_weights_path)

    global_overrides = {"allow_download": True} if allow_download_for_raft else None
    method_overrides = {
        "hybrid_dis_cnn": {"checkpoint_filename": str(hybrid_ckpt_path)},
        "pwc_net": {"weights_filename": str(pwc_weights_path)},
    }
    train_csv_cand = hybrid_ckpt_path.parent / "training_log.csv"
    training_csv = train_csv_cand if train_csv_cand.is_file() else None

    stage_errors: list[dict[str, str]] = []
    dataset_prep_reports: dict[str, Any] = {}
    run_dirs: list[Path] = []
    report_indices: list[dict[str, Any]] = []
    qualitative_files: list[str] = []
    split_manifest: dict[str, Any] | None = None

    # 2. Primary held-out FlyingChairs val512 benchmark.
    if not skip_flying_chairs:
        try:
            fc_prep = _ensure_flying_chairs_ready(
                paths.data_root,
                Path(flying_chairs_zip),
                allow_download=download_flying_chairs,
                max_retries=max_retries,
                timeout_s=timeout_s,
            )
            dataset_prep_reports["flying_chairs"] = fc_prep
            if fc_prep.get("ready"):
                if max_samples is None:
                    split_manifest = _export_flying_chairs_split_manifests(paths.data_root, paths.results_root)
                fc_run_dir = run_benchmark_suite(
                    root / "configs" / "benchmark_flying_chairs_val512_heldout.yaml",
                    ds_cfg_path,
                    paths,
                    project_root=root,
                    run_id=f"flying_chairs_val512_heldout_{timestamp}",
                    only_methods=only_methods,
                    max_samples_override=max_samples,
                    skip_missing_weights=True,
                    method_overrides=method_overrides,
                    global_param_overrides=global_overrides,
                )
                run_dirs.append(fc_run_dir)
            else:
                stage_errors.append(
                    {
                        "stage": "flying_chairs",
                        "error": str(fc_prep.get("reason")),
                        "recovery": "Re-run with download enabled once disk space/network allows; partial archive is preserved.",
                    }
                )
        except Exception as exc:
            logger.exception("FlyingChairs stage failed: %s", exc)
            stage_errors.append(
                {
                    "stage": "flying_chairs",
                    "error": f"{type(exc).__name__}: {exc}",
                    "recovery": (
                        "Re-run the same command to resume from existing partial bytes in "
                        f"'{flying_chairs_zip}'. No partial archive was deleted."
                    ),
                }
            )

    # 3. Cross-dataset MPI-Sintel & KITTI 2015 benchmarks.
    if not skip_sintel_kitti:
        available_cross: list[str] = []
        try:
            sintel_prep = ensure_sintel_ready(
                paths.data_root,
                allow_download=download_optional_datasets,
                remove_zip_after_verify=remove_optional_zips_after_verify,
                max_retries=min(max_retries, 15),
            )
            dataset_prep_reports["sintel"] = sintel_prep
            if sintel_prep.get("ready"):
                available_cross.extend(["sintel_clean", "sintel_final"])
        except Exception as exc:
            logger.warning("MPI-Sintel preparation failed: %s", exc)
            dataset_prep_reports["sintel"] = {"ready": False, "error": str(exc)}
            stage_errors.append(
                {
                    "stage": "sintel",
                    "error": f"{type(exc).__name__}: {exc}",
                    "recovery": "Check free SSD space or re-run with --download-optional-datasets; partial ZIP is preserved.",
                }
            )

        try:
            kitti_prep = ensure_kitti_ready(
                paths.data_root,
                allow_download=download_optional_datasets,
                remove_zip_after_verify=remove_optional_zips_after_verify,
                max_retries=min(max_retries, 15),
            )
            dataset_prep_reports["kitti_2015"] = kitti_prep
            if kitti_prep.get("ready"):
                available_cross.append("kitti_2015")
        except Exception as exc:
            logger.warning("KITTI 2015 preparation failed: %s", exc)
            dataset_prep_reports["kitti_2015"] = {"ready": False, "error": str(exc)}
            stage_errors.append(
                {
                    "stage": "kitti_2015",
                    "error": f"{type(exc).__name__}: {exc}",
                    "recovery": "Check free SSD space or re-run with --download-optional-datasets; partial ZIP is preserved.",
                }
            )

        if available_cross:
            is_pilot = "pilot_2048" in str(hybrid_ckpt_path).lower()
            cross_cfg = root / "configs" / (
                "benchmark_sintel_kitti_pilot.yaml" if is_pilot else "benchmark_full.yaml"
            )
            try:
                cross_run_dir = run_benchmark_suite(
                    cross_cfg,
                    ds_cfg_path,
                    paths,
                    project_root=root,
                    run_id=f"{'sintel_kitti_pilot_2048' if is_pilot else 'benchmark_full_suite'}_{timestamp}",
                    only_methods=only_methods,
                    only_datasets=available_cross,
                    max_samples_override=max_samples,
                    skip_missing_weights=True,
                    method_overrides=method_overrides,
                    global_param_overrides=global_overrides,
                )
                run_dirs.append(cross_run_dir)
            except Exception as exc:
                logger.exception("Cross-dataset Sintel/KITTI benchmark failed: %s", exc)
                stage_errors.append(
                    {
                        "stage": "sintel_kitti_benchmark",
                        "error": f"{type(exc).__name__}: {exc}",
                        "recovery": "Review traceback above; completed FlyingChairs artifacts remain preserved.",
                    }
                )

    # 4. Generate reports and qualitative visualizations for EVERY run in this session.
    run_statuses: dict[str, str] = {}
    for run_dir in run_dirs:
        idx = generate_report_for_run(run_dir, training_csv=training_csv)
        report_indices.append(idx)
        run_statuses[run_dir.name] = str(idx.get("status"))
        if not skip_qualitative:
            q_files = _render_qualitative_for_run(
                run_dir,
                project_root=root,
                datasets_cfg_path=ds_cfg_path,
                paths=paths,
                hybrid_ckpt_path=hybrid_ckpt_path,
                pwc_weights_path=pwc_weights_path,
                only_methods=only_methods,
            )
            qualitative_files.extend(q_files)

    if not run_dirs:
        overall_status = "incomplete_no_results"
    elif stage_errors or any(s != "completed" for s in run_statuses.values()):
        overall_status = "completed_with_skips"
    else:
        overall_status = "completed"

    summary_payload: dict[str, Any] = {
        "timestamp_utc": timestamp,
        "overall_status": overall_status,
        "environment": env,
        "cuda_diagnostics": cuda_diag,
        "paths": paths.model_dump(mode="json"),
        "hybrid_checkpoint": hybrid_audit,
        "pwc_net_weights": pwc_status,
        "split_manifest": split_manifest,
        "dataset_prep": dataset_prep_reports,
        "run_dirs": [str(p) for p in run_dirs],
        "run_statuses": run_statuses,
        "report_indices": report_indices,
        "qualitative_figures": qualitative_files,
        "stage_errors": stage_errors,
    }

    export_bundle: dict[str, str] | None = None
    if run_dirs and not skip_export_bundle:
        export_bundle = _create_export_bundle(
            run_dirs, paths.results_root, summary_payload, timestamp=timestamp
        )
        summary_payload["export_bundle"] = export_bundle
        logger.info("Lightweight export bundle saved to: %s", export_bundle["bundle_zip"])

    logger.info("=== FLOWBENCH COLAB PIPELINE SUMMARY ===")
    logger.info("Overall status : %s", overall_status)
    logger.info("Runs produced  : %s", [p.name for p in run_dirs] or "<none>")
    if stage_errors:
        for err in stage_errors:
            logger.warning("Stage issue [%s]: %s | Recovery: %s", err["stage"], err["error"], err["recovery"])
    return summary_payload
