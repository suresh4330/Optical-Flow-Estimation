"""Command-line entry points backing `scripts/` and installed `flowbench-*` commands."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from flowbench.config import configure_logging, deep_merge, load_yaml, resolve_paths
from flowbench.data.base import build_dataset
from flowbench.data.flying_chairs_prep import (
    EXPECTED_FLYING_CHAIRS_PAIRS,
    OFFICIAL_FLYING_CHAIRS_ZIP_URL,
    inspect_flying_chairs_zip,
    is_flying_chairs_extracted,
    prepare_flying_chairs_from_zip,
    verify_zip_integrity,
)
from flowbench.evaluation.runner import run_benchmark_suite
from flowbench.io.cache import save_cached_flow
from flowbench.io.download import download_with_resume
from flowbench.methods.classical.dis import DISEstimator
from flowbench.reproducibility import collect_environment_info, compute_sha256
from flowbench.training.trainer import train_hybrid_model
from flowbench.visualization.colorwheel import render_colorwheel_legend
from flowbench.visualization.failure_cases import export_failure_cases_tables
from flowbench.visualization.plots import (
    plot_ablation_deltas,
    plot_pareto_accuracy_vs_fps,
    plot_regime_breakdown,
    plot_training_curves,
)
from flowbench.visualization.tables import (
    build_paired_stats_dataframe,
    build_summary_dataframe,
    generate_latex_table,
    generate_markdown_summary_table,
    generate_paired_stats_table,
)

logger = logging.getLogger(__name__)


def _add_path_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--weights-root", type=Path, default=None)
    parser.add_argument("--cache-root", type=Path, default=None)
    parser.add_argument("--results-root", type=Path, default=None)


def _resolve_config_path(cfg_path: Path, project_root: Path) -> Path:
    if cfg_path.is_absolute() or cfg_path.is_file():
        return cfg_path
    return project_root / cfg_path


def _free_gb_for_path(path: Path) -> float | None:
    cur = path
    while not cur.exists() and cur != cur.parent:
        cur = cur.parent
    if not cur.exists():
        return None
    return round(shutil.disk_usage(cur).free / 1e9, 2)


def verify_env_cli() -> None:
    parser = argparse.ArgumentParser(description="Inspect environment, hardware, and external paths.")
    _add_path_args(parser)
    args = parser.parse_args()
    configure_logging("INFO")
    paths = resolve_paths(
        args.project_root,
        data_root=args.data_root,
        weights_root=args.weights_root,
        cache_root=args.cache_root,
        results_root=args.results_root,
    )
    from flowbench.device import diagnose_cuda_environment

    report = {
        "environment": collect_environment_info(),
        "cuda_diagnostics": diagnose_cuda_environment(),
        "resolved_paths": paths.model_dump(mode="json"),
        "paths_exist": {
            "data_root": paths.data_root.is_dir(),
            "weights_root": paths.weights_root.is_dir(),
            "cache_root": paths.cache_root.is_dir(),
            "results_root": paths.results_root.is_dir(),
        },
        "free_disk_gb": {
            "data_root": _free_gb_for_path(paths.data_root),
            "weights_root": _free_gb_for_path(paths.weights_root),
            "cache_root": _free_gb_for_path(paths.cache_root),
            "results_root": _free_gb_for_path(paths.results_root),
        },
    }
    print(json.dumps(report, indent=2))


def prepare_flying_chairs_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Resume download, verify CRC integrity, extract, and validate FlyingChairs."
    )
    parser.add_argument("--zip-path", type=Path, required=True, help="Path to FlyingChairs.zip.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Target FlyingChairs_release directory (defaults to <FLOW_DATA_DIR>/FlyingChairs_release).",
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--split-file", type=Path, default=None, help="Existing FlyingChairs_train_val.txt path.")
    parser.add_argument(
        "--download-split-file",
        action="store_true",
        help="Download ONLY the ~45 KB official FlyingChairs_train_val.txt if absent.",
    )
    parser.add_argument(
        "--resume-download",
        action="store_true",
        help="Resume an interrupted FlyingChairs.zip download via HTTP Range before verification.",
    )
    parser.add_argument("--zip-url", type=str, default=OFFICIAL_FLYING_CHAIRS_ZIP_URL)
    parser.add_argument("--max-retries", type=int, default=30, help="Maximum retry attempts on transient drops.")
    parser.add_argument("--backoff-s", type=float, default=2.0, help="Initial retry backoff in seconds.")
    parser.add_argument(
        "--max-backoff-s",
        type=float,
        default=60.0,
        help="Maximum exponential retry backoff delay in seconds.",
    )
    parser.add_argument("--timeout-s", type=int, default=120, help="Socket read timeout in seconds.")
    parser.add_argument("--expected-pairs", type=int, default=EXPECTED_FLYING_CHAIRS_PAIRS)
    parser.add_argument("--check-ready-only", action="store_true")
    parser.add_argument("--verify-integrity-only", action="store_true")
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--skip-crc", action="store_true", help="Skip full CRC testzip() scan (not recommended).")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-space-check", action="store_true")
    parser.add_argument(
        "--remove-zip-after-verify",
        action="store_true",
        help="Delete ZIP archive ONLY after image/flow counts and split file pass verification.",
    )
    args = parser.parse_args()
    configure_logging("INFO")

    paths = resolve_paths(args.project_root, data_root=args.data_root)
    out_dir = args.output_dir or (paths.data_root / "FlyingChairs_release")

    if args.check_ready_only:
        print(json.dumps(is_flying_chairs_extracted(out_dir, expected_pairs=args.expected_pairs), indent=2))
        return
    if args.resume_download:
        dl_report = download_with_resume(
            args.zip_url,
            args.zip_path,
            use_part_suffix=False,
            timeout_s=args.timeout_s,
            max_retries=args.max_retries,
            backoff_s=args.backoff_s,
            max_backoff_s=args.max_backoff_s,
            allow_restart_on_200=False,
            check_free_space=(not args.no_space_check),
        )
        logger.info("Download status: %s", json.dumps(dl_report))
    if args.verify_integrity_only:
        print(json.dumps(verify_zip_integrity(args.zip_path, check_crc=(not args.skip_crc)), indent=2))
        return
    if args.inspect_only:
        print(json.dumps(inspect_flying_chairs_zip(args.zip_path), indent=2))
        return

    report = prepare_flying_chairs_from_zip(
        args.zip_path,
        out_dir,
        split_file_path=args.split_file,
        download_split_file=args.download_split_file,
        overwrite=args.overwrite,
        check_free_space=(not args.no_space_check),
        verify_crc=(not args.skip_crc),
        expected_pairs=args.expected_pairs,
        remove_zip_after_verify=args.remove_zip_after_verify,
    )
    print(json.dumps(report, indent=2))


def cache_dis_flows_cli() -> None:
    parser = argparse.ArgumentParser(description="Precompute DIS forward/backward flows for fast T4 training.")
    _add_path_args(parser)
    parser.add_argument("--datasets-config", type=Path, default=Path("configs/datasets.yaml"))
    parser.add_argument("--dataset", type=str, default="flying_chairs")
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--preset", type=str, default="MEDIUM", choices=["ULTRAFAST", "FAST", "MEDIUM"])
    parser.add_argument("--include-backward", action="store_true", default=True)
    parser.add_argument("--no-backward", action="store_false", dest="include_backward")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "float32"])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    configure_logging("INFO")

    paths = resolve_paths(
        args.project_root,
        data_root=args.data_root,
        weights_root=args.weights_root,
        cache_root=args.cache_root,
        results_root=args.results_root,
    )
    ds_cfg = load_yaml(_resolve_config_path(args.datasets_config, args.project_root))
    dis = DISEstimator(params={"preset": args.preset})
    dis.prepare()
    tag = f"dis_{args.preset.lower()}"
    cache_dir = paths.cache_root / args.dataset / tag
    cache_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for split in args.splits:
        ds = build_dataset(args.dataset, paths.data_root, ds_cfg, split=split, max_samples=args.max_samples)
        for idx in tqdm(range(len(ds)), desc=f"Caching {args.dataset}/{split} ({tag})"):
            sample = ds[idx]
            target = cache_dir / f"{sample.sample_id}.npz"
            if target.is_file() and not args.overwrite:
                continue
            fwd = dis.predict(sample.img1, sample.img2).flow
            bwd = dis.predict(sample.img2, sample.img1).flow if args.include_backward else None
            save_cached_flow(target, fwd, bwd, dtype=args.dtype)
            written += 1

    meta = {
        "dataset": args.dataset,
        "preset": args.preset,
        "include_backward": args.include_backward,
        "dtype": args.dtype,
        "splits": args.splits,
        "newly_written_files": written,
        "total_cached_files": sum(1 for _ in cache_dir.glob("*.npz")),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (cache_dir / "cache_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("DIS cache complete under %s (%d total files)", cache_dir, meta["total_cached_files"])


def train_hybrid_cli() -> None:
    parser = argparse.ArgumentParser(description="Train or resume Hybrid DIS + CNN optical flow refiner.")
    _add_path_args(parser)
    parser.add_argument("--config", type=Path, default=Path("configs/train_hybrid.yaml"))
    parser.add_argument("--datasets-config", type=Path, default=Path("configs/datasets.yaml"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--no-dis-cache", action="store_true")
    parser.add_argument("--precision", type=str, choices=["fp32", "fp16"], default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    configure_logging("INFO")

    paths = resolve_paths(
        args.project_root,
        data_root=args.data_root,
        weights_root=args.weights_root,
        cache_root=args.cache_root,
        results_root=args.results_root,
    )
    cfg = load_yaml(_resolve_config_path(args.config, args.project_root))
    tr_cfg = cfg.setdefault("training", {})
    ds_cfg = cfg.setdefault("dataset", {})
    if args.resume is not None:
        tr_cfg["resume_from"] = str(args.resume)
    if args.epochs is not None:
        tr_cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        tr_cfg["batch_size"] = args.batch_size
    if args.num_workers is not None:
        tr_cfg["num_workers"] = args.num_workers
    if args.max_train_samples is not None:
        ds_cfg["max_train_samples"] = args.max_train_samples
    if args.max_val_samples is not None:
        ds_cfg["max_val_samples"] = args.max_val_samples
    if args.no_dis_cache:
        ds_cfg["use_dis_cache"] = False
    if args.precision is not None:
        cfg["precision"] = args.precision
    if args.device is not None:
        cfg["device"] = args.device

    ds_cfg_path = _resolve_config_path(args.datasets_config, args.project_root)
    run_dir = train_hybrid_model(
        cfg,
        paths,
        datasets_cfg_path=ds_cfg_path,
        project_root=args.project_root,
        output_dir=args.output_dir,
    )
    best_ckpt = run_dir / "best.pt"
    if best_ckpt.is_file():
        logger.info("Best checkpoint: %s (sha256=%s)", best_ckpt, compute_sha256(best_ckpt))
    logger.info("Training finished. Artifacts in %s", run_dir)


def run_ablations_cli() -> None:
    parser = argparse.ArgumentParser(description="Run YAML-defined Hybrid DIS + CNN ablation matrix.")
    _add_path_args(parser)
    parser.add_argument("--config", type=Path, default=Path("configs/ablations_hybrid.yaml"))
    parser.add_argument("--datasets-config", type=Path, default=Path("configs/datasets.yaml"))
    parser.add_argument("--only", nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    configure_logging("INFO")

    paths = resolve_paths(
        args.project_root,
        data_root=args.data_root,
        weights_root=args.weights_root,
        cache_root=args.cache_root,
        results_root=args.results_root,
    )
    matrix = load_yaml(_resolve_config_path(args.config, args.project_root))
    base_cfg = load_yaml(_resolve_config_path(Path(matrix["base_config"]), args.project_root))
    ds_cfg_path = _resolve_config_path(args.datasets_config, args.project_root)
    root_out = paths.weights_root / matrix.get("output_subdir", "ablations_hybrid")
    root_out.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    for run in matrix.get("runs", []):
        run_id = str(run["id"])
        if args.only and run_id not in args.only:
            continue
        merged = deep_merge(base_cfg, run.get("overrides") or {})
        merged["experiment_name"] = run_id
        if args.epochs is not None:
            merged.setdefault("training", {})["epochs"] = args.epochs
        run_dir = train_hybrid_model(
            merged,
            paths,
            datasets_cfg_path=ds_cfg_path,
            project_root=args.project_root,
            output_dir=root_out / run_id,
        )
        log_csv = run_dir / "training_log.csv"
        if log_csv.is_file():
            df = pd.read_csv(log_csv)
            best_idx = df["val_aepe"].idxmin() if "val_aepe" in df.columns and df["val_aepe"].notna().any() else None
            if best_idx is not None:
                summary_rows.append(
                    {
                        "run_id": run_id,
                        "description": run.get("description", ""),
                        "best_epoch": int(df.loc[best_idx, "epoch"]),
                        "best_val_aepe": float(df.loc[best_idx, "val_aepe"]),
                        "dis_aepe": float(df.loc[best_idx, "val_dis_aepe"]),
                        "delta_vs_dis": float(df.loc[best_idx, "val_delta_vs_dis"]),
                        "val_fl_all": float(df.loc[best_idx, "val_fl_all"]) if "val_fl_all" in df.columns else float("nan"),
                    }
                )
    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(root_out / "ablation_summary.csv", index=False)
        plot_ablation_deltas(summary_df, paths.results_root / "figures" / "ablation_deltas.png")
        logger.info("Ablation summary saved to %s", root_out / "ablation_summary.csv")


def run_benchmark_cli() -> None:
    parser = argparse.ArgumentParser(description="Run unified optical flow benchmark suite.")
    _add_path_args(parser)
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark_full.yaml"))
    parser.add_argument("--datasets-config", type=Path, default=Path("configs/datasets.yaml"))
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--only-methods", nargs="+", default=None)
    parser.add_argument("--only-datasets", nargs="+", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--hybrid-checkpoint", type=Path, default=None, help="Override Hybrid DIS+CNN checkpoint path.")
    parser.add_argument("--pwc-weights", type=Path, default=None, help="Override PWC-Net weights path.")
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow opt-in download for methods that do not explicitly set allow_download: false in YAML (e.g., RAFT).",
    )
    parser.add_argument("--strict", action="store_true", help="Fail instead of skipping missing weights/datasets.")
    args = parser.parse_args()
    configure_logging("INFO")

    paths = resolve_paths(
        args.project_root,
        data_root=args.data_root,
        weights_root=args.weights_root,
        cache_root=args.cache_root,
        results_root=args.results_root,
    )
    method_overrides: dict[str, dict[str, Any]] = {}
    if args.hybrid_checkpoint is not None:
        method_overrides["hybrid_dis_cnn"] = {"checkpoint_filename": str(args.hybrid_checkpoint)}
    if args.pwc_weights is not None:
        method_overrides["pwc_net"] = {"weights_filename": str(args.pwc_weights)}
    global_overrides: dict[str, Any] = {}
    if args.allow_download:
        global_overrides["allow_download"] = True

    out_dir = run_benchmark_suite(
        _resolve_config_path(args.config, args.project_root),
        _resolve_config_path(args.datasets_config, args.project_root),
        paths,
        project_root=args.project_root,
        run_id=args.run_id,
        only_methods=args.only_methods,
        only_datasets=args.only_datasets,
        max_samples_override=args.max_samples,
        skip_missing_weights=(not args.strict),
        method_overrides=method_overrides or None,
        global_param_overrides=global_overrides or None,
    )
    print(str(out_dir))


DEFAULT_PAIRED_COMPARISONS: list[tuple[str, str]] = [
    ("hybrid_pilot_2048", "dis_medium"),
    ("hybrid_pilot_2048", "dis_fast"),
    ("hybrid_pilot_2048", "farneback_default"),
    ("hybrid_pilot_2048", "farneback_tuned"),
    ("hybrid_pilot_2048", "pwc_net"),
    ("raft_large_ct", "hybrid_pilot_2048"),
    ("raft_small_ct", "hybrid_pilot_2048"),
    ("raft_large_ct", "raft_small_ct"),
    ("raft_large_ct", "pwc_net"),
    ("raft_large_ct", "dis_medium"),
    ("raft_large_ct", "dis_fast"),
    ("raft_large_ct", "farneback_tuned"),
    ("raft_large_zs", "hybrid_pilot_2048"),
    ("raft_small_zs", "hybrid_pilot_2048"),
    ("raft_large_zs", "raft_small_zs"),
    ("raft_large_zs", "pwc_net"),
    ("raft_large_zs", "dis_medium"),
    ("raft_large_zs", "farneback_tuned"),
    ("raft_small_zs", "dis_medium"),
    ("raft_small_zs", "farneback_tuned"),
    ("dis_medium", "farneback_default"),
    ("dis_medium", "farneback_tuned"),
    ("dis_fast", "farneback_default"),
    ("raft_large_indomain", "raft_large_zs"),
    ("hybrid_dis_cnn", "dis_medium"),
    ("hybrid_dis_cnn", "dis_fast"),
    ("hybrid_dis_cnn", "pwc_net"),
]


def generate_report_for_run(
    run_dir: str | Path,
    *,
    out_dir: str | Path | None = None,
    training_csv: str | Path | None = None,
    ablation_csv: str | Path | None = None,
) -> dict[str, Any]:
    """Generate Markdown, LaTeX, CSV tables, failure cases, plots, and index for one run."""
    import matplotlib

    matplotlib.use("Agg")

    run_path = Path(run_dir)
    out_path = Path(out_dir) if out_dir is not None else (run_path / "report_assets")
    tables_dir = out_path / "tables"
    figs_dir = out_path / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    summary_path = run_path / "summary_metrics.json"
    pair_path = run_path / "per_pair_metrics.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Run directory '{run_path}' is missing 'summary_metrics.json'.")

    with summary_path.open("r", encoding="utf-8") as handle:
        summary_payload = json.load(handle)
    summaries = summary_payload.get("summaries", [])
    skipped = summary_payload.get("skipped", [])
    run_status = summary_payload.get("status")
    eval_notes = summary_payload.get("evaluation_notes", {})
    alignment = summary_payload.get("sample_id_alignment", {})

    if not pair_path.is_file():
        index_payload = {
            "run_dir": str(run_path),
            "status": run_status,
            "datasets": [],
            "skipped": skipped,
            "sample_id_alignment": alignment,
            "tables": [],
            "figures": [],
        }
        (out_path / "report_index.json").write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
        logger.warning("Run '%s' has no per_pair_metrics.csv (status=%s); wrote empty report index.", run_path, run_status)
        return index_payload

    per_pair_df = pd.read_csv(pair_path, dtype={"sample_id": str, "sequence": str})
    datasets = sorted(per_pair_df["dataset"].unique().tolist())
    written_tables: list[str] = []
    written_figs: list[str] = []

    for ds_name in datasets:
        summary_df = build_summary_dataframe(summaries, ds_name)
        summary_csv = tables_dir / f"{ds_name}_summary.csv"
        summary_df.to_csv(summary_csv, index=False)
        written_tables.append(str(summary_csv))

        stats_df = build_paired_stats_dataframe(per_pair_df, ds_name, pairs=DEFAULT_PAIRED_COMPARISONS)
        if not stats_df.empty:
            stats_csv = tables_dir / f"{ds_name}_paired_stats.csv"
            stats_df.to_csv(stats_csv, index=False)
            written_tables.append(str(stats_csv))

        md = generate_markdown_summary_table(
            summaries,
            ds_name,
            skipped=skipped,
            run_status=run_status,
            evaluation_note=eval_notes.get(ds_name),
        )
        tex = generate_latex_table(
            summaries,
            ds_name,
            caption=f"Optical flow benchmark on {ds_name}",
            label=f"tab:{ds_name}",
            skipped=skipped,
            run_status=run_status,
            evaluation_note=eval_notes.get(ds_name),
        )
        stats_md = generate_paired_stats_table(per_pair_df, ds_name, pairs=DEFAULT_PAIRED_COMPARISONS)
        md_path = tables_dir / f"{ds_name}_summary.md"
        tex_path = tables_dir / f"{ds_name}_summary.tex"
        md_path.write_text(md + "\n\n" + stats_md + "\n", encoding="utf-8")
        tex_path.write_text(tex, encoding="utf-8")
        written_tables.extend([str(md_path), str(tex_path)])

        fail_md, fail_csv = export_failure_cases_tables(
            per_pair_df, dataset_name=ds_name, output_dir=tables_dir, top_k=5
        )
        if fail_md is not None:
            written_tables.append(str(fail_md))
        if fail_csv is not None:
            written_tables.append(str(fail_csv))

        pareto_path = figs_dir / f"{ds_name}_pareto.png"
        plot_pareto_accuracy_vs_fps(summaries, ds_name, pareto_path)
        written_figs.append(str(pareto_path))

        ds_lower = ds_name.lower()
        if "kitti" in ds_lower:
            cols = [
                ("fl_all", "Fl-all"),
                ("fl_noc", "Fl-noc"),
                ("fl_occ", "Fl-occ"),
                ("fl_bg", "Fl-bg"),
                ("fl_fg", "Fl-fg"),
            ]
            ylabel = "Mean Outlier Rate (%)"
        elif "sintel" in ds_lower:
            cols = [
                ("epe_noc", "Non-Occ"),
                ("epe_occ", "Occ"),
                ("epe_s0_10", "s0–10"),
                ("epe_s10_40", "s10–40"),
                ("epe_s40_plus", "s40+"),
                ("epe_d0_10", "Boundary d0–10"),
            ]
            ylabel = "Mean EPE (px)"
        else:
            cols = [
                ("epe_s0_10", "s0–10"),
                ("epe_s10_40", "s10–40"),
                ("epe_s40_plus", "s40+"),
                ("epe_d0_10", "Boundary d0–10"),
                ("epe_interior", "Interior"),
            ]
            ylabel = "Mean EPE (px)"
        try:
            bd_path = figs_dir / f"{ds_name}_breakdown.png"
            plot_regime_breakdown(per_pair_df, ds_name, cols, bd_path, ylabel=ylabel)
            written_figs.append(str(bd_path))
        except ValueError:
            logger.warning("Skipping breakdown plot for %s (no populated columns).", ds_name)

    if training_csv is not None and Path(training_csv).is_file():
        tc_path = figs_dir / "hybrid_training_curves.png"
        plot_training_curves(training_csv, tc_path)
        written_figs.append(str(tc_path))
    if ablation_csv is not None and Path(ablation_csv).is_file():
        ab_path = figs_dir / "ablation_deltas.png"
        plot_ablation_deltas(pd.read_csv(ablation_csv), ab_path)
        written_figs.append(str(ab_path))

    from flowbench.io.images import save_image_rgb

    cw_path = figs_dir / "colorwheel_legend.png"
    save_image_rgb(cw_path, render_colorwheel_legend(256))
    written_figs.append(str(cw_path))

    index_payload = {
        "run_dir": str(run_path),
        "out_dir": str(out_path),
        "status": run_status,
        "datasets": datasets,
        "skipped": skipped,
        "sample_id_alignment": alignment,
        "tables": written_tables,
        "figures": written_figs,
    }
    (out_path / "report_index.json").write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    logger.info("Report assets written to %s", out_path)
    return index_payload


def generate_report_cli() -> None:
    parser = argparse.ArgumentParser(description="Generate figures and tables strictly from verified run artifacts.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--training-csv", type=Path, default=None)
    parser.add_argument("--ablation-csv", type=Path, default=None)
    args = parser.parse_args()
    configure_logging("INFO")
    generate_report_for_run(
        args.run_dir,
        out_dir=args.out_dir,
        training_csv=args.training_csv,
        ablation_csv=args.ablation_csv,
    )


def run_colab_benchmark_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Single-command automated optical flow benchmark workflow for Colab T4."
    )
    _add_path_args(parser)
    parser.add_argument("--datasets-config", type=Path, default=Path("configs/datasets.yaml"))
    parser.add_argument(
        "--hybrid-checkpoint",
        type=Path,
        default=Path("hybrid_runs/pilot_2048/best.pt"),
        help="Existing Hybrid checkpoint (relative to FLOW_WEIGHTS_DIR or absolute). Read-only.",
    )
    parser.add_argument(
        "--pwc-weights",
        type=Path,
        default=Path("pwc_net/network-default.pytorch"),
        help="Optional PWC-Net checkpoint path (never downloaded or randomly initialized).",
    )
    parser.add_argument(
        "--flying-chairs-zip",
        type=Path,
        default=Path("/content/FlyingChairs.zip"),
    )
    parser.add_argument("--skip-flying-chairs", action="store_true")
    parser.add_argument("--no-download-flying-chairs", action="store_true")
    parser.add_argument("--download-optional-datasets", action="store_true")
    parser.add_argument("--skip-sintel-kitti", action="store_true")
    parser.add_argument("--remove-optional-zips-after-verify", action="store_true")
    parser.add_argument("--skip-qualitative", action="store_true")
    parser.add_argument("--skip-export-bundle", action="store_true")
    parser.add_argument(
        "--no-allow-download",
        action="store_true",
        help="Disable RAFT weight downloads (PWC-Net is always opted out via YAML).",
    )
    parser.add_argument("--allow-cpu", action="store_true", help="Allow running without CUDA GPU.")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--only-methods", nargs="+", default=None)
    parser.add_argument("--max-retries", type=int, default=30)
    parser.add_argument("--timeout-s", type=int, default=120)
    args = parser.parse_args()
    configure_logging("INFO")

    from flowbench.colab_pipeline import run_colab_benchmark_pipeline

    result = run_colab_benchmark_pipeline(
        project_root=args.project_root,
        data_root=args.data_root,
        weights_root=args.weights_root,
        cache_root=args.cache_root,
        results_root=args.results_root,
        datasets_config=args.datasets_config,
        hybrid_checkpoint=args.hybrid_checkpoint,
        pwc_weights=args.pwc_weights,
        flying_chairs_zip=args.flying_chairs_zip,
        skip_flying_chairs=args.skip_flying_chairs,
        download_flying_chairs=(not args.no_download_flying_chairs),
        download_optional_datasets=args.download_optional_datasets,
        skip_sintel_kitti=args.skip_sintel_kitti,
        remove_optional_zips_after_verify=args.remove_optional_zips_after_verify,
        skip_qualitative=args.skip_qualitative,
        skip_export_bundle=args.skip_export_bundle,
        allow_download_for_raft=(not args.no_allow_download),
        allow_cpu=args.allow_cpu,
        max_samples=args.max_samples,
        only_methods=args.only_methods,
        max_retries=args.max_retries,
        timeout_s=args.timeout_s,
    )
    print(json.dumps(result, indent=2, default=str))
