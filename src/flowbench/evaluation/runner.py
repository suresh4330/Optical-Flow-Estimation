"""Unified benchmark suite orchestrator with incremental artifact persistence."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from flowbench.config import PathsConfig, deep_merge, load_yaml
from flowbench.data.base import BaseFlowDataset, build_dataset
from flowbench.device import get_cuda_peak_memory_mb, get_process_rss_mb, reset_cuda_peak_memory
from flowbench.evaluation.metrics import evaluate_flow_pair
from flowbench.evaluation.photometric import compute_warped_photometric_metrics
from flowbench.evaluation.stats import summarize_numeric
from flowbench.methods.base import BaseFlowEstimator, create_estimator
from flowbench.ops.geometry import compute_fb_consistency_np
from flowbench.reproducibility import build_run_manifest, save_run_manifest, set_seed

logger = logging.getLogger(__name__)


def evaluate_estimator_on_dataset(
    estimator: BaseFlowEstimator,
    dataset: BaseFlowDataset,
    *,
    method_label: str,
    n_warmup: int = 5,
    compute_photometric: bool = True,
    compute_fb_consistency: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run one prepared estimator across a lazy dataset and collect per-pair records."""
    import torch

    estimator.prepare()
    dev = torch.device(estimator.metadata.device)
    first = dataset[0]
    rss_before = get_process_rss_mb()
    estimator.warmup(
        height=first.img1.shape[0],
        width=first.img1.shape[1],
        n_warmup=n_warmup,
    )
    reset_cuda_peak_memory(dev)

    records: list[dict[str, Any]] = []
    for idx in tqdm(range(len(dataset)), desc=f"{method_label} @ {dataset.name}", leave=False):
        sample = dataset[idx]
        if compute_fb_consistency:
            pred_fwd, pred_bwd = estimator.predict_bidirectional(sample.img1, sample.img2)
            fb_err, fb_cons = compute_fb_consistency_np(pred_fwd.flow, pred_bwd.flow)
            fb_metrics = {
                "fb_epe_mean": float(np.mean(fb_err[sample.valid_mask]))
                if sample.valid_mask.any()
                else float("nan"),
                "fb_consistent_pct": float(100.0 * np.mean(fb_cons[sample.valid_mask]))
                if sample.valid_mask.any()
                else float("nan"),
            }
            pred = pred_fwd
        else:
            pred = estimator.predict(sample.img1, sample.img2)
            fb_metrics = {}

        row: dict[str, Any] = {
            "method": method_label,
            "estimator_name": estimator.metadata.name,
            "family": estimator.metadata.family,
            "device": estimator.metadata.device,
            "precision": estimator.metadata.precision,
            "total_params": int(estimator.metadata.total_params),
            "trainable_params": int(estimator.metadata.trainable_params),
            "dataset": dataset.name,
            "split": dataset.split,
            "sample_id": sample.sample_id,
            "sequence": sample.sequence,
            "height": int(sample.img1.shape[0]),
            "width": int(sample.img1.shape[1]),
            "core_time_ms": float(pred.core_time_ms),
            "end_to_end_ms": float(pred.end_to_end_ms),
            "fps_core": float(1000.0 / pred.core_time_ms) if pred.core_time_ms > 0.0 else float("nan"),
            "fps_e2e": float(1000.0 / pred.end_to_end_ms) if pred.end_to_end_ms > 0.0 else float("nan"),
            "is_zero_shot": estimator.metadata.is_zero_shot_for(dataset.name),
        }
        row.update(
            evaluate_flow_pair(
                pred.flow,
                sample.flow_gt,
                sample.valid_mask,
                dataset_name=dataset.name,
                occ_mask=sample.occ_mask,
                valid_noc=sample.valid_noc,
                fg_mask=sample.fg_mask,
            )
        )
        if compute_photometric:
            row.update(
                compute_warped_photometric_metrics(
                    sample.img1, sample.img2, pred.flow, sample.valid_mask
                )
            )
        row.update(fb_metrics)
        records.append(row)

    df = pd.DataFrame(records)
    peak_vram = get_cuda_peak_memory_mb(dev)
    rss_delta = max(0.0, get_process_rss_mb() - rss_before)
    summary = _summarize_pair_df(
        df, estimator, dataset.name, peak_vram_mb=peak_vram, rss_delta_mb=rss_delta
    )
    return df, summary


def _summarize_pair_df(
    df: pd.DataFrame,
    estimator: BaseFlowEstimator,
    dataset_name: str,
    *,
    peak_vram_mb: float | None = None,
    rss_delta_mb: float | None = None,
) -> dict[str, Any]:
    metric_cols = [
        c
        for c in (
            "aepe",
            "aae_deg",
            "fl_all",
            "acc_1px_pct",
            "acc_3px_pct",
            "acc_5px_pct",
            "epe_noc",
            "epe_occ",
            "epe_s0_10",
            "epe_s10_40",
            "epe_s40_plus",
            "epe_d0_10",
            "epe_interior",
            "fl_noc",
            "fl_occ",
            "fl_fg",
            "fl_bg",
            "warp_rmse",
            "warp_psnr",
            "warp_ssim",
            "fb_epe_mean",
            "fb_consistent_pct",
            "core_time_ms",
            "end_to_end_ms",
        )
        if c in df.columns
    ]
    stats_out = {col: summarize_numeric(df[col].to_numpy(dtype=np.float64)) for col in metric_cols}
    core_med = stats_out["core_time_ms"]["median"] if "core_time_ms" in stats_out else float("nan")
    e2e_med = stats_out["end_to_end_ms"]["median"] if "end_to_end_ms" in stats_out else float("nan")
    return {
        "metadata": estimator.to_metadata_dict(dataset_name=dataset_name),
        "dataset": dataset_name,
        "num_pairs": int(len(df)),
        "peak_vram_mb": peak_vram_mb,
        "rss_delta_mb": rss_delta_mb,
        "fps_core_median": float(1000.0 / core_med) if core_med > 0.0 else float("nan"),
        "fps_e2e_median": float(1000.0 / e2e_med) if e2e_med > 0.0 else float("nan"),
        "metrics": stats_out,
    }


def run_benchmark_suite(
    benchmark_cfg_path: str | Path,
    datasets_cfg_path: str | Path,
    paths: PathsConfig,
    *,
    project_root: str | Path,
    run_id: str | None = None,
    only_methods: list[str] | None = None,
    only_datasets: list[str] | None = None,
    max_samples_override: int | None = None,
    skip_missing_weights: bool = True,
    method_overrides: dict[str, dict[str, Any]] | None = None,
    global_param_overrides: dict[str, Any] | None = None,
) -> Path:
    """Execute full benchmark YAML suite and persist manifests + CSV/JSON results."""
    bench_cfg = load_yaml(benchmark_cfg_path)
    ds_cfg = load_yaml(datasets_cfg_path)
    seed = int(bench_cfg.get("seed", 42))
    deterministic = bool(bench_cfg.get("deterministic", True))
    set_seed(seed, deterministic=deterministic)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    eff_run_id = run_id or f"{bench_cfg.get('experiment_name', 'benchmark')}_{timestamp}"
    out_dir = paths.results_root / "runs" / eff_run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Write manifest upfront so provenance survives mid-run Colab disconnects.
    manifest = build_run_manifest(
        run_id=eff_run_id,
        project_root=project_root,
        config={
            "benchmark": bench_cfg,
            "paths": paths.model_dump(mode="json"),
            "global_param_overrides": global_param_overrides or {},
        },
        seed=seed,
        extra={"datasets": [], "skipped": [], "status": "running"},
    )
    save_run_manifest(manifest, out_dir / "run_manifest.json")

    prof = bench_cfg.get("profiling") or {}
    all_dfs: list[pd.DataFrame] = []
    summaries: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    ds_manifests: list[dict[str, Any]] = []

    datasets_spec = bench_cfg.get("datasets") or []
    methods_spec = bench_cfg.get("methods") or []

    for ds_entry in datasets_spec:
        ds_name = str(ds_entry["name"])
        if only_datasets and ds_name not in only_datasets:
            continue
        max_n = (
            max_samples_override
            if max_samples_override is not None
            else ds_entry.get("max_samples")
        )
        try:
            dataset = build_dataset(
                ds_name,
                paths.data_root,
                ds_cfg,
                split=str(ds_entry.get("split", "all")),
                max_samples=int(max_n) if max_n is not None else None,
            )
        except Exception as exc:
            if skip_missing_weights:
                logger.warning("Skipping dataset '%s': %s", ds_name, exc)
                skipped.append({"method": "<all>", "dataset": ds_name, "reason": str(exc)})
                continue
            raise
        ds_manifests.append(dataset.manifest_summary())

        for m_entry in methods_spec:
            label = str(m_entry["label"])
            if only_methods and label not in only_methods:
                continue
            combined_overrides = deep_merge(
                dict(m_entry.get("overrides") or {}),
                dict(global_param_overrides or {}),
            )
            if method_overrides:
                if label in method_overrides:
                    combined_overrides = deep_merge(combined_overrides, method_overrides[label])
                est_key = Path(m_entry["config"]).stem
                if est_key in method_overrides:
                    combined_overrides = deep_merge(combined_overrides, method_overrides[est_key])
            try:
                est = create_estimator(
                    Path(project_root) / m_entry["config"],
                    variant=m_entry.get("variant"),
                    device=str(m_entry.get("device", bench_cfg.get("device", "auto"))),
                    precision=str(m_entry.get("precision", bench_cfg.get("precision", "fp32"))),
                    paths=paths,
                    param_overrides=combined_overrides,
                )
                est.prepare()
            except Exception as exc:
                if skip_missing_weights:
                    logger.warning("Skipping method '%s' on '%s': %s", label, ds_name, exc)
                    skipped.append({"method": label, "dataset": ds_name, "reason": str(exc)})
                    continue
                raise

            df_pair, summary = evaluate_estimator_on_dataset(
                est,
                dataset,
                method_label=label,
                n_warmup=int(prof.get("n_warmup", 5)),
                compute_photometric=bool(prof.get("compute_photometric", True)),
                compute_fb_consistency=bool(prof.get("compute_fb_consistency", False)),
            )
            summary["method_label"] = label
            all_dfs.append(df_pair)
            summaries.append(summary)

            # Incremental persistence survives Colab disconnects.
            combined = pd.concat(all_dfs, ignore_index=True)
            combined.to_csv(out_dir / "per_pair_metrics.csv", index=False)
            with (out_dir / "summary_metrics.json").open("w", encoding="utf-8") as handle:
                json.dump({"summaries": summaries, "skipped": skipped}, handle, indent=2, default=str)

            manifest["extra"] = {"datasets": ds_manifests, "skipped": skipped, "status": "running"}
            save_run_manifest(manifest, out_dir / "run_manifest.json")

    manifest["extra"] = {"datasets": ds_manifests, "skipped": skipped, "status": "completed"}
    save_run_manifest(manifest, out_dir / "run_manifest.json")
    logger.info("Benchmark artifacts saved under %s", out_dir)
    return out_dir
