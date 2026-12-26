"""Quantitative benchmark plots: Pareto, breakdowns, training curves, ablations, calibration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def plot_pareto_accuracy_vs_fps(
    summaries: list[dict[str, Any]],
    dataset_name: str,
    output_path: str | Path,
    *,
    metric_key: str = "aepe",
    ylabel: str = "AEPE (px) — lower is better",
) -> Path:
    """Plot accuracy vs. median FPS (log-scale X) distinguishing CPU vs. GPU devices."""
    rows = [s for s in summaries if s.get("dataset") == dataset_name]
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    family_colors = {"classical": "#1f77b4", "deep": "#d62728", "hybrid": "#2ca02c"}

    for s in rows:
        meta = s["metadata"]
        metrics = s["metrics"]
        y = metrics.get(metric_key, {}).get("mean", np.nan)
        x = s.get("fps_e2e_median", np.nan)
        if not (np.isfinite(x) and np.isfinite(y) and x > 0):
            continue
        is_cuda = "cuda" in str(meta.get("device", "")).lower()
        marker = "o" if is_cuda else "s"
        params_m = float(meta.get("total_params", 0)) / 1e6
        size = max(70.0, 60.0 + params_m * 30.0)
        color = family_colors.get(meta.get("family", ""), "#555555")
        label_txt = f"{s.get('method_label', meta['name'])} ({'GPU' if is_cuda else 'CPU'})"
        ax.scatter(x, y, s=size, marker=marker, color=color, alpha=0.85, edgecolors="k", linewidths=0.7)
        ax.annotate(label_txt, (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8)

    ax.set_xscale("log")
    ax.set_xlabel("End-to-End Throughput (Median FPS, log scale)")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Accuracy vs. Speed Tradeoff — {dataset_name}\n(squares=CPU, circles=GPU, size∝params)")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    fig.tight_layout()

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_regime_breakdown(
    df: pd.DataFrame,
    dataset_name: str,
    columns: list[tuple[str, str]],
    output_path: str | Path,
    *,
    ylabel: str = "Mean Metric Value",
) -> Path:
    """Grouped bar chart comparing methods across motion/occlusion/region regimes."""
    sub = df[df["dataset"] == dataset_name]
    methods = list(dict.fromkeys(sub["method"].tolist()))
    valid_cols = [(col, label) for col, label in columns if col in sub.columns and sub[col].notna().any()]
    if not methods or not valid_cols:
        raise ValueError(f"No valid breakdown columns found for dataset '{dataset_name}'.")

    x = np.arange(len(valid_cols))
    width = 0.8 / max(len(methods), 1)
    fig, ax = plt.subplots(figsize=(max(7.5, 1.8 * len(valid_cols)), 4.6))
    for i, method in enumerate(methods):
        m_df = sub[sub["method"] == method]
        means = [float(np.nanmean(m_df[c].to_numpy(dtype=np.float64))) for c, _ in valid_cols]
        ax.bar(x + (i - (len(methods) - 1) / 2.0) * width, means, width=width, label=method)

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in valid_cols])
    ax.set_ylabel(ylabel)
    ax.set_title(f"Regime Breakdown — {dataset_name}")
    ax.legend(fontsize=8, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_training_curves(training_csv: str | Path, output_path: str | Path) -> Path:
    """Plot training loss and validation AEPE vs. DIS baseline from `training_log.csv`."""
    df = pd.read_csv(training_csv)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))

    axes[0].plot(df["epoch"], df["train_loss_total"], label="Train Total Loss", linewidth=1.8)
    if "val_loss" in df.columns and df["val_loss"].notna().any():
        axes[0].plot(df["epoch"], df["val_loss"], label="Val Loss", linewidth=1.8)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Optimization Curve")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    if "val_aepe" in df.columns and df["val_aepe"].notna().any():
        axes[1].plot(df["epoch"], df["val_aepe"], label="Hybrid DIS+CNN Val AEPE", linewidth=1.8)
    if "val_dis_aepe" in df.columns and df["val_dis_aepe"].notna().any():
        axes[1].axhline(
            float(df["val_dis_aepe"].iloc[0]),
            color="#d62728",
            linestyle="--",
            label="DIS Baseline Val AEPE",
        )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("AEPE (px)")
    axes[1].set_title("Validation AEPE vs. DIS Baseline")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_ablation_deltas(
    ablation_summary: pd.DataFrame,
    output_path: str | Path,
    *,
    baseline_col: str = "dis_aepe",
    metric_col: str = "best_val_aepe",
) -> Path:
    """Horizontal bar chart summarizing Hybrid DIS+CNN ablation AEPE results."""
    df = ablation_summary.sort_values(metric_col, ascending=True)
    fig, ax = plt.subplots(figsize=(8.2, max(3.6, 0.5 * len(df) + 1.5)))
    ax.barh(df["run_id"], df[metric_col], color="#2ca02c", alpha=0.85, edgecolor="k", linewidth=0.5)
    if baseline_col in df.columns and df[baseline_col].notna().any():
        ax.axvline(float(df[baseline_col].iloc[0]), color="#d62728", linestyle="--", label="DIS Baseline")
        ax.legend()
    ax.set_xlabel("Best Validation AEPE (px) — lower is better")
    ax.set_title("Hybrid DIS + CNN Ablation Study")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_uncertainty_calibration(
    pred_sigma: np.ndarray,
    true_epe: np.ndarray,
    valid_mask: np.ndarray,
    output_path: str | Path,
    *,
    n_bins: int = 12,
) -> Path:
    """Reliability plot comparing predicted uncertainty `sigma` to empirical mean EPE."""
    s = pred_sigma[valid_mask].astype(np.float64)
    e = true_epe[valid_mask].astype(np.float64)
    finite = np.isfinite(s) & np.isfinite(e)
    s, e = s[finite], e[finite]
    if s.size == 0:
        raise ValueError("No valid finite pixels provided for uncertainty calibration plot.")

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(s, quantiles)
    bin_x, bin_y = [], []
    for i in range(n_bins):
        sel = (s >= edges[i]) & (s <= edges[i + 1] if i == n_bins - 1 else s < edges[i + 1])
        if sel.any():
            bin_x.append(float(np.mean(s[sel])))
            bin_y.append(float(np.mean(e[sel])))

    rho, _ = spearmanr(s, e)
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    ax.plot(bin_x, bin_y, marker="o", linewidth=1.8, label=f"Empirical binned EPE (ρ={rho:.3f})")
    max_v = max(max(bin_x, default=1.0), max(bin_y, default=1.0))
    ax.plot([0.0, max_v], [0.0, max_v], linestyle="--", color="gray", label="Ideal y = x")
    ax.set_xlabel("Predicted Uncertainty σ (px)")
    ax.set_ylabel("Empirical Mean EPE (px)")
    ax.set_title("Uncertainty Calibration Curve")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return target
