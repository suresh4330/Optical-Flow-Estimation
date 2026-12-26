"""Side-by-side qualitative flow grids and diverging ΔEPE error maps."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from flowbench.evaluation.metrics import compute_epe_map
from flowbench.visualization.colorwheel import flow_to_color


def plot_qualitative_grid(
    img1_rgb: np.ndarray,
    gt_flow: np.ndarray,
    valid_mask: np.ndarray,
    predictions: dict[str, np.ndarray],
    output_path: str | Path,
    *,
    title: str | None = None,
    max_flow: float | None = None,
    max_epe: float | None = None,
) -> Path:
    """Render two-row grid: flow colorizations (top, shared vmax) & EPE heatmaps (bottom)."""
    methods = list(predictions.keys())
    n_cols = len(methods) + 2  # Frame 1, GT, then each method

    if max_flow is None:
        gt_rad = np.sqrt(gt_flow[..., 0] ** 2 + gt_flow[..., 1] ** 2)
        vmax_flow = float(np.percentile(gt_rad[valid_mask], 99.0)) if valid_mask.any() else 10.0
        vmax_flow = max(vmax_flow, 1.0)
    else:
        vmax_flow = float(max_flow)

    epe_maps = {m: compute_epe_map(pred, gt_flow) for m, pred in predictions.items()}
    if max_epe is None:
        vals = [e[valid_mask] for e in epe_maps.values() if valid_mask.any()]
        vmax_epe = float(np.percentile(np.concatenate(vals), 98.0)) if vals else 5.0
        vmax_epe = max(vmax_epe, 1.0)
    else:
        vmax_epe = float(max_epe)

    fig, axes = plt.subplots(
        2, n_cols, figsize=(3.1 * n_cols, 5.2), squeeze=False, constrained_layout=True
    )
    axes[0, 0].imshow(img1_rgb)
    axes[0, 0].set_title("Frame I1", fontsize=10, fontweight="bold")
    axes[1, 0].axis("off")

    axes[0, 1].imshow(flow_to_color(gt_flow, max_flow=vmax_flow, valid_mask=valid_mask))
    axes[0, 1].set_title(f"Ground Truth (max={vmax_flow:.1f} px)", fontsize=10, fontweight="bold")
    axes[1, 1].imshow(valid_mask, cmap="gray", vmin=0, vmax=1)
    axes[1, 1].set_title("Valid Mask", fontsize=9)

    im_epe = None
    for idx, name in enumerate(methods, start=2):
        pred = predictions[name]
        axes[0, idx].imshow(flow_to_color(pred, max_flow=vmax_flow))
        epe_map = np.where(valid_mask, epe_maps[name], np.nan)
        aepe = float(np.nanmean(epe_map)) if valid_mask.any() else float("nan")
        axes[0, idx].set_title(f"{name}\nAEPE={aepe:.3f} px", fontsize=9)
        im_epe = axes[1, idx].imshow(epe_map, cmap="inferno", vmin=0.0, vmax=vmax_epe)
        axes[1, idx].set_title(f"EPE Map (0–{vmax_epe:.1f} px)", fontsize=8)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    if im_epe is not None:
        cbar = fig.colorbar(im_epe, ax=axes[1, 2:].tolist(), shrink=0.75, pad=0.01)
        cbar.set_label("EPE (px)", fontsize=8)

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_delta_epe_map(
    img1_rgb: np.ndarray,
    gt_flow: np.ndarray,
    valid_mask: np.ndarray,
    baseline_flow: np.ndarray,
    refined_flow: np.ndarray,
    output_path: str | Path,
    *,
    baseline_label: str = "DIS",
    refined_label: str = "Hybrid DIS+CNN",
) -> Path:
    """Plot diverging `ΔEPE = EPE_refined - EPE_baseline` (blue = win, red = regression)."""
    epe_base = compute_epe_map(baseline_flow, gt_flow)
    epe_ref = compute_epe_map(refined_flow, gt_flow)
    delta = np.where(valid_mask, epe_ref - epe_base, np.nan)
    abs_lim = float(np.nanpercentile(np.abs(delta), 98.0)) if np.isfinite(delta).any() else 1.0
    abs_lim = max(abs_lim, 0.5)

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
    axes[0].imshow(img1_rgb)
    axes[0].set_title("Frame I1")
    axes[1].imshow(flow_to_color(refined_flow, valid_mask=valid_mask))
    axes[1].set_title(f"{refined_label} Flow")
    im = axes[2].imshow(delta, cmap="RdBu_r", vmin=-abs_lim, vmax=abs_lim)
    # RdBu_r: negative (blue = improvement) vs positive (red = regression).
    axes[2].set_title(f"ΔEPE ({refined_label} − {baseline_label})\nBlue=Better, Red=Worse")
    cbar = fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    cbar.set_label("ΔEPE (px)")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return target
