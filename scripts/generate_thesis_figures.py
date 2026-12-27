"""Generate publication-grade 300 DPI architecture diagrams and academic plots for the B.Tech report.

Every experimental value is loaded dynamically from `results/tables/*.csv`.
CPU benchmark plots are explicitly labeled CPU ONLY (never GPU).
Output directory defaults to `report/btech_report/figures/` so original `results/figures/` stays untouched.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

# Academic publication palette (colorblind-safe)
NAVY = "#0F172A"
SLATE = "#334155"
MUTED = "#64748B"
BLUE = "#1D4ED8"
TEAL = "#0F766E"
TEAL_SOFT = "#CCFBF1"
BLUE_SOFT = "#DBEAFE"
AMBER = "#B45309"
AMBER_SOFT = "#FEF3C7"
ROSE = "#BE123C"
ROSE_SOFT = "#FFE4E6"
GRAY_BG = "#F8FAFC"
BORDER = "#CBD5E1"


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    *,
    facecolor: str = "#FFFFFF",
    edgecolor: str = NAVY,
    title_color: str = NAVY,
    sub_color: str = SLATE,
    lw: float = 1.3,
    fontsize_t: float = 8.4,
    fontsize_s: float = 6.9,
    ls: str = "-",
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=ls,
        zorder=3,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.65,
            title,
            ha="center",
            va="center",
            fontsize=fontsize_t,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=fontsize_s,
            color=sub_color,
            linespacing=1.22,
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=fontsize_t,
            fontweight="bold",
            color=title_color,
            linespacing=1.2,
            zorder=4,
        )


def _arrow(
    ax,
    p1: tuple[float, float],
    p2: tuple[float, float],
    *,
    color: str = SLATE,
    lw: float = 1.25,
    ls: str = "-",
    label: str = "",
    label_pos: tuple[float, float] | None = None,
    rad: float = 0.0,
) -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>,head_length=5,head_width=3.2",
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=2,
    )
    ax.add_patch(arr)
    if label:
        lx, ly = label_pos if label_pos is not None else ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + 0.16)
        ax.text(lx, ly, label, ha="center", va="center", fontsize=6.4, color=color, fontweight="bold", zorder=5)


def make_hybrid_architecture_diagram(out_png: Path) -> None:
    """Exact HybridDISRefiner diagram matching src/flowbench/methods/hybrid/refiner_arch.py."""
    fig, ax = plt.subplots(figsize=(12.2, 6.3), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 15.6)
    ax.set_ylim(0, 8.2)
    ax.axis("off")

    # Title banner
    ax.text(
        7.8,
        7.85,
        "Hybrid DIS + CNN Optical Flow Refinement Architecture (HybridDISRefiner)",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color=NAVY,
    )
    ax.text(
        7.8,
        7.48,
        "Exact implementation from src/flowbench/methods/hybrid/refiner_arch.py  |  "
        "2,253,795 params (base_ch=32, depth=4, GroupNorm+SiLU, pad_mult=16)",
        ha="center",
        va="center",
        fontsize=7.8,
        color=MUTED,
    )

    # Outer group 1: Classical Prepass & Physics Cues
    grp1 = FancyBboxPatch((0.25, 0.55), 5.15, 6.55, boxstyle="round,pad=0.04,rounding_size=0.18",
                          facecolor=GRAY_BG, edgecolor=BORDER, linewidth=1.1, linestyle="--", zorder=1)
    ax.add_patch(grp1)
    ax.text(2.82, 6.86, "Stage 1: Classical Prepass & Physics-Informed Features (14 ch)", ha="center", fontsize=8.0, fontweight="bold", color=BLUE)

    _box(ax, 0.50, 5.55, 1.85, 0.95, "Frames I₁, I₂", "RGB ∈ [0,1]\n(B, 3, H, W)", facecolor=BLUE_SOFT, edgecolor=BLUE)
    _box(ax, 2.85, 5.55, 2.25, 0.95, "DIS Prepass (CPU)", "f₀: I₁→I₂  |  f₀ᵇʷᵈ: I₂→I₁\nMEDIUM preset (B, 2, Hₚ, Wₚ)", facecolor=BLUE_SOFT, edgecolor=BLUE)
    _arrow(ax, (2.37, 6.02), (2.83, 6.02), color=BLUE)

    # Feature cue boxes
    _box(ax, 0.55, 4.25, 2.05, 0.78, "Backward Warp", "W(I₂, f₀)  [3 ch]\ngrid_sample (border)", facecolor="#FFFFFF", edgecolor=TEAL)
    _box(ax, 2.95, 4.25, 2.15, 0.78, "Photometric Residual", "I₁ − W(I₂, f₀)  [3 ch]\nWarping error cue", facecolor="#FFFFFF", edgecolor=TEAL)
    _box(ax, 0.55, 3.15, 2.05, 0.78, "Normalized Flow & I₁", "I₁ [3 ch]  +  f₀ / 20.0 [2 ch]\n(flow_norm_scale = 20.0)", facecolor="#FFFFFF", edgecolor=SLATE)
    _box(ax, 2.95, 3.15, 2.15, 0.78, "Sobel Edge Cue", "‖∇I₁‖₂  [1 ch]\n3×3 Sobel on gray I₁", facecolor="#FFFFFF", edgecolor=SLATE)
    _box(ax, 0.55, 2.00, 4.55, 0.86, "Sundaram Forward-Backward Consistency [2 ch]",
         "e_FB = ‖f₀ + W(f₀ᵇʷᵈ, f₀)‖₂,  clamped [0, 5] after ÷5.0\nm_FB = in-bounds ∧ (e_FB² ≤ 0.01·(‖f₀‖²+‖W(f₀ᵇʷᵈ)‖²) + 0.5)",
         facecolor=TEAL_SOFT, edgecolor=TEAL, fontsize_s=6.0)
    _box(ax, 0.55, 0.82, 4.55, 0.82, "Concatenated Input Tensor  x",
         "Shape: (B, 14, Hₚ, Wₚ)  |  replicate-padded to multiple of 16",
         facecolor=NAVY, edgecolor=NAVY, title_color="white", sub_color="#CBD5E1")

    _arrow(ax, (3.97, 5.53), (1.58, 5.05), color=TEAL, lw=1.0)
    _arrow(ax, (2.62, 4.64), (2.93, 4.64), color=TEAL, lw=1.0)
    _arrow(ax, (1.42, 5.53), (1.58, 3.95), color=SLATE, lw=0.85, ls=":")
    _arrow(ax, (3.97, 5.53), (3.97, 2.86), color=TEAL, lw=0.95, ls=":")
    _arrow(ax, (2.82, 1.98), (2.82, 1.66), color=TEAL, lw=1.15)

    # Outer group 2: Residual U-Net
    grp2 = FancyBboxPatch((5.72, 0.55), 6.20, 6.55, boxstyle="round,pad=0.04,rounding_size=0.18",
                          facecolor=GRAY_BG, edgecolor=BORDER, linewidth=1.1, linestyle="--", zorder=1)
    ax.add_patch(grp2)
    ax.text(8.82, 6.86, "Stage 2: Lightweight Residual U-Net Backbone (4 Scales)", ha="center", fontsize=8.0, fontweight="bold", color=TEAL)

    # Encoder column (left inside grp2)
    enc_specs = [
        (6.00, 5.30, "Stem ResBlock (1/1)", "14 → 32 ch | GN+SiLU"),
        (6.00, 3.88, "Encoder 1 (1/2)", "32 → 64 ch | stride-2 conv"),
        (6.00, 2.46, "Encoder 2 (1/4)", "64 → 128 ch | stride-2 conv"),
        (7.70, 0.92, "Bottleneck Enc 3 (1/8)", "128 → 256 ch | stride-2 conv"),
    ]
    for ex, ey, et, es in enc_specs:
        w = 2.35 if "Bottleneck" in et else 2.25
        fc = "#0F766E" if "Bottleneck" in et else "#FFFFFF"
        tc = "white" if "Bottleneck" in et else NAVY
        sc = "#CCFBF1" if "Bottleneck" in et else SLATE
        _box(ax, ex, ey, w, 0.86, et, es, facecolor=fc, edgecolor=TEAL, title_color=tc, sub_color=sc)

    # Decoder column (right inside grp2)
    dec_specs = [
        (9.35, 2.46, "Decoder 2 (1/4)", "256+128 → 128 ch\nBilinear↑ + Concat"),
        (9.35, 3.88, "Decoder 1 (1/2)", "128+64 → 64 ch\nBilinear↑ + Concat"),
        (9.35, 5.30, "Decoder 0 (1/1)", "64+32 → 32 ch\nBilinear↑ + Concat"),
    ]
    for dx, dy, dt, ds in dec_specs:
        _box(ax, dx, dy, 2.30, 0.86, dt, ds, facecolor=TEAL_SOFT, edgecolor=TEAL)

    # Input x -> Stem
    _arrow(ax, (5.12, 1.23), (5.98, 5.73), color=NAVY, lw=1.2, rad=-0.08)
    # Encoder down arrows
    _arrow(ax, (7.12, 5.28), (7.12, 4.76), color=TEAL, label="÷2", label_pos=(6.80, 5.02))
    _arrow(ax, (7.12, 3.86), (7.12, 3.34), color=TEAL, label="÷2", label_pos=(6.80, 3.60))
    _arrow(ax, (7.12, 2.44), (8.25, 1.80), color=TEAL, label="÷2", label_pos=(7.45, 2.02))
    # Bottleneck -> Decoder up arrows
    _arrow(ax, (9.45, 1.80), (10.50, 2.44), color=TEAL, label="×2↑", label_pos=(10.22, 2.04))
    _arrow(ax, (10.50, 3.34), (10.50, 3.86), color=TEAL, label="×2↑", label_pos=(10.85, 3.60))
    _arrow(ax, (10.50, 4.76), (10.50, 5.28), color=TEAL, label="×2↑", label_pos=(10.85, 5.02))
    # Skip connections
    _arrow(ax, (8.27, 5.73), (9.33, 5.73), color=MUTED, ls="--", lw=1.1, label="skip 32", label_pos=(8.80, 5.93))
    _arrow(ax, (8.27, 4.31), (9.33, 4.31), color=MUTED, ls="--", lw=1.1, label="skip 64", label_pos=(8.80, 4.51))
    _arrow(ax, (8.27, 2.89), (9.33, 2.89), color=MUTED, ls="--", lw=1.1, label="skip 128", label_pos=(8.80, 3.09))

    # Outer group 3: Prediction Heads & Residual Update
    grp3 = FancyBboxPatch((12.22, 0.55), 3.12, 6.55, boxstyle="round,pad=0.04,rounding_size=0.18",
                          facecolor=GRAY_BG, edgecolor=BORDER, linewidth=1.1, linestyle="--", zorder=1)
    ax.add_patch(grp3)
    ax.text(13.78, 6.86, "Stage 3: Heads & Output", ha="center", fontsize=8.0, fontweight="bold", color=ROSE)

    _box(ax, 12.48, 5.30, 2.60, 0.86, "Residual Head Δf", "3×3 Conv (32→2), zero-init\n× flow_norm_scale (20.0)", facecolor=ROSE_SOFT, edgecolor=ROSE)
    _box(ax, 12.48, 4.00, 2.60, 0.86, "Confidence Gate α", "3×3 Conv (32→1), zero-init\nσ(0) = 0.5 at step 0 [active]", facecolor=AMBER_SOFT, edgecolor=AMBER)
    _box(ax, 12.48, 2.58, 2.60, 0.88, "Uncertainty Head log σ²", "3×3 Conv (32→1), clamp [−6, 6]\n[v6 code only; OFF in pilot]", facecolor="#FFFFFF", edgecolor=MUTED, ls="--", title_color=MUTED, sub_color=MUTED)
    _box(ax, 12.48, 0.90, 2.60, 1.05, "Refined Flow f̂", "f̂ = f₀ + α ⊙ Δf\nUnpad to (B, 2, H, W)\nStep 0: f̂ ≡ f₀ (exact)", facecolor=NAVY, edgecolor=NAVY, title_color="white", sub_color="#CCFBF1")

    _arrow(ax, (11.67, 5.73), (12.46, 5.73), color=ROSE)
    _arrow(ax, (11.67, 5.55), (12.46, 4.43), color=AMBER, lw=1.1)
    _arrow(ax, (11.67, 5.38), (12.46, 3.02), color=MUTED, lw=0.9, ls="--")
    _arrow(ax, (13.78, 5.28), (13.78, 4.88), color=ROSE, lw=0.9)
    _arrow(ax, (13.78, 3.98), (13.78, 1.98), color=ROSE, lw=1.2)
    # Clean orthogonal top anchor line for f0 (no diagonal crossing through U-Net!)
    ax.plot([3.97, 3.97, 15.18, 15.18, 15.08], [6.52, 7.16, 7.16, 1.42, 1.42],
            color=BLUE, lw=1.15, ls="--", zorder=2)
    _arrow(ax, (15.18, 1.42), (15.08, 1.42), color=BLUE, lw=1.15)
    ax.text(9.30, 7.26, "Identity anchor f₀ (skips directly to output; optional K=2 cascaded warping in v5)",
            ha="center", va="bottom", fontsize=6.5, color=BLUE, fontweight="bold")

    # Legend note at bottom
    ax.text(
        7.8,
        0.22,
        "Solid boxes: active in pilot_2048 (DIS=MEDIUM, fb=True, gate=True, iters=1, uncertainty=False).   "
        "Dashed boxes: implemented in refiner_arch.py for pending v5/v6 ablations.",
        ha="center",
        va="center",
        fontsize=6.9,
        style="italic",
        color=MUTED,
    )
    fig.tight_layout(pad=0.35)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_system_pipeline_diagram(out_png: Path) -> None:
    """End-to-end flowbench system architecture diagram."""
    fig, ax = plt.subplots(figsize=(12.2, 5.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 15.6)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    ax.text(7.8, 6.02, "End-to-End flowbench System Architecture & Reproducibility Pipeline", ha="center", fontsize=12.5, fontweight="bold", color=NAVY)
    ax.text(7.8, 5.65, "Modular Python package (src/flowbench/, 8,996 LOC)  |  YAML-configured  |  58/58 unit tests", ha="center", fontsize=7.9, color=MUTED)

    # Layer 1: Config & Data
    _box(ax, 0.35, 3.65, 2.55, 1.50, "YAML Configurations", "configs/base.yaml\ndatasets.yaml, train_hybrid.yaml\nbenchmark_*.yaml\nmethods/*.yaml", facecolor=BLUE_SOFT, edgecolor=BLUE)
    _box(ax, 0.35, 1.50, 2.55, 1.65, "CLI & Notebooks", "scripts/run_benchmark.py\ntrain_hybrid.py, run_colab_...\n01_colab_train_hybrid.ipynb\n02_colab_benchmark_suite.ipynb", facecolor=GRAY_BG, edgecolor=SLATE)

    # Layer 2: Dataset adapters
    _box(ax, 3.55, 2.00, 2.75, 2.80, "Dataset Adapters & Prep",
         "FlyingChairsDataset\n(official 22,232 / 640 split)\n\nSintelDataset\n(Clean/Final, seq-stratified)\n\nKITTI2015Dataset\n(16-bit PNG, occ/noc/obj_map)\n\nHTTP Range + CRC-32 verify",
         facecolor=TEAL_SOFT, edgecolor=TEAL)

    # Layer 3: Estimator zoo
    _box(ax, 6.95, 3.88, 2.85, 1.15, "Classical Estimators (CPU)", "FarnebackEstimator (OpenCV)\nDISEstimator (ULTRAFAST/\nFAST/MEDIUM)", facecolor="#FFFFFF", edgecolor=BLUE, fontsize_t=7.7)
    _box(ax, 6.95, 2.48, 2.85, 1.15, "Hybrid Estimator (CPU/CUDA)", "HybridDISCNNEstimator\nDIS prepass + HybridDISRefiner\nSHA-256 strict ckpt audit", facecolor=TEAL_SOFT, edgecolor=TEAL, fontsize_t=7.5)
    _box(ax, 6.95, 1.08, 2.85, 1.15, "Deep Estimators (CPU/CUDA)", "RAFTEstimator (Small/Large)\nPWCNetEstimator (pure-PyTorch,\nno CuPy; opt-in weights)", facecolor=AMBER_SOFT, edgecolor=AMBER, fontsize_t=7.5)

    # Layer 4: Evaluation & Stats
    _box(ax, 10.45, 2.00, 2.25, 2.80, "Evaluation & Stats",
         "evaluation/runner.py\nWarm-up excluded\nCore vs. E2E timing\n\nAEPE, AAE, Fl-all\nAcc < 1 / 3 / 5 px\nWarp RMSE/PSNR/SSIM\n\n5,000-bootstrap 95% CI\nWilcoxon signed-rank",
         facecolor="#FFFFFF", edgecolor=NAVY)

    # Layer 5: Outputs & Deliverables
    _box(ax, 13.25, 3.40, 2.05, 1.55, "Verified Artifacts", "run_manifest.json\nsummary_metrics.json\nresults/tables/*.csv/tex\nresults/figures/*.png", facecolor=NAVY, edgecolor=NAVY, title_color="white", sub_color="#CBD5E1")
    _box(ax, 13.25, 1.40, 2.05, 1.60, "Submission Suite", "LaTeX + Overleaf ZIP\nAcademic DOCX + PDF\n14-slide PPTX deck\nSubmission Checklist", facecolor=ROSE_SOFT, edgecolor=ROSE)

    # Arrows
    _arrow(ax, (2.92, 4.40), (3.53, 3.85), color=BLUE)
    _arrow(ax, (2.92, 2.32), (3.53, 2.95), color=SLATE)
    _arrow(ax, (6.32, 3.90), (6.93, 4.45), color=BLUE)
    _arrow(ax, (6.32, 3.40), (6.93, 3.05), color=TEAL)
    _arrow(ax, (6.32, 2.85), (6.93, 1.65), color=AMBER)
    _arrow(ax, (9.82, 4.45), (10.43, 3.85), color=NAVY)
    _arrow(ax, (9.82, 3.05), (10.43, 3.40), color=NAVY)
    _arrow(ax, (9.82, 1.65), (10.43, 2.90), color=NAVY)
    _arrow(ax, (12.72, 3.70), (13.23, 4.10), color=NAVY)
    _arrow(ax, (12.72, 2.75), (13.23, 2.25), color=ROSE)
    _arrow(ax, (14.27, 3.38), (14.27, 3.02), color=ROSE)

    # Provenance footer bar
    bar = FancyBboxPatch((0.35, 0.25), 14.95, 0.50, boxstyle="round,pad=0.02,rounding_size=0.10",
                         facecolor="#F1F5F9", edgecolor=BORDER, linewidth=0.9)
    ax.add_patch(bar)
    ax.text(
        7.82,
        0.50,
        "Cross-cutting safeguards:  reproducibility.py (deterministic seeds & Git hash)   •   device.py (CUDA diagnosis, AMP, VRAM/RSS)   •   "
        "io/flow_io.py (.flo & KITTI 16-bit PNG)   •   Strict no-random-weights policy",
        ha="center",
        va="center",
        fontsize=6.4,
        color=SLATE,
        fontweight="bold",
    )
    fig.tight_layout(pad=0.35)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_cross_dataset_aepe_chart(tables_dir: Path, out_png: Path) -> None:
    specs = [
        ("FlyingChairs val512\n(n=512, in-domain*)", "flying_chairs", "raft_small_ct", "raft_large_ct"),
        ("MPI-Sintel Clean\n(23/1,041, zero-shot)", "sintel_clean", "raft_small_zs", "raft_large_zs"),
        ("MPI-Sintel Final\n(23/1,041, zero-shot)", "sintel_final", "raft_small_zs", "raft_large_zs"),
        ("KITTI Flow 2015\n(n=25, zero-shot)", "kitti_2015", "raft_small_zs", "raft_large_zs"),
    ]
    labels = [s[0] for s in specs]
    series = [
        ("Farnebäck (default)", "farneback_default", "#94A3B8"),
        ("Farnebäck (tuned)", "farneback_tuned", "#475569"),
        ("DIS FAST", "dis_fast", "#60A5FA"),
        ("DIS MEDIUM", "dis_medium", "#1D4ED8"),
        ("Hybrid pilot_2048", "hybrid_pilot_2048", "#0F766E"),
        ("RAFT-Small (C_T_V2)", "__rs__", "#D97706"),
        ("RAFT-Large (C_T_V2)", "__rl__", "#BE123C"),
    ]
    x = np.arange(len(labels))
    w = 0.115
    fig, ax = plt.subplots(figsize=(10.4, 4.9), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#FFFFFF")

    for i, (sname, skey, col) in enumerate(series):
        vals = []
        for _, stem, rs_k, rl_k in specs:
            df = pd.read_csv(tables_dir / f"{stem}_summary.csv").set_index("Method")
            key = rs_k if skey == "__rs__" else (rl_k if skey == "__rl__" else skey)
            vals.append(float(df.loc[key, "AEPE Mean"]) if key in df.index else np.nan)
        offs = (i - 3) * w
        bars = ax.bar(x + offs, [0.0 if np.isnan(v) else v for v in vals], w, label=sname, color=col, edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            if np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, 0.25, "PND", ha="center", va="bottom", fontsize=5.2, rotation=90, color=MUTED, fontweight="bold")
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.16, f"{v:.2f}", ha="center", va="bottom", fontsize=5.3, rotation=90, color=NAVY)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, fontweight="bold", color=NAVY)
    ax.set_ylabel("Mean AEPE (px) — lower is better", fontsize=10, fontweight="bold", color=NAVY)
    ax.set_ylim(0, 17.5)
    ax.set_title("Cross-Dataset Mean AEPE Comparison (Verified CPU Benchmarks; PND = PENDING)", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.38)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(ncol=4, fontsize=7.8, loc="upper left", frameon=True, edgecolor=BORDER)
    fig.text(
        0.5,
        0.01,
        "*Hybrid pilot_2048 trained on 2,048 FlyingChairs train pairs (val 128..639 unseen); RAFT C_T_V2 pretrained on FlyingChairs + FlyingThings3D.",
        ha="center",
        fontsize=6.9,
        style="italic",
        color=MUTED,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_cpu_fps_chart(tables_dir: Path, out_png: Path) -> None:
    df_fc = pd.read_csv(tables_dir / "flying_chairs_summary.csv").set_index("Method")
    df_sc = pd.read_csv(tables_dir / "sintel_clean_summary.csv").set_index("Method")
    df_sf = pd.read_csv(tables_dir / "sintel_final_summary.csv").set_index("Method")
    df_k = pd.read_csv(tables_dir / "kitti_2015_summary.csv").set_index("Method")

    methods = [
        ("dis_ultrafast", "DIS ULTRAFAST"),
        ("dis_fast", "DIS FAST"),
        ("dis_medium", "DIS MEDIUM"),
        ("farneback_default", "Farnebäck (default)"),
        ("farneback_tuned", "Farnebäck (tuned)"),
        ("hybrid_pilot_2048", "Hybrid pilot_2048*"),
        ("raft_small", "RAFT-Small (C_T_V2)"),
        ("raft_large", "RAFT-Large (C_T_V2)"),
    ]

    def _get(df, key):
        if key == "raft_small":
            return float(df.loc["raft_small_ct", "E2E FPS (med)"]) if "raft_small_ct" in df.index else float(df.loc["raft_small_zs", "E2E FPS (med)"])
        if key == "raft_large":
            return float(df.loc["raft_large_zs", "E2E FPS (med)"]) if "raft_large_zs" in df.index else np.nan
        return float(df.loc[key, "E2E FPS (med)"]) if key in df.index else np.nan

    fig, ax = plt.subplots(figsize=(9.8, 4.9), dpi=300)
    fig.patch.set_facecolor("white")
    y = np.arange(len(methods))[::-1]
    h = 0.20

    for label, df, off, col in [
        ("FlyingChairs val512 (384×512)", df_fc, 1.5 * h, TEAL),
        ("MPI-Sintel Clean (436×1024)", df_sc, 0.5 * h, BLUE),
        ("MPI-Sintel Final (436×1024)", df_sf, -0.5 * h, AMBER),
        ("KITTI 2015 n=25 (375×1242)", df_k, -1.5 * h, ROSE),
    ]:
        vals = [_get(df, k) for k, _ in methods]
        bars = ax.barh(y + off, [0.0 if np.isnan(v) else v for v in vals], h, label=label, color=col, alpha=0.92, edgecolor="white", linewidth=0.4)
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(v * 1.07, bar.get_y() + bar.get_height() / 2, f"{v:.2f}", va="center", fontsize=5.3, color=NAVY)

    ax.set_xscale("log")
    ax.set_xlim(0.03, 300)
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in methods], fontsize=8.8, fontweight="bold", color=NAVY)
    ax.set_xlabel("Median End-to-End Throughput (FPS, log scale) — CPU ONLY (NOT GPU)", fontsize=9.8, fontweight="bold", color=ROSE)
    ax.set_title("CPU End-to-End Inference Throughput (Windows 11, 8 Logical Cores, 7.82 GB RAM)", fontsize=11.0, fontweight="bold", color=NAVY, pad=10)
    ax.grid(axis="x", which="both", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.8, loc="lower right", frameon=True, edgecolor=BORDER)
    fig.text(
        0.5,
        0.01,
        "*Hybrid pilot_2048 end-to-end latency includes full CPU DIS forward + backward prepass plus CNN inference. GPU profiling remains PENDING.",
        ha="center",
        fontsize=6.9,
        style="italic",
        color=MUTED,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _parse_mean(cell: str) -> float:
    return float(str(cell).split("±")[0].strip())


def make_accuracy_thresholds_chart(tables_dir: Path, out_png: Path) -> None:
    datasets = [
        ("FlyingChairs val512 (n=512, CPU)", "flying_chairs", "raft_small_ct", None),
        ("MPI-Sintel Clean (23/1,041, ZS, CPU)", "sintel_clean", "raft_small_zs", "raft_large_zs"),
        ("MPI-Sintel Final (23/1,041, ZS, CPU)", "sintel_final", "raft_small_zs", "raft_large_zs"),
        ("KITTI Flow 2015 (n=25, ZS, CPU)", "kitti_2015", "raft_small_zs", "raft_large_zs"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.9), dpi=300, sharey=True)
    fig.patch.set_facecolor("white")

    for ax, (title, stem, rs_k, rl_k) in zip(axes.flat, datasets):
        df = pd.read_csv(tables_dir / f"{stem}_summary.csv").set_index("Method")
        order = [("farneback_tuned", "Farn.\ntuned"), ("dis_fast", "DIS\nFAST"), ("dis_medium", "DIS\nMED"), ("hybrid_pilot_2048", "Hybrid\npilot"), (rs_k, "RAFT\nSmall")]
        if rl_k and rl_k in df.index:
            order.append((rl_k, "RAFT\nLarge"))
        x = np.arange(len(order))
        w = 0.25
        a1 = [_parse_mean(df.loc[k, "Acc<1px (%)"]) for k, _ in order]
        a3 = [_parse_mean(df.loc[k, "Acc<3px (%)"]) for k, _ in order]
        a5 = [_parse_mean(df.loc[k, "Acc<5px (%)"]) for k, _ in order]
        ax.bar(x - w, a1, w, label="Acc < 1 px", color=TEAL)
        ax.bar(x, a3, w, label="Acc < 3 px", color=BLUE)
        ax.bar(x + w, a5, w, label="Acc < 5 px", color=SLATE)
        ax.set_xticks(x)
        ax.set_xticklabels([l for _, l in order], fontsize=7.8, fontweight="bold")
        ax.set_ylim(0, 108)
        ax.set_title(title, fontsize=9.3, fontweight="bold", color=NAVY)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for i in range(len(order)):
            ax.text(x[i] - w, a1[i] + 1.2, f"{a1[i]:.0f}", ha="center", fontsize=5.8, color=TEAL, fontweight="bold")
            ax.text(x[i] + w, a5[i] + 1.2, f"{a5[i]:.0f}", ha="center", fontsize=5.8, color=SLATE)

    axes[0, 0].set_ylabel("Valid Pixels (%)", fontsize=9.5, fontweight="bold")
    axes[1, 0].set_ylabel("Valid Pixels (%)", fontsize=9.5, fontweight="bold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=9.0, bbox_to_anchor=(0.5, 0.96), frameon=True, edgecolor=BORDER)
    fig.suptitle("Pixel Accuracy Thresholds (Acc < 1, 3, 5 px) Across All Four Benchmarks", fontsize=12.0, fontweight="bold", color=NAVY, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_forest_plot(tables_dir: Path, out_png: Path) -> None:
    """Paired mean ΔAEPE (hybrid_pilot_2048 − baseline) with 95% bootstrap CIs."""
    records = []
    for ds_label, stem in [
        ("FlyingChairs val512 (n=512)", "flying_chairs"),
        ("Sintel Clean (n=23 seq)", "sintel_clean"),
        ("Sintel Final (n=23 seq)", "sintel_final"),
        ("KITTI 2015 (n=25)", "kitti_2015"),
    ]:
        pf = pd.read_csv(tables_dir / f"{stem}_paired_stats.csv")
        for _, r in pf.iterrows():
            comp = str(r.iloc[0])
            if comp.startswith("hybrid_pilot_2048 − "):
                other = comp.replace("hybrid_pilot_2048 − ", "")
                if other in ("dis_medium", "dis_fast", "farneback_tuned"):
                    ci_txt = str(r.iloc[3]).strip("[]")
                    lo_s, hi_s = [s.strip() for s in ci_txt.split(",")]
                    records.append(
                        (
                            f"{ds_label}\nvs. {other}",
                            float(r.iloc[2]),
                            float(lo_s),
                            float(hi_s),
                            str(r.iloc[4]),
                        )
                    )

    records = records[::-1]
    y = np.arange(len(records))
    fig, ax = plt.subplots(figsize=(9.8, 5.8), dpi=300)
    fig.patch.set_facecolor("white")
    ax.axvline(0.0, color=NAVY, linestyle="--", linewidth=1.2, zorder=1)
    ax.axvspan(-12.5, 0.0, color="#ECFDF5", alpha=0.55, zorder=0)
    ax.axvspan(0.0, 3.0, color="#FFF1F2", alpha=0.55, zorder=0)

    for yi, (lbl, mean_d, lo, hi, pval) in enumerate(records):
        pf_val = float(pval)
        p_txt = f"{pf_val:.2e}" if pf_val < 0.001 else f"{pf_val:.4f}"
        col = TEAL if hi < 0 else (ROSE if lo > 0 else AMBER)
        ax.plot([lo, hi], [yi, yi], color=col, linewidth=2.4, zorder=3)
        ax.scatter([mean_d], [yi], color=col, s=55, edgecolor="white", linewidth=0.7, zorder=4)
        ax.text(mean_d, yi + 0.27, f"{mean_d:+.3f} px  (p={p_txt})", va="bottom", ha="center", fontsize=6.4, color=NAVY, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in records], fontsize=7.6, color=NAVY)
    ax.set_xlim(-13.0, 3.2)
    ax.set_ylim(-0.6, len(records) + 0.35)
    ax.set_xlabel("Paired Mean ΔAEPE = AEPE(hybrid_pilot_2048) − AEPE(baseline)  [px, 95% Bootstrap CI]", fontsize=9.2, fontweight="bold", color=NAVY)
    ax.set_title("Paired Statistical Forest Plot: Hybrid DIS+CNN vs. Classical Baselines (5,000 Resamples)", fontsize=10.8, fontweight="bold", color=NAVY, pad=10)
    ax.text(-6.8, len(records) + 0.08, "← Hybrid BETTER", fontsize=8.0, color=TEAL, fontweight="bold", ha="center")
    ax.text(1.5, len(records) + 0.08, "Hybrid WORSE →", fontsize=8.0, color=ROSE, fontweight="bold", ha="center")
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 300 DPI thesis architecture diagrams and analytical plots.")
    parser.add_argument("--tables-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--out-dir", type=Path, default=Path("report/btech_report/figures"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    make_hybrid_architecture_diagram(args.out_dir / "hybrid_architecture_diagram.png")
    make_system_pipeline_diagram(args.out_dir / "system_pipeline_diagram.png")
    make_cross_dataset_aepe_chart(args.tables_dir, args.out_dir / "cross_dataset_aepe_chart.png")
    make_cpu_fps_chart(args.tables_dir, args.out_dir / "cross_dataset_cpu_fps_chart.png")
    make_accuracy_thresholds_chart(args.tables_dir, args.out_dir / "accuracy_thresholds_chart.png")
    make_forest_plot(args.tables_dir, args.out_dir / "hybrid_delta_ci_forest_plot.png")
    print(f"Generated 6 thesis figures in {args.out_dir}")


if __name__ == "__main__":
    main()
