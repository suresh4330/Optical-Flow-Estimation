"""Build a submission-ready Word (.docx) report strictly from verified repo & run artifacts.

Never fabricates numbers: any missing dataset/ablation stays clearly marked `PENDING`.
Automatically embeds verified `*_summary.csv` tables, paired stats, failure cases,
a dynamically computed cross-dataset summary, explicit CPU-vs-GPU disclosures,
limitations, and human-captioned PNG figures from `results/`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Inches, Pt


FIGURE_CAPTIONS: dict[str, str] = {
    "colorwheel_legend.png": "HSV optical flow colorwheel legend (hue = direction, saturation = normalized magnitude).",
    "hybrid_training_curves.png": "Verified pilot_2048 training loss and validation AEPE vs. DIS MEDIUM (Colab T4 training, val indices 0..127 — not held-out).",
    "flying_chairs_pareto.png": "FlyingChairs val512 (n=512, CPU only): Accuracy vs. median end-to-end throughput (log FPS).",
    "flying_chairs_breakdown.png": "FlyingChairs val512 (n=512, CPU only): Metric breakdown across evaluated methods.",
    "sintel_clean_pareto.png": "MPI-Sintel Clean (23/1,041 pairs, zero-shot, CPU only): Accuracy vs. median end-to-end throughput.",
    "sintel_clean_breakdown.png": "MPI-Sintel Clean (23/1,041 pairs, zero-shot, CPU only): Metric breakdown.",
    "sintel_final_pareto.png": "MPI-Sintel Final (23/1,041 pairs, zero-shot, CPU only): Accuracy vs. median end-to-end throughput.",
    "sintel_final_breakdown.png": "MPI-Sintel Final (23/1,041 pairs, zero-shot, CPU only): Metric breakdown.",
    "kitti_2015_pareto.png": "KITTI Flow 2015 aligned (n=25, zero-shot deep/hybrid, CPU only): Accuracy vs. median end-to-end throughput.",
    "kitti_2015_breakdown.png": "KITTI Flow 2015 aligned (n=25, CPU only): Metric breakdown.",
    "kitti_2015_classical_n200_pareto.png": "KITTI Flow 2015 full classical set (n=200, CPU only): Accuracy vs. median end-to-end throughput.",
    "kitti_2015_classical_n200_breakdown.png": "KITTI Flow 2015 full classical set (n=200, CPU only): Metric breakdown.",
    "fc_val512_best_win_02591.png": "Qualitative grid — FlyingChairs val512 best Hybrid win (02591, delta AEPE = -6.721 px vs. DIS MEDIUM).",
    "fc_val512_delta_hybrid_best_win_02591.png": "Delta-EPE map (Hybrid - DIS MEDIUM) — FlyingChairs val512 best win 02591 (blue = improvement).",
    "fc_val512_worst_reg_10202.png": "Qualitative grid — FlyingChairs val512 worst Hybrid regression (10202, delta AEPE = +2.157 px).",
    "fc_val512_delta_hybrid_worst_reg_10202.png": "Delta-EPE map (Hybrid - DIS MEDIUM) — FlyingChairs val512 worst regression 10202 (red = regression).",
    "sintel_clean_best_win_ambush_4__frame_0017.png": "Qualitative grid — Sintel Clean best Hybrid win (ambush_4__frame_0017, delta = -2.574 px).",
    "sintel_clean_delta_hybrid_best_win_ambush_4__frame_0017.png": "Delta-EPE map — Sintel Clean best win ambush_4__frame_0017.",
    "sintel_clean_worst_reg_temple_2__frame_0025.png": "Qualitative grid — Sintel Clean worst Hybrid regression (temple_2__frame_0025, delta = +1.240 px).",
    "sintel_clean_delta_hybrid_worst_reg_temple_2__frame_0025.png": "Delta-EPE map — Sintel Clean worst regression temple_2__frame_0025.",
    "sintel_final_best_win_ambush_2__frame_0011.png": "Qualitative grid — Sintel Final best Hybrid win (ambush_2__frame_0011, delta = -3.911 px).",
    "sintel_final_delta_hybrid_best_win_ambush_2__frame_0011.png": "Delta-EPE map — Sintel Final best win ambush_2__frame_0011 (blue = improvement).",
    "sintel_final_worst_reg_mountain_1__frame_0025.png": "Qualitative grid — Sintel Final worst Hybrid regression (mountain_1__frame_0025, delta = +1.330 px).",
    "sintel_final_delta_hybrid_worst_reg_mountain_1__frame_0025.png": "Delta-EPE map — Sintel Final worst regression mountain_1__frame_0025.",
    "kitti_best_improvement_000014.png": "Qualitative grid — KITTI 2015 best Hybrid case (000014, delta = -0.064 px).",
    "kitti_delta_hybrid_best_improvement_000014.png": "Delta-EPE map — KITTI 2015 sample 000014.",
    "kitti_median_raft_000017.png": "Qualitative grid — KITTI 2015 median RAFT case (000017).",
    "kitti_delta_hybrid_median_raft_000017.png": "Delta-EPE map — KITTI 2015 sample 000017.",
    "kitti_worst_aepe_000000.png": "Qualitative grid — KITTI 2015 highest-AEPE scene (000000).",
    "kitti_delta_hybrid_worst_aepe_000000.png": "Delta-EPE map — KITTI 2015 sample 000000.",
    "kitti_worst_regression_000001.png": "Qualitative grid — KITTI 2015 worst Hybrid regression (000001, delta = +5.925 px).",
    "kitti_delta_hybrid_worst_regression_000001.png": "Delta-EPE map — KITTI 2015 worst regression 000001 (red = regression).",
}


def _add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Light Grid Accent 1"
    for idx, text in enumerate(headers):
        cell = table.rows[0].cells[idx]
        cell.text = text
        for run in cell.paragraphs[0].runs:
            run.bold = True
            run.font.size = Pt(8.5)
    for row in rows:
        cells = table.add_row().cells
        for idx, val in enumerate(row):
            cells[idx].text = str(val)
            for run in cells[idx].paragraphs[0].runs:
                run.font.size = Pt(7.8)


def _embed_generic_csv(doc: Document, heading: str, csv_path: Path) -> None:
    if not csv_path.is_file():
        return
    df = pd.read_csv(csv_path, dtype={"sample_id": str, "sequence": str}).fillna("—")
    if df.empty:
        return
    doc.add_heading(heading, level=3)
    _add_table(doc, list(df.columns), df.astype(str).values.tolist())


def _embed_cross_dataset_summary(doc: Document, tables_dir: Path) -> None:
    specs = [
        ("FlyingChairs val512", "n=512 held-out, in-domain (CPU)", "flying_chairs", "raft_small_ct", "raft_large_ct"),
        ("MPI-Sintel Clean", "23/1,041 pairs, zero-shot (CPU)", "sintel_clean", "raft_small_zs", "raft_large_zs"),
        ("MPI-Sintel Final", "23/1,041 pairs, zero-shot (CPU)", "sintel_final", "raft_small_zs", "raft_large_zs"),
        ("KITTI Flow 2015", "n=25 aligned, zero-shot (CPU)", "kitti_2015", "raft_small_zs", "raft_large_zs"),
    ]
    rows: list[list[str]] = []
    for label, scope, stem, r_small_key, r_large_key in specs:
        sp = tables_dir / f"{stem}_summary.csv"
        pp = tables_dir / f"{stem}_paired_stats.csv"
        if not sp.is_file():
            continue
        df = pd.read_csv(sp).set_index("Method")
        dis_m = f"{df.loc['dis_medium', 'AEPE Mean']:.3f} px" if "dis_medium" in df.index else "—"
        hyb = f"{df.loc['hybrid_pilot_2048', 'AEPE Mean']:.3f} px" if "hybrid_pilot_2048" in df.index else "—"
        rs = f"{df.loc[r_small_key, 'AEPE Mean']:.3f} px" if r_small_key in df.index else "PENDING"
        rl = f"{df.loc[r_large_key, 'AEPE Mean']:.3f} px" if r_large_key in df.index else "PENDING"
        delta, pval = "—", "—"
        if pp.is_file():
            pdf = pd.read_csv(pp)
            m = pdf[pdf.iloc[:, 0].astype(str).str.startswith("hybrid_pilot_2048 − dis_medium")]
            if not m.empty:
                delta = f"{float(m.iloc[0, 2]):+.4f} px"
                pval = str(m.iloc[0, 4])
        rows.append([label, scope, dis_m, hyb, delta, pval, rs, rl])
    if rows:
        doc.add_heading("4.0 Cross-Dataset Executive Summary (CPU Benchmarks Only)", level=2)
        _add_table(
            doc,
            ["Dataset", "Scope / Device", "dis_medium", "hybrid_pilot_2048", "Delta (H-D)", "Wilcoxon p", "raft_small", "raft_large"],
            rows,
        )


def _embed_csv_table_if_present(doc: Document, heading: str, csv_path: Path, note: str) -> None:
    doc.add_heading(heading, level=2)
    if not csv_path.is_file():
        doc.add_paragraph(f"Status: PENDING — verified CSV not yet found at '{csv_path}'. {note}")
        return
    df = pd.read_csv(csv_path)
    keep = [
        c
        for c in (
            "Method",
            "Device",
            "Eval Domain",
            "Params",
            "AEPE (px)",
            "AAE (deg)",
            "Fl-all (%)",
            "Acc<1px (%)",
            "Core FPS (med)",
            "E2E FPS (med)",
            "VRAM (MiB)",
        )
        if c in df.columns
    ]
    sub = df[keep].fillna("—")
    _add_table(doc, list(sub.columns), sub.astype(str).values.tolist())
    doc.add_paragraph(note)
    stem = csv_path.name.replace("_summary.csv", "")
    _embed_generic_csv(doc, f"{stem} — Paired Significance Tests", csv_path.parent / f"{stem}_paired_stats.csv")
    _embed_generic_csv(doc, f"{stem} — Top Failure Cases", csv_path.parent / f"{stem}_failure_cases.csv")


def build_word_report(results_dir: Path, output_path: Path) -> Path:
    doc = Document()
    doc.add_heading("Deep Optical Flow Estimation Benchmark", level=0)
    doc.add_paragraph(
        "Kosha Labs Technical Assignment — Comparing Classical vs. Deep Learning "
        "and Original Hybrid DIS + CNN Optical Flow Refinement"
    )
    doc.add_paragraph("Repository: https://github.com/suresh4330/Optical-Flow-Estimation")

    doc.add_heading("1. Executive Summary & Device Integrity Notice", level=1)
    doc.add_paragraph(
        "This report documents a reproducible optical flow estimation benchmark covering "
        "two classical methods (Farnebäck and DIS), two deep/hybrid methods (RAFT and our "
        "original Hybrid DIS + CNN refiner), plus an optional pure-PyTorch PWC-Net wrapper, "
        "evaluated across FlyingChairs (val512 held-out), MPI-Sintel (Clean/Final, 23/1,041 pairs), "
        "and KITTI Flow 2015 (n=25 aligned + n=200 classical)."
    )
    doc.add_paragraph(
        "Device & Integrity Disclosure: ALL benchmark accuracy, latency (ms), and throughput (FPS) "
        "results in Sections 4.0 and 4.2–4.6 were measured strictly on a Windows 11 8-core CPU "
        "(torch 2.13.0+cpu, torchvision 0.28.0+cpu, cv2 5.0.0, 7.82 GB RAM). They are NOT GPU benchmarks. "
        "Only the preliminary pilot_2048 training run (Section 4.1) executed on a Google Colab NVIDIA T4 "
        "GPU (5864.2 MiB peak training VRAM). No experimental metrics have been fabricated; unexecuted "
        "items remain explicitly marked PENDING."
    )

    doc.add_heading("2. Assignment Criteria Traceability", level=1)
    _add_table(
        doc,
        ["Assignment Requirement", "Implementation", "Status"],
        [
            ["2 Classical Methods", "Farnebäck (default, large_motion) & DIS (ULTRAFAST/FAST/MEDIUM)", "Verified on FlyingChairs, Sintel & KITTI (CPU)"],
            ["2+ ML/DL Methods", "RAFT (large/small), Hybrid DIS+CNN (original), PWC-Net (optional)", "RAFT & Hybrid verified (CPU); PWC-Net skipped"],
            ["Public Datasets", "FlyingChairs (val512), MPI-Sintel (23/1,041), KITTI Flow 2015", "CRC-verified & evaluated (CPU)"],
            ["Proper KPIs", "AEPE, AAE, Fl-all, Acc<1/3/5px, regimes, warp PSNR/SSIM, FPS, Params", "Automated CSV/MD/LaTeX/PNG pipeline"],
            ["Out-of-the-Box Thinking", "Zero-init physics-informed Hybrid DIS+CNN + v0–v6 ablations", "Architecture + pilot verified; ablations pending"],
        ],
    )

    doc.add_heading("3. Methodology & Out-of-the-Box Thinking", level=1)
    doc.add_heading("3.1 Classical, Deep, and Optional Methods", level=2)
    for bullet in (
        "Farnebäck (CPU): OpenCV polynomial expansion (default and large_motion configs), rooted in classical brightness-constancy optical flow (Horn & Schunck, 1981; Farnebäck, 2003).",
        "DIS (CPU): OpenCV Dense Inverse Search (ULTRAFAST, FAST, MEDIUM presets; Kroeger et al., 2016).",
        "RAFT (CPU evaluated; GPU supported): Torchvision raft_large (20 updates, 5.26M params) & raft_small (12 updates, 0.99M params). C_T_V2 weights are tagged in-domain on FlyingChairs and zero-shot on Sintel/KITTI.",
        "PWC-Net (Optional 3rd DL model): Pure-PyTorch Sun et al. (2018) compatible (no CuPy); strictly skips unless verified external weights exist (allow_download=false, allow_random_init=false).",
    ):
        doc.add_paragraph(bullet, style="List Bullet")

    doc.add_heading("3.2 Original Contribution: Hybrid DIS + CNN Refinement", level=2)
    doc.add_paragraph(
        "Rather than regressing flow from scratch, Hybrid DIS + CNN anchors optimization on the "
        "classical DIS flow f0 and refines residuals via a lightweight GroupNorm + SiLU U-Net "
        "(base_channels=32, depth=4, bilinear upsampling, 2,253,795 params) conditioned on I1, backward-warped "
        "W(I2, f0), photometric residual I1 - W(I2, f0), normalized flow f0 / 20, Sobel edge magnitude, "
        "and Sundaram et al. (2010) forward-backward consistency error + binary mask."
    )
    doc.add_paragraph(
        "A zero-initialized residual head (optionally scaled by a learned confidence gate alpha in (0, 1)) "
        "guarantees exact step-0 identity (f_hat == f0). Training uses a mask-safe composite loss: "
        "motion-boundary weighted Charbonnier EPE (eps=0.01, q=0.4, boundary_weight=2.0), edge-aware "
        "smoothness (weight=0.02, beta=10.0), optional 2-iteration cascaded warping, and optional "
        "heteroscedastic log-variance uncertainty (weight=0.05)."
    )

    doc.add_heading("3.3 KPI Definitions & Fairness Controls", level=2)
    for bullet in (
        "Accuracy KPIs: AEPE (px), Barron/Baker AAE (deg), KITTI Fl-all (EPE > 3 px AND rel > 5%), Acc<1/3/5px (%), plus occlusion/speed/boundary/foreground regime breakdowns and warped photometric RMSE/PSNR/SSIM.",
        "Efficiency KPIs: Warm-up excluded; separate core time and end-to-end wall-clock latency (explicitly including full CPU DIS forward/backward prepass for Hybrid), CPU RSS delta (MiB), parameter counts, and CUDA VRAM only when executed on GPU.",
        "Leakage Prevention & Statistics: Disjoint FlyingChairs val512 (indices 128..639, SHA-256 37b9f01b...fcafd) excludes pilot_2048 val indices 0..127; paired bootstrap 95% CIs (5,000 resamples) and two-sided Wilcoxon signed-rank tests.",
    ):
        doc.add_paragraph(bullet, style="List Bullet")

    doc.add_heading("4. Experimental Results", level=1)
    tables_dir = results_dir / "tables"
    _embed_cross_dataset_summary(doc, tables_dir)

    doc.add_heading("4.1 Preliminary Pilot (Verified training_log.csv — Colab T4 Training, Not Held-Out)", level=2)
    doc.add_paragraph(
        "Hybrid pilot_2048 (2,253,795 params, DIS=MEDIUM, base_channels=32, depth=4, fb=True, gate=True, "
        "sha256=70f403029f133747e329b4d38ad2971a08d1c747f587180bb996e511fde87577) trained 3 epochs on "
        "2,048 FlyingChairs train / 128 val pairs (indices 0..127, Colab T4, peak training VRAM 5864.2 MiB): "
        "AEPE progressed 3.7037 -> 3.6019 -> 3.5487 px vs. DIS = 4.1512 px (delta = -0.6025 px); "
        "Fl-all improved 17.31% -> 15.04%; Acc<1px = 73.85%, Acc<3px = 84.95%, Acc<5px = 88.62%. "
        "Because indices 0..127 were used for model selection, this pilot is NOT substituted for held-out results."
    )

    _embed_csv_table_if_present(
        doc,
        "4.2 FlyingChairs Held-Out Validation (val512, n=512, Indices 128..639, CPU Only)",
        tables_dir / "flying_chairs_summary.csv",
        "Official held-out val512 pairs (02591..22867, SHA-256 verified, per-file CRC-32 verified). "
        "hybrid_pilot_2048 improves -0.6928 px vs. dis_medium (p=1.302e-64; best win 02591: -6.7205 px). "
        "raft_small_ct had 2 laptop sleep pauses (pairs 28-29); median FPS (0.58) unaffected. raft_large_ct & PWC-Net pending.",
    )
    _embed_csv_table_if_present(
        doc,
        "4.3 MPI-Sintel Clean (23/1,041 Pairs, 1 Mid-Frame/Seq, Zero-Shot, CPU Only)",
        tables_dir / "sintel_clean_summary.csv",
        "Partial sequence-stratified evaluation (23 of 1,041 pairs). Both hybrid_pilot_2048 and RAFT C_T_V2 are zero-shot on Sintel. "
        "hybrid_pilot_2048 improves -0.2533 px vs. dis_medium (p=0.3765) and -0.8759 px vs. dis_fast (p=6.387e-04).",
    )
    _embed_csv_table_if_present(
        doc,
        "4.4 MPI-Sintel Final (23/1,041 Pairs, 1 Mid-Frame/Seq, Zero-Shot, CPU Only)",
        tables_dir / "sintel_final_summary.csv",
        "Partial sequence-stratified evaluation (23 of 1,041 pairs, motion blur/fog). Both hybrid_pilot_2048 and RAFT C_T_V2 are zero-shot. "
        "hybrid_pilot_2048 improves -0.4780 px vs. dis_medium (95% CI [-1.0215, -0.0107], p=0.06504; "
        "ambush_2 win: -3.9110 px) and -0.6404 px vs. dis_fast (p=1.118e-03).",
    )
    _embed_csv_table_if_present(
        doc,
        "4.5 KITTI Flow 2015 — Aligned 8-Method Comparison (n=25, CPU Only, SHA-256 Verified)",
        tables_dir / "kitti_2015_summary.csv",
        "Verified merged run on Windows 11 8-core CPU (torch 2.13.0+cpu, cv2 5.0.0, seed 42, n_warmup=5; "
        "sample_ids_sha256=016ce789988771ead625df899bfaec029afdb62e5bb9128e5ad71d094c1bf449). "
        "Both hybrid_pilot_2048 and RAFT C_T_V2 are zero-shot on KITTI. Key finding: hybrid_pilot_2048 "
        "beats Farnebäck by -6.0664 to -7.3566 px (p=5.96e-08) and ties dis_fast (p=0.9158), but regresses "
        "+1.4220 px vs. dis_medium (p=1.192e-07) under zero-shot transfer to large-motion driving scenes. "
        "PWC-Net and T4 GPU profiling remain pending.",
    )
    _embed_csv_table_if_present(
        doc,
        "4.6 KITTI Flow 2015 — Full Official Classical Set (n=200, CPU Only)",
        tables_dir / "kitti_2015_classical_n200_summary.csv",
        "Verified real run across all 200 official KITTI Flow 2015 pairs on CPU. dis_medium beats "
        "farneback_default by -11.1890 px (p=2.741e-34) and farneback_tuned by -10.3142 px (p=2.156e-34).",
    )

    doc.add_heading("5. Limitations & Scope Disclosures", level=1)
    for bullet in (
        "CPU-Only Benchmark Inference (NOT GPU): All reported FPS/latency benchmark figures across Sections 4.0 and 4.2–4.6 were measured on a Windows 11 8-core CPU (7.82 GB RAM). No CUDA inference FPS or inference VRAM profiling exists yet; only pilot_2048 training executed on a Colab T4 GPU.",
        "Partial MPI-Sintel Evaluation: Clean and Final passes cover 23 / 1,041 official training pairs (1 deterministic mid-frame per sequence, zero-shot). Full 1,041-pair evaluation and raft_large_indomain remain PENDING.",
        "Missing PWC-Net External Weights: network-default.pytorch is unavailable (allow_download=false, allow_random_init=false); PWC-Net is honestly skipped rather than run with random weights.",
        "Missing raft_large_ct on FlyingChairs val512: raft_small_ct completed all 512 pairs (with 2 laptop sleep pauses on pairs 28–29; median FPS 0.58 unaffected). raft_large_ct remains PENDING.",
        "No Full 40-Epoch Training or v0–v6 Ablations: hybrid_pilot_2048 trained for only 3 epochs on 2,048 FlyingChairs pairs (val indices 0..127 excluded from val512). Full 40-epoch convergence on 22,232 pairs and v0–v6 ablations remain PENDING.",
        "Hybrid Prepass Latency & Driving Domain Shift: End-to-end Hybrid timing includes the CPU DIS forward/backward prepass. Zero-shot transfer regresses +1.4220 px vs. dis_medium on large-motion KITTI 2015 scenes.",
    ):
        doc.add_paragraph(bullet, style="List Bullet")

    figs_dir = results_dir / "figures"
    if figs_dir.is_dir():
        pngs = sorted(figs_dir.rglob("*.png"))
        if pngs:
            doc.add_heading("6. Generated Figures & Qualitative Visuals", level=1)
            for idx, png in enumerate(pngs, 1):
                caption = FIGURE_CAPTIONS.get(png.name, png.name)
                doc.add_paragraph(f"Figure {idx}. {caption}", style="Caption")
                doc.add_picture(str(png), width=Inches(6.2))

    doc.add_heading("7. Reproducibility & Submission Artifacts", level=1)
    doc.add_paragraph(
        "Regenerate every submission deliverable directly from the verified CSV/PNG artifacts:\n"
        "  1) python scripts/build_word_report.py\n"
        "  2) python scripts/build_overleaf_bundle.py --zip\n"
        "  3) python scripts/build_presentation.py\n\n"
        "For optional future Colab T4 GPU runs (full 40-epoch training, v0–v6 ablations, full Sintel 1,041, "
        "and CUDA FPS/VRAM profiling), run notebooks/02_colab_benchmark_suite.ipynb Cell 1 on an active "
        "T4 GPU runtime and refresh the scripts above after copying lightweight summary files to results/."
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Word (.docx) benchmark report from verified artifacts.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("report/Optical_Flow_Benchmark_Report.docx"))
    args = parser.parse_args()
    out = build_word_report(args.results_dir, args.out)
    print(f"Wrote Word report: {out}")


if __name__ == "__main__":
    main()
