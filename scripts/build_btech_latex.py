"""Build a complete, Overleaf-ready Final-Year B.Tech CS Project Report in LaTeX.

Outputs:
  - report/btech_report/main.tex
  - report/btech_report/references.bib
  - report/btech_report/tables/*.tex  (generated verbatim from results/tables/*.csv)
  - report/btech_report/figures/*.png (6 thesis diagrams/plots + referenced benchmark figures)
  - report/Optical_Flow_BTech_Report_Overleaf.zip (gitignored local one-click Overleaf upload)

Zero fabricated numbers, names, approvals, citations, or unverified claims.
"""

from __future__ import annotations

import argparse
import re
import shutil
import zipfile
from pathlib import Path

import pandas as pd

from btech_report_data import (
    FIGS_DIR,
    PROVENANCE_RECORDS,
    ROOT,
    TABLES_DIR,
    cross_dataset_rows,
    latex_escape,
    load_all_tables,
)


def _df_to_latex_table(
    df: pd.DataFrame,
    columns: list[str],
    headers: list[str],
    col_spec: str,
    caption: str,
    label: str,
    *,
    fontsize: str = r"\scriptsize",
) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        fontsize,
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\linewidth}{!}{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        cells = [latex_escape(row[c]) if c in df.columns else "---" for c in columns]
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def _write_generated_tables(tables_out: Path, tables: dict[str, pd.DataFrame]) -> None:
    tables_out.mkdir(parents=True, exist_ok=True)

    # 1. Cross-dataset summary table
    cd = cross_dataset_rows(tables)
    cd_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Dataset & Scope / Domain (Device) & \texttt{dis\_medium} & \texttt{hybrid\_pilot\_2048} & $\Delta$ (H$-$D) & 95\% CI & Wilcoxon $p$ & \texttt{raft\_small} & \texttt{raft\_large} \\",
        r"\midrule",
    ]
    for r in cd:
        cd_lines.append(
            f"{latex_escape(r['dataset'])} & {latex_escape(r['scope'])} & "
            f"{latex_escape(r['dis_medium'])} & {latex_escape(r['hybrid'])} & "
            f"{latex_escape(r['delta'])} & {latex_escape(r['ci'])} & "
            f"{latex_escape(r['p'])} & {latex_escape(r['raft_small'])} & "
            f"{latex_escape(r['raft_large'])} \\\\"
        )
    cd_lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Cross-dataset mean AEPE (px) comparison across all four verified CPU benchmarks. All \texttt{FPS} and latency values in this report are CPU measurements; \texttt{raft\_large\_ct} on FlyingChairs \texttt{val512} remains \texttt{PENDING}.}",
        r"\label{tab:cross_dataset_summary}",
        r"\end{table}",
        "",
    ])
    (tables_out / "cross_dataset_summary.tex").write_text("\n".join(cd_lines), encoding="utf-8")

    # 2. Full metric tables for each dataset
    sum_cols = [
        "Method", "Device", "Eval Domain", "Params", "AEPE (px)",
        "AAE (deg)", "Fl-all (%)", "Acc<1px (%)", "Acc<3px (%)", "Acc<5px (%)",
        "Core FPS (med)", "E2E FPS (med)", "Core ms (med)", "E2E ms (med)", "RSS Δ (MiB)",
    ]
    sum_headers = [
        "Method", "Dev.", "Domain", "Params", "AEPE (px)",
        "AAE (deg)", r"Fl-all (\%)", r"$<$1px (\%)", r"$<$3px (\%)", r"$<$5px (\%)",
        "Core FPS", "E2E FPS", "Core ms", "E2E ms", r"RSS $\Delta$",
    ]
    specs = [
        ("flying_chairs_summary", "flying_chairs_full.tex", "FlyingChairs held-out validation (\\texttt{val512}, $n=512$, indices \\texttt{128..639}, CPU only). \\texttt{raft\\_small\\_ct} encountered two brief laptop sleep pauses (pairs 28--29); median FPS is unaffected.", "tab:fc_full"),
        ("sintel_clean_summary", "sintel_clean_full.tex", "MPI-Sintel Clean pass ($23/1{,}041$ pairs, 1 deterministic mid-frame per official sequence, zero-shot, CPU only).", "tab:sc_full"),
        ("sintel_final_summary", "sintel_final_full.tex", "MPI-Sintel Final pass ($23/1{,}041$ pairs, 1 deterministic mid-frame per official sequence, motion blur/defocus, zero-shot, CPU only).", "tab:sf_full"),
        ("kitti_2015_summary", "kitti_2015_full.tex", "KITTI Flow 2015 aligned multi-family benchmark ($n=25$, samples \\texttt{000000}--\\texttt{000024}, native $375\\times1242$, zero-shot deep/hybrid, CPU only).", "tab:kitti25_full"),
        ("kitti_2015_classical_n200_summary", "kitti_2015_n200_full.tex", "KITTI Flow 2015 full official classical benchmark ($n=200$, native $375\\times1242$, CPU only).", "tab:kitti200_full"),
    ]
    for key, fname, cap, lbl in specs:
        df = tables[key].copy()
        for col in ("Core ms (med)", "E2E ms (med)"):
            df[col] = df[col].map(lambda v: f"{float(v):.2f}")
        for col in ("Core FPS (med)", "E2E FPS (med)"):
            df[col] = df[col].map(lambda v: f"{float(v):.2f}")
        df["RSS Δ (MiB)"] = df["RSS Δ (MiB)"].map(lambda v: f"{float(v):.1f}")
        (tables_out / fname).write_text(
            _df_to_latex_table(df, sum_cols, sum_headers, "lllcccccccccccc", cap, lbl),
            encoding="utf-8",
        )

    # 3. Pilot training log table
    log = tables["pilot_2048_training_log"].copy()
    log_cols = ["epoch", "lr", "train_loss_total", "val_loss", "val_aepe", "val_dis_aepe", "val_delta_vs_dis", "val_fl_all", "val_acc_1px_pct", "val_acc_3px_pct", "val_acc_5px_pct", "epoch_time_s", "peak_vram_mb"]
    log_fmt = log.copy()
    log_fmt["epoch"] = log_fmt["epoch"].astype(int).astype(str)
    log_fmt["lr"] = log_fmt["lr"].map(lambda v: f"{float(v):.2e}")
    for c in ("train_loss_total", "val_loss", "val_aepe", "val_dis_aepe", "val_delta_vs_dis"):
        log_fmt[c] = log_fmt[c].map(lambda v: f"{float(v):.4f}")
    for c in ("val_fl_all", "val_acc_1px_pct", "val_acc_3px_pct", "val_acc_5px_pct"):
        log_fmt[c] = log_fmt[c].map(lambda v: f"{float(v):.2f}")
    log_fmt["epoch_time_s"] = log_fmt["epoch_time_s"].map(lambda v: f"{float(v):.2f}")
    log_fmt["peak_vram_mb"] = log_fmt["peak_vram_mb"].map(lambda v: f"{float(v):.1f}")
    (tables_out / "pilot_training_log.tex").write_text(
        _df_to_latex_table(
            log_fmt,
            log_cols,
            ["Ep.", "LR", "Tr. Loss", "Val Loss", "Val AEPE", "DIS AEPE", r"$\Delta$", r"Fl-all (\%)", r"$<$1px", r"$<$3px", r"$<$5px", "Time (s)", "VRAM (MiB)"],
            "ccccccccccccc",
            r"Verified \texttt{pilot\_2048} training log (Colab T4 GPU, 2{,}048 train / 128 val indices \texttt{0..127}, 3 epochs; \emph{not} held-out benchmark evaluation).",
            "tab:pilot_log",
        ),
        encoding="utf-8",
    )

    # 4. Paired stats tables (all 5)
    for stem, lbl, desc in [
        ("flying_chairs", "tab:ps_fc", r"FlyingChairs \texttt{val512} ($n=512$, CPU)"),
        ("sintel_clean", "tab:ps_sc", r"MPI-Sintel Clean ($23/1{,}041$ pairs, CPU)"),
        ("sintel_final", "tab:ps_sf", r"MPI-Sintel Final ($23/1{,}041$ pairs, CPU)"),
        ("kitti_2015", "tab:ps_k25", r"KITTI Flow 2015 aligned ($n=25$, CPU)"),
        ("kitti_2015_classical_n200", "tab:ps_k200", r"KITTI Flow 2015 classical ($n=200$, CPU)"),
    ]:
        pf = tables[f"{stem}_paired_stats"].copy()
        pf["Mean Δaepe"] = pf["Mean Δaepe"].map(lambda v: f"{float(v):+.4f}")
        (tables_out / f"{stem}_paired_stats.tex").write_text(
            _df_to_latex_table(
                pf,
                list(pf.columns),
                [r"Comparison ($A - B$)", r"$N$", r"Mean $\Delta$AEPE (px)", r"95\% Bootstrap CI", r"Wilcoxon $p$"],
                "lcccc",
                f"Paired non-parametric significance tests (5{{,}}000 bootstrap resamples, two-sided Wilcoxon signed-rank) on {desc}.",
                lbl,
            ),
            encoding="utf-8",
        )

    # 5. Failure case tables (top wins & worst regressions + highest AEPE)
    for stem, lbl, desc in [
        ("flying_chairs", "tab:fail_fc", r"FlyingChairs \texttt{val512}"),
        ("sintel_clean", "tab:fail_sc", r"MPI-Sintel Clean"),
        ("sintel_final", "tab:fail_sf", r"MPI-Sintel Final"),
        ("kitti_2015", "tab:fail_k25", r"KITTI Flow 2015 ($n=25$)"),
    ]:
        fc = tables[f"{stem}_failure_cases"].copy()
        for c in ("aepe", "aae_deg", "fl_all", "acc_1px_pct"):
            fc[c] = fc[c].map(lambda v: f"{float(v):.2f}" if pd.notna(v) else "---")
        for c in ("baseline_aepe", "delta_aepe"):
            fc[c] = fc[c].map(lambda v: f"{float(v):+.3f}" if (c == "delta_aepe" and pd.notna(v)) else (f"{float(v):.2f}" if pd.notna(v) else "---"))
        (tables_out / f"{stem}_failure_cases.tex").write_text(
            _df_to_latex_table(
                fc,
                ["category", "sample_id", "aepe", "baseline_aepe", "delta_aepe", "aae_deg", "fl_all", "acc_1px_pct"],
                ["Category", "Sample ID", "Hybrid AEPE", "DIS AEPE", r"$\Delta$AEPE", "AAE (deg)", r"Fl-all (\%)", r"$<$1px (\%)"],
                "llcccccc",
                f"Failure-case and top-improvement breakdown for \\texttt{{hybrid\\_pilot\\_2048}} vs.\\ \\texttt{{dis\\_medium}} on {desc} (negative $\\Delta$AEPE = Hybrid better).",
                lbl,
            ),
            encoding="utf-8",
        )

    # 6. Provenance SHA-256 table
    prov_df = pd.DataFrame([
        {"Artifact": p.artifact, "Scope": p.scope, "Size / Params": p.size_note, "SHA-256 Digest": p.sha256[:32] + "..."}
        for p in PROVENANCE_RECORDS
    ])
    (tables_out / "provenance.tex").write_text(
        _df_to_latex_table(
            prov_df,
            ["Artifact", "Scope", "Size / Params", "SHA-256 Digest"],
            ["Artifact", "Scope", "Size / Params", "SHA-256 (prefix 32 hex; full in Appendix D)"],
            "llll",
            r"SHA-256 integrity provenance summary for checkpoints, logs, and sample-ID manifests.",
            "tab:provenance",
        ),
        encoding="utf-8",
    )


def _copy_figures(figs_out: Path) -> list[str]:
    figs_out.mkdir(parents=True, exist_ok=True)
    needed_from_results = [
        "colorwheel_legend.png",
        "hybrid_training_curves.png",
        "flying_chairs_pareto.png",
        "flying_chairs_breakdown.png",
        "sintel_clean_pareto.png",
        "sintel_clean_breakdown.png",
        "sintel_final_pareto.png",
        "sintel_final_breakdown.png",
        "kitti_2015_pareto.png",
        "kitti_2015_breakdown.png",
        "kitti_2015_classical_n200_pareto.png",
        "qualitative/fc_val512_best_win_02591.png",
        "qualitative/fc_val512_delta_hybrid_best_win_02591.png",
        "qualitative/fc_val512_delta_hybrid_worst_reg_10202.png",
        "qualitative/sintel_clean_best_win_ambush_4__frame_0017.png",
        "qualitative/sintel_clean_delta_hybrid_best_win_ambush_4__frame_0017.png",
        "qualitative/sintel_final_best_win_ambush_2__frame_0011.png",
        "qualitative/sintel_final_delta_hybrid_best_win_ambush_2__frame_0011.png",
        "qualitative/sintel_final_delta_hybrid_worst_reg_mountain_1__frame_0025.png",
        "qualitative/kitti_worst_regression_000001.png",
        "qualitative/kitti_delta_hybrid_worst_regression_000001.png",
        "qualitative/kitti_best_improvement_000014.png",
    ]
    copied = []
    for rel in needed_from_results:
        src = FIGS_DIR / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing figure in results/figures: {src}")
        dst = figs_out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(rel)
    return copied


def _render_main_tex() -> str:
    return r"""\documentclass[11pt,a4paper,oneside]{report}

\usepackage[a4paper,top=1in,bottom=1in,left=1in,right=0.95in]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{graphicx}
\usepackage{float}
\usepackage{caption}
\usepackage{subcaption}
\usepackage{xcolor}
\usepackage{enumitem}
\usepackage{fancyhdr}
\usepackage{titlesec}
\usepackage{listings}
\usepackage{microtype}
\usepackage{hyperref}

\definecolor{Navy}{HTML}{0F172A}
\definecolor{Teal}{HTML}{0F766E}
\definecolor{Slate}{HTML}{475569}
\definecolor{CodeBG}{HTML}{F8FAFC}
\definecolor{CodeBorder}{HTML}{CBD5E1}

\hypersetup{
  colorlinks=true,
  linkcolor=Navy,
  citecolor=Teal,
  urlcolor=Teal,
  pdftitle={Deep Optical Flow Estimation Benchmark: Classical vs. Deep Learning and Hybrid DIS+CNN Refinement},
  pdfauthor={[Student Name Placeholder]}
}

\titleformat{\chapter}[display]
  {\normalfont\huge\bfseries\color{Navy}}
  {\chaptertitlename\ \thechapter}{12pt}{\Huge}
\titlespacing*{\chapter}{0pt}{-18pt}{18pt}
\titleformat{\section}{\normalfont\Large\bfseries\color{Navy}}{\thesection}{0.8em}{}
\titleformat{\subsection}{\normalfont\large\bfseries\color{Teal}}{\thesubsection}{0.7em}{}

\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small\color{Slate}\leftmark}
\fancyhead[R]{\small\color{Slate}Optical Flow Estimation Benchmark}
\fancyfoot[L]{\small\color{Slate}B.Tech. Computer Science Project Report}
\fancyfoot[R]{\small\color{Navy}\thepage}
\renewcommand{\headrulewidth}{0.4pt}
\renewcommand{\footrulewidth}{0.4pt}

\fancypagestyle{plain}{
  \fancyhf{}
  \fancyfoot[L]{\small\color{Slate}B.Tech. Computer Science Project Report}
  \fancyfoot[R]{\small\color{Navy}\thepage}
  \renewcommand{\headrulewidth}{0pt}
  \renewcommand{\footrulewidth}{0.4pt}
}

\lstset{
  basicstyle=\ttfamily\scriptsize,
  backgroundcolor=\color{CodeBG},
  frame=single,
  rulecolor=\color{CodeBorder},
  breaklines=true,
  showstringspaces=false,
  tabsize=2,
  columns=fullflexible
}

\captionsetup{font=small,labelfont={bf,color=Navy}}
\setlength{\parskip}{5pt}
\setlength{\parindent}{0pt}

\begin{document}

% ======================================================================
% TITLE PAGE
% ======================================================================
\begin{titlepage}
\thispagestyle{empty}
\centering
\vspace*{0.8cm}
{\large\bfseries\color{Slate} [NAME OF UNIVERSITY / INSTITUTE PLACEHOLDER]\par}
\vspace{0.2cm}
{\normalsize\color{Slate} Department of Computer Science and Engineering\par}
\vspace{0.2cm}
{\normalsize\color{Slate} [City, State, Country -- Academic Year Placeholder]\par}

\vspace{1.2cm}
\textcolor{Teal}{\rule{0.75\textwidth}{2pt}}\\[0.7cm]
{\Huge\bfseries\color{Navy} Deep Optical Flow Estimation Benchmark:\par}
\vspace{0.25cm}
{\LARGE\bfseries\color{Teal} Classical Methods vs.\ Deep Learning and a Physics-Informed Hybrid DIS + CNN Refiner\par}
\vspace{0.4cm}
\textcolor{Teal}{\rule{0.75\textwidth}{2pt}}

\vspace{1.2cm}
{\large A Project Report Submitted in Partial Fulfillment of the Requirements\\
for the Degree of\par}
\vspace{0.3cm}
{\Large\bfseries Bachelor of Technology (B.Tech.)\par}
{\large in\par}
{\Large\bfseries Computer Science and Engineering\par}

\vspace{1.5cm}
\begin{tabular}{rl}
\textbf{Submitted by:} & [Student Name Placeholder] \\
\textbf{Roll / Reg.\ No.:} & [University Roll Number Placeholder] \\
\textbf{Under the Guidance of:} & [Supervisor Name \& Designation Placeholder] \\
\textbf{Technical Track:} & Kosha Labs Technical Assignment \\
\textbf{Source Repository:} & \url{https://github.com/suresh4330/Optical-Flow-Estimation} \\
\textbf{Verified Benchmark Commit:} & \texttt{0bc1bf7} (Docs baseline: \texttt{184ad85}) \\
\end{tabular}

\vfill
{\small\color{Slate} Submission Status: Verified CPU Cross-Dataset Benchmarks + Colab T4 Hybrid Pilot Training\\
\textbf{Note:} Unprovided personal, institutional, and approval details are intentionally kept as placeholders.}
\end{titlepage}

% ======================================================================
% FRONT MATTER (ROMAN NUMERALS)
% ======================================================================
\pagenumbering{roman}
\setcounter{page}{2}

\chapter*{Certificate}
\addcontentsline{toc}{chapter}{Certificate}
\vspace{0.8cm}
\noindent\textit{[PLACEHOLDER --- This certificate page is intentionally left unapproved until completed and signed by the student's university and project supervisor.]}

\vspace{1.0cm}
This is to certify that the project report entitled \textbf{``Deep Optical Flow Estimation Benchmark: Classical Methods vs.\ Deep Learning and a Physics-Informed Hybrid DIS + CNN Refiner''} submitted by \textbf{[Student Name Placeholder]} (Roll No.\ \textbf{[Roll Number Placeholder]}) in partial fulfillment of the requirements for the award of the degree of \textbf{Bachelor of Technology in Computer Science and Engineering} at \textbf{[University / Institute Name Placeholder]} is a record of work carried out under my supervision during the academic year \textbf{[Academic Year Placeholder]}.

\vspace{2.6cm}
\noindent
\begin{tabular}{p{0.46\textwidth} p{0.46\textwidth}}
\textbf{[Supervisor Name Placeholder]} & \textbf{[Head of Department Placeholder]} \\
{[Designation / Department]} & Head, Department of CSE \\
{[Institution Name Placeholder]} & {[Institution Name Placeholder]} \\
Date: \underline{\hspace{3.5cm}} & Date: \underline{\hspace{3.5cm}} \\
\end{tabular}

\clearpage
\chapter*{Declaration}
\addcontentsline{toc}{chapter}{Declaration}
\vspace{0.8cm}
\noindent\textit{[PLACEHOLDER --- To be signed by the student prior to formal university submission.]}

\vspace{1.0cm}
I, \textbf{[Student Name Placeholder]}, hereby declare that the project report entitled \textbf{``Deep Optical Flow Estimation Benchmark: Classical Methods vs.\ Deep Learning and a Physics-Informed Hybrid DIS + CNN Refiner''} is my original academic work based on the verified implementation and experimental outputs stored in the repository \url{https://github.com/suresh4330/Optical-Flow-Estimation}. All external datasets, pretrained weights, algorithms, and prior publications used in this study have been appropriately cited and disclosed.

I further affirm that no experimental metrics have been fabricated, altered, or misrepresented. Unexecuted experiments (such as full 40-epoch training, single-axis ablations \texttt{v0}--\texttt{v6}, external PWC-Net evaluation, \texttt{raft\_large\_ct} on FlyingChairs \texttt{val512}, full 1{,}041-pair MPI-Sintel evaluation, and CUDA GPU inference profiling) are explicitly labeled \texttt{PENDING}.

\vspace{2.4cm}
\noindent\textbf{Signature:} \underline{\hspace{6cm}}\\[0.5cm]
\textbf{Name:} [Student Name Placeholder]\\
\textbf{Roll No.:} [University Roll Number Placeholder]\\
\textbf{Place:} [City Placeholder] \hfill \textbf{Date:} \underline{\hspace{3.5cm}}

\clearpage
\chapter*{Acknowledgement}
\addcontentsline{toc}{chapter}{Acknowledgement}
I express my sincere gratitude to my project supervisor, \textbf{[Supervisor Name Placeholder]}, and the faculty of the Department of Computer Science and Engineering at \textbf{[University / Institute Name Placeholder]} for their guidance and technical feedback during the course of this work.

I also gratefully acknowledge the open-source research communities who released the datasets, libraries, and baseline models that made this reproducible benchmark possible: the University of Freiburg Computer Vision Group (FlyingChairs), the Max Planck Institute for Intelligent Systems (MPI-Sintel), the Karlsruhe Institute of Technology / Toyota Technological Institute at Chicago (KITTI Flow 2015), OpenCV, PyTorch, Torchvision, SciPy, and Matplotlib.

Finally, I thank my peers and family for their encouragement throughout the engineering, validation, and documentation phases of this project.

\vspace{1.2cm}
\hfill [Student Name Placeholder]

\clearpage
\chapter*{Abstract}
\addcontentsline{toc}{chapter}{Abstract}
Optical flow estimation---recovering dense per-pixel two-dimensional motion fields between consecutive video frames---is a foundational building block in autonomous navigation, robotics, video stabilization, frame interpolation, and scene understanding. While classical approaches offer deterministic, training-free speed on commodity CPUs, end-to-end deep neural networks achieve dramatically lower endpoint errors at elevated parameter and compute cost. This report presents \texttt{flowbench}, a reproducible, leakage-controlled optical flow estimation benchmark comparing two classical algorithms (\textbf{Farneb\"ack} and \textbf{Dense Inverse Search [DIS]}), an end-to-end deep neural architecture (\textbf{RAFT-Small} and \textbf{RAFT-Large}, plus a pure-PyTorch \textbf{PWC-Net} wrapper enforcing opt-in external weights), and an original \textbf{Hybrid DIS + CNN Residual Refinement} architecture (\texttt{HybridDISRefiner}, 2{,}253{,}795 parameters).

The proposed Hybrid architecture anchors optimization on classical \texttt{DIS MEDIUM} flow via an exact zero-initialized residual head modulated by a learned confidence gate $\alpha \in (0,1)$, conditioned on RGB frame $I_1$, normalized initial flow $f_0/20$, backward-warped $W(I_2,f_0)$, photometric warp residual $I_1 - W(I_2,f_0)$, Sobel edge magnitude $\|\nabla I_1\|_2$, and Sundaram et al.\ forward-backward consistency error and binary mask (14 input channels total). A preliminary pilot checkpoint (\texttt{pilot\_2048}) was trained for 3 epochs on 2{,}048 FlyingChairs pairs on a Google Colab NVIDIA T4 GPU (5{,}864.2\,MiB peak training VRAM), reducing pilot validation AEPE (\texttt{indices 0..127}) from 4.1512\,px to 3.5487\,px ($\Delta = -0.6025$\,px).

All benchmark evaluations were executed strictly on a \textbf{Windows 11 8-core CPU} (\texttt{torch 2.13.0+cpu}, \texttt{cv2 5.0.0}, 7.82\,GB RAM)---they are \emph{not} GPU inference benchmarks. Across the strictly disjoint official FlyingChairs held-out validation set (\texttt{val512}, $n=512$, indices \texttt{128..639}), \texttt{hybrid\_pilot\_2048} reduces AEPE from $4.691\pm4.475$\,px (\texttt{dis\_medium}) to $3.998\pm4.034$\,px ($\Delta=-0.6928$\,px, 95\% CI $[-0.7807,-0.6098]$, Wilcoxon $p=1.302\times10^{-64}$), Fl-all from 19.54\% to 17.36\%, and AAE from $14.81^\circ$ to $13.23^\circ$, while \texttt{raft\_small\_ct} reaches $2.125\pm1.837$\,px. Under strict zero-shot transfer to sequence-stratified \textbf{MPI-Sintel} (23 sampled pairs out of 1{,}041 total per pass; 1 deterministic mid-frame from every official sequence), \texttt{hybrid\_pilot\_2048} improves over \texttt{dis\_medium} on both Clean ($6.226\to5.972$\,px, $\Delta=-0.2533$\,px, $p=0.3765$) and motion-blurred Final ($8.157\to7.679$\,px, $\Delta=-0.4780$\,px, CI $[-1.0215,-0.0107]$, $p=0.06504$), while significantly beating \texttt{dis\_fast} and both Farneb\"ack presets. Conversely, on zero-shot \textbf{KITTI Flow 2015} ($n=25$ aligned pairs), \texttt{hybrid\_pilot\_2048} beats Farneb\"ack by $-6.0664$ to $-7.3566$\,px ($p=5.960\times10^{-8}$) but regresses $+1.4220$\,px relative to \texttt{dis\_medium} ($7.124\to8.546$\,px, $p=1.192\times10^{-7}$), exposing domain shift under large real-world driving ego-motion. Across all 200 KITTI classical pairs, \texttt{dis\_medium} achieves $16.365\pm15.603$\,px vs.\ Farneb\"ack tuned $26.679\pm19.152$\,px ($p=2.156\times10^{-34}$), while \texttt{dis\_ultrafast} achieves 90.45\,E2E FPS on CPU.

\noindent\textbf{Keywords:} Optical Flow, Dense Inverse Search, Farneb\"ack, RAFT, PWC-Net, Hybrid Residual U-Net, Forward-Backward Consistency, Domain Shift, Reproducible Benchmarking.

\clearpage
\tableofcontents
\clearpage
\listoffigures
\clearpage
\listoftables
\clearpage

% ======================================================================
% MAIN MATTER (ARABIC NUMERALS)
% ======================================================================
\pagenumbering{arabic}
\setcounter{page}{1}

% ----------------------------------------------------------------------
\chapter{Introduction}
Optical flow estimates the apparent two-dimensional displacement field $(u(x,y), v(x,y))$ describing how image brightness patterns move between consecutive frames $I_1$ and $I_2$ of a video sequence. Originating from classical brightness-constancy formulations \cite{horn1981determining}, dense optical flow now underpins perception stacks for autonomous driving, robotic manipulation, visual odometry, video compression, medical motion tracking, and slow-motion frame synthesis.

Historically, optical flow algorithms evolved along two distinct tracks. \textbf{Classical methods}---such as Gunnar Farneb\"ack's polynomial expansion \cite{farneback2003two} and Kroeger et al.'s Dense Inverse Search (DIS) \cite{kroeger2016fast}---exploit analytical image structure, coarse-to-fine pyramids, and variational smoothness regularization. They require no training data, execute deterministically on CPUs, and maintain real-time frame rates even at megapixel resolutions, yet degrade near motion discontinuities, heavy motion blur, textureless regions, and large inter-frame displacements. \textbf{Deep learning methods}---pioneered by FlowNet \cite{dosovitskiy2015flownet}, refined by Pyramid-Warping-Cost-Volume networks such as PWC-Net \cite{sun2018pwc}, and elevated by iterative all-pairs correlation models like RAFT \cite{teed2020raft}---learn rich visual priors from large synthetic corpora, achieving substantial accuracy gains at the cost of millions of parameters, heavy memory footprints, and slow CPU execution.

This project investigates a pragmatic middle ground: \textbf{physics-informed residual refinement of a fast classical anchor}. Rather than tasking a deep network with learning dense visual correspondence entirely from scratch, our \texttt{HybridDISRefiner} starts from the classical \texttt{DIS MEDIUM} flow field and learns a gated residual correction guided by explicit warping physics---warped images, photometric residuals, Sobel edges, and forward-backward occlusion consistency. Equally important, the project delivers \texttt{flowbench}, a rigorously engineered benchmarking harness that prevents train/validation leakage, separates CPU from GPU measurements, logs cryptographic SHA-256 provenance, performs non-parametric statistical tests, and refuses to report fabricated or random-weight results.

% ----------------------------------------------------------------------
\chapter{Problem Statement}
Published optical flow papers frequently compare algorithms under inconsistent conditions: differing evaluation splits, unstated pretraining overlap, omitted classical prepass latency, undocumented hardware configurations, or selective reporting of favorable scenes. For practitioners deploying vision pipelines on constrained hardware, three core questions remain insufficiently addressed in ad-hoc benchmarks:
\begin{enumerate}[leftmargin=1.5em]
  \item \textbf{Accuracy vs.\ compute under identical protocols:} How do classical solvers (Farneb\"ack, DIS), a compact physics-informed Hybrid refiner, and modern recurrent deep networks (RAFT-Small, RAFT-Large) compare on the exact same frames, validity masks, and timing boundaries?
  \item \textbf{Effectiveness of residual classical-deep hybridization:} Can a lightweight (~2.25\,M parameter) zero-initialized residual U-Net trained only briefly on synthetic data measurably improve over its classical DIS anchor on \emph{disjoint} in-domain data and under \emph{zero-shot} transfer to naturalistic cinematic and real-world driving scenes?
  \item \textbf{Failure localization and experimental honesty:} Where exactly does a hybrid refiner help or hurt, and how can an automated pipeline enforce strict leakage control, SHA-256 provenance, and transparent disclosure of missing weights or incomplete GPU profiling?
\end{enumerate}

% ----------------------------------------------------------------------
\chapter{Project Objectives}
The specific engineering and research objectives of this project are:
\begin{enumerate}[leftmargin=1.5em]
  \item Implement a unified, modular Python benchmark package (\texttt{flowbench}) supporting at least two classical methods (Farneb\"ack, DIS) and at least two deep/hybrid methods (RAFT, Hybrid DIS+CNN, plus an optional pure-PyTorch PWC-Net wrapper).
  \item Design and implement a physics-informed \textbf{Hybrid DIS + CNN Optical Flow Refiner} featuring zero-initialized residual output, backward warping, photometric residual cues, Sobel edges, Sundaram et al.\ forward-backward consistency cues, a confidence gate, and optional multi-iteration warping and uncertainty heads.
  \item Build dataset adapters and CRC-32 verified preparation pipelines for three public open-source benchmarks: \textbf{FlyingChairs}, \textbf{MPI-Sintel} (Clean and Final), and \textbf{KITTI Flow 2015}.
  \item Enforce strict experimental fairness: disjoint held-out validation splits (\texttt{val512} excluding \texttt{pilot\_2048} selection indices \texttt{0..127}), explicit \texttt{in-domain} vs.\ \texttt{zero-shot} tagging, warm-up exclusion, core vs.\ end-to-end timing (including DIS prepasses), and opt-in weight policies prohibiting random-weight benchmarks.
  \item Compute comprehensive KPIs (AEPE, AAE, Fl-all, Acc$<$1/3/5\,px, regime metrics, warp quality, parameter count, latency/FPS, RSS/VRAM) together with paired 5{,}000-resample bootstrap confidence intervals and two-sided Wilcoxon signed-rank tests.
  \item Generate qualitative visualizations, diverging $\Delta\mathrm{EPE}$ maps, failure-case tables, and complete academic deliverables (LaTeX/Overleaf, DOCX, PDF, and presentation deck) with zero fabricated metrics.
\end{enumerate}

% ----------------------------------------------------------------------
\chapter{Literature Review}
\section{Variational and Search-Based Classical Methods}
Horn and Schunck \cite{horn1981determining} formalized optical flow as an ill-posed inverse problem solved by minimizing a global energy combining brightness constancy and isotropic spatial smoothness. Later real-time formulations replaced expensive iterative PDE solvers with local or patch-based approximations. Farneb\"ack \cite{farneback2003two} approximated local image neighborhoods with quadratic polynomials across a Gaussian pyramid, yielding analytical displacement updates suitable for CPU video pipelines. Kroeger et al.\ \cite{kroeger2016fast} introduced \textbf{Dense Inverse Search (DIS)}, adapting Lucas-Kanade inverse compositional patch matching with fast multi-scale aggregation, spatial propagation, and optional variational refinement. DIS dramatically shifted the CPU accuracy-speed Pareto frontier, establishing itself as the strongest practical classical anchor for hybrid systems.

\section{Evaluation Benchmarks and Datasets}
Baker et al.\ \cite{baker2011database} standardized optical flow evaluation methodology in the Middlebury database, popularizing endpoint error (EPE), angular error (AAE) with a homogeneous temporal coordinate, and colorwheel visualizations. Butler et al.\ \cite{butler2012naturalistic} introduced \textbf{MPI-Sintel}, derived from an open-source animated film with Clean and Final rendering passes, large displacements, occlusion masks, and motion blur. Dosovitskiy et al.\ \cite{dosovitskiy2015flownet} released \textbf{FlyingChairs}, providing 22{,}872 synthetic image pairs with dense ground truth specifically to enable supervised CNN training. Menze and Geiger \cite{menze2015object} released \textbf{KITTI Flow 2015}, capturing real-world autonomous driving scenes with sparse LiDAR/CAD ground truth, foreground dynamic object maps (\texttt{obj\_map}), and the \texttt{Fl-all} outlier KPI.

\section{Deep Learning and Iterative Refinement Paradigms}
FlowNet \cite{dosovitskiy2015flownet} demonstrated end-to-end supervised optical flow prediction via encoder-decoder CNNs and explicit feature correlation. Sun et al.\ \cite{sun2018pwc} introduced \textbf{PWC-Net}, embedding domain-knowledge primitives---learnable feature pyramids, feature warping, and local cost volumes---to achieve strong accuracy with far fewer parameters than earlier FlowNet2 stacks. Teed and Deng \cite{teed2020raft} proposed \textbf{RAFT}, replacing coarse-to-fine pyramids with a high-resolution all-pairs 4D correlation volume queried iteratively by a lightweight ConvGRU operator. Because RAFT maintains a single-resolution hidden state and performs dense global matching, it generalizes remarkably well zero-shot across unseen cinematic and driving domains, making it an ideal deep upper bound for benchmarking.

\section{Forward-Backward Consistency and Hybrid Design Motivation}
Sundaram et al.\ \cite{sundaram2010dense} proposed checking bidirectional agreement between forward ($I_1\to I_2$) and backward ($I_2\to I_1$) flow fields to identify occluded and unreliable correspondences. Incorporating this explicit physical signal alongside photometric warp residuals inside a compact residual U-Net bridges classical optimization reliability with learned boundary refinement.

% ----------------------------------------------------------------------
\chapter{Optical Flow Fundamentals and Mathematical Background}
\section{Brightness Constancy Assumption}
Let $I(x,y,t)$ denote the intensity of pixel $(x,y)$ at time $t$. Assuming that a moving surface point preserves its observed brightness over a small temporal step $\Delta t$:
\begin{equation}
  I(x + u, y + v, t + 1) = I(x, y, t),
\end{equation}
where $\mathbf{f}(x,y) = (u(x,y), v(x,y))^\top$ is the optical flow vector. Taking a first-order Taylor expansion gives the linearized optical flow constraint equation \cite{horn1981determining}:
\begin{equation}
  I_x u + I_y v + I_t = 0,
\end{equation}
where $I_x, I_y, I_t$ are spatial and temporal image derivatives. Because one scalar equation cannot uniquely determine two unknowns $(u, v)$ (the \emph{aperture problem}), practical estimators introduce additional smoothness, patch-coherence, or learned prior constraints.

\section{Coarse-to-Fine Pyramids and Differentiable Backward Warping}
Linearization breaks down for displacements exceeding a few pixels. Classical and deep methods therefore operate over spatial scales or perform iterative warping. Given a source image or feature map $I_2$ and a forward flow field $\mathbf{f}: I_1 \to I_2$, \emph{backward warping} synthesizes $I_1$'s coordinate frame by sampling $I_2$ at displaced source locations:
\begin{equation}
  W(I_2, \mathbf{f})(x, y) = I_2\big(x + u(x,y),\; y + v(x,y)\big),
\end{equation}
implemented in \texttt{flowbench.ops.warping.backward\_warp\_torch} via bilinear \texttt{torch.nn.functional.grid\_sample} with \texttt{align\_corners=True}, \texttt{padding\_mode="border"}, and normalized sampling coordinates:
\begin{equation}
  \hat{x} = \frac{2(x + u)}{W - 1} - 1, \qquad \hat{y} = \frac{2(y + v)}{H - 1} - 1.
\end{equation}
The accompanying boolean validity mask marks pixels whose displaced coordinates lie within $[0, W-1]\times[0, H-1]$.

\section{Forward-Backward Consistency}
If a pixel $(x,y)$ in $I_1$ is visible in $I_2$ without occlusion or estimation error, composing forward flow $\mathbf{f}_{\mathrm{fwd}}$ with backward flow $\mathbf{f}_{\mathrm{bwd}}$ sampled along $\mathbf{f}_{\mathrm{fwd}}$ should cancel to zero. Following Sundaram et al.\ \cite{sundaram2010dense}, \texttt{flowbench.ops.geometry.compute\_fb\_consistency\_torch} computes:
\begin{align}
  \mathbf{r}_{\mathrm{FB}} &= \mathbf{f}_{\mathrm{fwd}} + W(\mathbf{f}_{\mathrm{bwd}}, \mathbf{f}_{\mathrm{fwd}}), \qquad
  e_{\mathrm{FB}} = \sqrt{\|\mathbf{r}_{\mathrm{FB}}\|_2^2 + 10^{-12}}, \\
  m_{\mathrm{FB}} &= m_{\mathrm{in}} \;\land\; \Big(\|\mathbf{r}_{\mathrm{FB}}\|_2^2 \le \alpha_1\big(\|\mathbf{f}_{\mathrm{fwd}}\|_2^2 + \|W(\mathbf{f}_{\mathrm{bwd}}, \mathbf{f}_{\mathrm{fwd}})\|_2^2\big) + \alpha_2\Big),
\end{align}
with default thresholds $\alpha_1 = 0.01$ and $\alpha_2 = 0.5$, where $m_{\mathrm{in}}$ checks image-border visibility.

% ----------------------------------------------------------------------
\chapter{Classical Optical Flow Methods}
\section{Farneb\"ack Polynomial Expansion}
Farneb\"ack \cite{farneback2003two} models each local image neighborhood around pixel $\mathbf{x}$ with a quadratic polynomial basis:
\begin{equation}
  f(\mathbf{x}) \approx \mathbf{x}^\top \mathbf{A}\mathbf{x} + \mathbf{b}^\top \mathbf{x} + c,
\end{equation}
where $\mathbf{A}$ is a symmetric $2\times2$ matrix, $\mathbf{b}$ is a vector, and $c$ is a scalar estimated via weighted least squares. Under pure translation $\mathbf{d}$, comparing polynomial coefficients between frames yields a linear system $\mathbf{A}_m \mathbf{d} = \Delta \mathbf{b}_m$ aggregated over a smoothing window of size \texttt{winsize}. In \texttt{flowbench}, \texttt{FarnebackEstimator} wraps \texttt{cv2.calcOpticalFlowFarneback} (converting RGB inputs to grayscale inside end-to-end timing) using two YAML-defined variants from \texttt{configs/methods/farneback.yaml} (Table~\ref{tab:classical_cfg}).

\section{Dense Inverse Search (DIS)}
DIS \cite{kroeger2016fast} tracks overlapping square patches from coarse to fine pyramid scales using inverse compositional Gauss-Newton updates, followed by weighted patch densification and optional variational refinement. Because gradient evaluations and patch Jacobians are precomputed once per patch, each iteration avoids redundant matrix factorizations, delivering orders-of-magnitude speedups over Farneb\"ack on CPU. \texttt{DISEstimator} wraps \texttt{cv2.DISOpticalFlow} in an OpenCV 4.x/5.x-compatible way using \texttt{ULTRAFAST}, \texttt{FAST}, and \texttt{MEDIUM} presets (with \texttt{use\_mean\_normalization=true} and \texttt{use\_spatial\_propagation=true}, leaving OpenCV's internal preset values for patch size, stride, and refinement iterations untouched when YAML fields are \texttt{null}).

\begin{table}[htbp]
\centering
\small
\begin{tabular}{llp{8.2cm}}
\toprule
Method / Variant & Config File & Exact Parameters in Repository \\
\midrule
\texttt{farneback\_default} & \texttt{farneback.yaml} & \texttt{pyr\_scale=0.5, levels=3, winsize=15, iter=3, poly\_n=5, poly\_sigma=1.2} \\
\texttt{farneback\_tuned} & \texttt{farneback.yaml} & \texttt{pyr\_scale=0.5, levels=5, winsize=21, iter=5, poly\_n=7, poly\_sigma=1.5} \\
\texttt{dis\_ultrafast} & \texttt{dis.yaml} & \texttt{preset=ULTRAFAST, mean\_norm=true, spatial\_prop=true} \\
\texttt{dis\_fast} & \texttt{dis.yaml} & \texttt{preset=FAST, mean\_norm=true, spatial\_prop=true} \\
\texttt{dis\_medium} & \texttt{dis.yaml} & \texttt{preset=MEDIUM, mean\_norm=true, spatial\_prop=true} \\
\bottomrule
\end{tabular}
\caption{Classical optical flow configurations implemented in \texttt{flowbench}.}
\label{tab:classical_cfg}
\end{table}

% ----------------------------------------------------------------------
\chapter{Deep Learning Optical Flow Methods}
\section{RAFT (Recurrent All-Pairs Field Transforms)}
RAFT \cite{teed2020raft} extracts dense feature maps at $1/8$ spatial resolution from both frames and constructs a 4-level \textbf{all-pairs correlation pyramid} encoding similarity between \emph{every} pixel in $I_1$ and \emph{every} pixel in $I_2$. Starting from zero flow, a lightweight GRU-based update operator repeatedly looks up local correlation windows around the current estimate and outputs a residual update $\Delta \mathbf{f}$.

In \texttt{flowbench.methods.deep.raft.RAFTEstimator}, we wrap Torchvision's official \texttt{raft\_large} (5{,}257{,}536 parameters, \texttt{num\_flow\_updates=20}) and \texttt{raft\_small} (990{,}162 parameters, \texttt{num\_flow\_updates=12}). Inputs are preprocessed via the official weights' transforms, right/bottom replicate-padded to multiples of 8, and further padded to a minimum spatial size of $128\times128$ (required by Torchvision's 4-level correlation pyramid). Importantly, \texttt{C\_T\_V2} weights (trained on FlyingChairs + FlyingThings3D) are strictly tagged \textbf{in-domain} on FlyingChairs and \textbf{zero-shot} on MPI-Sintel and KITTI Flow 2015. \texttt{DEFAULT} (in-domain Sintel/KITTI) weights are supported in \texttt{configs/methods/raft.yaml} but remain unexecuted (\texttt{PENDING}) in the current benchmark suite.

\section{PWC-Net (Optional Pure-PyTorch Implementation)}
PWC-Net \cite{sun2018pwc} builds a 6-level learnable feature pyramid, warps level-$l$ features of $I_2$ with the upsampled level-$(l+1)$ flow estimate, computes a local correlation cost volume (\texttt{max\_displacement=4}), and predicts residual flow through a DenseNet-style decoder with a dilated context network. In \texttt{flowbench}, \texttt{PWCNetEstimator} provides a pure-PyTorch implementation (\texttt{pwc\_net\_arch.py}, compatible with \texttt{sniklaus/pytorch-pwc} checkpoints without CuPy dependencies), expecting BGR inputs scaled to $[0,1]$, padded to multiples of 64, with \texttt{output\_flow\_scale=20.0}. Because external \texttt{network-default.pytorch} weights are not bundled and redistribution licensing must be verified externally, \texttt{configs/methods/pwc\_net.yaml} enforces \texttt{allow\_download: false} and \texttt{allow\_random\_init: false}. Consequently, PWC-Net is transparently recorded as \texttt{NOT EXECUTED} across all benchmark runs rather than evaluated with meaningless random weights.

% ----------------------------------------------------------------------
\chapter{Proposed Hybrid DIS + CNN Architecture}
\label{ch:hybrid}
The primary original contribution of this project is \texttt{HybridDISRefiner} (\texttt{src/flowbench/methods/hybrid/refiner\_arch.py}), paired with its unified inference wrapper \texttt{HybridDISCNNEstimator} (\texttt{estimator.py}) and composite loss \texttt{HybridFlowLoss} (\texttt{losses.py}).

\begin{figure}[H]
  \centering
  \includegraphics[width=\linewidth]{figures/hybrid_architecture_diagram.png}
  \caption{Exact \texttt{HybridDISRefiner} architecture showing the 14-channel physics-informed input stack, 4-scale GroupNorm+SiLU Residual U-Net, zero-initialized residual head, active confidence gate $\alpha$, and optional dashed uncertainty/cascade extensions.}
  \label{fig:hybrid_arch}
\end{figure}

\section{Step-by-Step Data Flow}
Given RGB frames $I_1, I_2 \in [0, 1]^{B\times3\times H\times W}$:
\begin{enumerate}[leftmargin=1.5em]
  \item \textbf{DIS Optical Flow Initialization (CPU):} \texttt{HybridDISCNNEstimator} invokes \texttt{DISEstimator} (\texttt{preset=MEDIUM} in \texttt{pilot\_2048}) to compute forward flow $\mathbf{f}_0: I_1 \to I_2$. When \texttt{use\_fb\_consistency=True}, a reverse pass computes $\mathbf{f}_0^{\mathrm{bwd}}: I_2 \to I_1$. Both prepasses are included inside end-to-end timing (and inside \texttt{core\_total\_ms} in \texttt{estimator.py}).
  \item \textbf{Replicate Padding:} Inputs are right/bottom replicate-padded to $\max(\texttt{padding\_multiple},\; 2^{\texttt{depth}-1}) = 16$ via \texttt{pad\_to\_multiple}, yielding spatial size $(H_p, W_p)$.
  \item \textbf{Physics-Informed Feature Stack (14 Channels):} In \texttt{\_build\_features()}, the network concatenates:
    \begin{itemize}
      \item Frame $I_1$: 3 channels (appearance \& texture anchor).
      \item Normalized initial flow $\mathbf{f}_0 / s$ with $s = \texttt{flow\_norm\_scale} = 20.0$: 2 channels.
      \item Backward-warped frame $W(I_2, \mathbf{f}_0)$: 3 channels.
      \item Photometric warp residual $I_1 - W(I_2, \mathbf{f}_0)$: 3 channels (highlights misalignment \& occlusion).
      \item Sobel edge magnitude $\|\nabla I_1\|_2$: 1 channel (computed from luminance $0.299R+0.587G+0.114B$ with normalized $3\times3$ Sobel kernels divided by 4.0).
      \item Sundaram forward-backward cues: 2 channels---normalized error $\mathrm{clip}(e_{\mathrm{FB}}/5.0,\; 0,\; 5)$ and binary consistency mask $m_{\mathrm{FB}} \in \{0, 1\}$.
    \end{itemize}
    Total channels: $3+2+3+3+1+2 = 14$. (If \texttt{dis\_flow\_bwd} is omitted during a diagnostic call, zeros are supplied.)
  \item \textbf{Residual U-Net Backbone (\texttt{base\_channels=32, depth=4}):} Every block (\texttt{\_ResBlock}) applies two $3\times3$ convolutions (\texttt{bias=False}), \texttt{GroupNorm} (\texttt{\_pick\_groups(C, 8)} for batch-size invariance across small T4 batches), \texttt{SiLU} activations, and an identity or $1\times1$ projection skip connection.
    \begin{itemize}
      \item \emph{Encoder:} Stem ($14\to32$ at $1/1$), followed by 3 stages of stride-2 $3\times3$ conv downsampling + \texttt{\_ResBlock}: $32\to64$ ($1/2$), $64\to128$ ($1/4$), and bottleneck $128\to256$ ($1/8$, channel cap 256).
      \item \emph{Decoder:} 3 symmetric stages performing bilinear interpolation (\texttt{align\_corners=False}, avoiding transposed-conv checkerboard artifacts), skip concatenation, and \texttt{\_ResBlock}: $256+128\to128$, $128+64\to64$, and $64+32\to32$.
    \end{itemize}
  \item \textbf{Zero-Initialized Residual Head \& Confidence Gate:} A $3\times3$ conv (\texttt{delta\_head}, $32\to2$) initialized strictly to zeros predicts normalized correction multiplied by $s=20.0$. A parallel $3\times3$ conv (\texttt{gate\_head}, $32\to1$, also zero-initialized so $\sigma(0)=0.5$) produces spatial confidence gate $\alpha = \sigma(g) \in (0,1)$:
    \begin{equation}
      \hat{\mathbf{f}} = \mathbf{f}_0 + \alpha \odot (s \cdot \Delta \mathbf{f}_{\mathrm{norm}}).
    \end{equation}
    At initialization step 0, $\hat{\mathbf{f}} \equiv \mathbf{f}_0$ identically (verified to $10^{-6}$ tolerance in unit tests), guaranteeing training starts monotonically from the DIS baseline.
  \item \textbf{Unpadding:} Final flow, optional confidence gate, and optional uncertainty maps are cropped back to $(H, W)$.
\end{enumerate}

\section{Implemented Extensions Disabled in \texttt{pilot\_2048}}
To preserve strict truthfulness between \emph{implemented code} and \emph{trained pilot checkpoint}:
\begin{itemize}[leftmargin=1.5em]
  \item \textbf{Heteroscedastic Uncertainty Head (\texttt{use\_uncertainty\_head}):} Implemented in \texttt{refiner\_arch.py} ($32\to1$ zero-init conv clamped to $\log\sigma^2 \in [-6, 6]$) and optimized via Laplace-like NLL loss $\tfrac{1}{2}e^{-\log\sigma^2}\mathrm{EPE} + \tfrac{1}{2}\log\sigma^2$ weighted by $\lambda_u = 0.05$. In \texttt{pilot\_2048}, this head was \textbf{OFF} (confirmed by \texttt{train\_loss\_uncertainty = 0.0} in \texttt{training\_log.csv}); it is reserved for pending ablation \texttt{v6}.
  \item \textbf{Cascaded Multi-Iteration Warping (\texttt{num\_iterations}):} Implemented as a shared-weight refinement loop updating \texttt{curr\_flow} and re-warping $I_2$ each pass, with progressive auxiliary weights $0.6^{n-1-i}$. In \texttt{pilot\_2048}, \texttt{num\_iterations = 1}; $K=2$ is reserved for pending ablation \texttt{v5}.
\end{itemize}

\section{Training Objective (\texttt{HybridFlowLoss})}
Over valid pixels $M$, \texttt{src/flowbench/methods/hybrid/losses.py} optimizes:
\begin{equation}
  \mathcal{L} = \mathcal{L}_{\mathrm{flow}} + \lambda_s \mathcal{L}_{\mathrm{smooth}} + \lambda_u \mathcal{L}_{\mathrm{unc}},
\end{equation}
with $\lambda_s = 0.02$ and $\lambda_u = 0.05$ (active only when \texttt{log\_var} is present). The flow term applies a motion-boundary weighted generalized Charbonnier penalty ($\varepsilon = 0.01$, $q = 0.4$):
\begin{equation}
  \mathcal{L}_{\mathrm{flow}} = \frac{\sum_{p} w_b(p)\, M(p)\, \big(\|\hat{\mathbf{f}}_p - \mathbf{g}_p\|_2^2 + \varepsilon^2\big)^q}{\max\!\left(\sum_p w_b(p)\, M(p),\; 1\right)},
\end{equation}
where $w_b(p) = 1 + 2.0 \cdot \mathbb{I}[\|\nabla \mathbf{g}_p\|_2 > 1.5 \;\land\; M_{\mathrm{eroded}}(p)]$ boosts discontinuities away from eroded invalid edges (preventing sparse-GT border artifacts). Edge-aware first-order smoothness weights flow gradients inversely with image edges ($\beta = 10.0$):
\begin{equation}
  \mathcal{L}_{\mathrm{smooth}} = \mathrm{mean}\!\left(\|\nabla \hat{\mathbf{f}}\|_2 \cdot \exp(-\beta \|\nabla I_1\|_2)\right).
\end{equation}

% ----------------------------------------------------------------------
\chapter{System Architecture and Design}
The \texttt{flowbench} repository (\texttt{8,996} lines under \texttt{src/}, \texttt{2,270} lines under \texttt{tests/}, \texttt{1,349} lines under \texttt{scripts/}) separates orchestration, configuration, data preparation, models, evaluation, statistics, and visualization into cohesive modules (Figure~\ref{fig:system_arch}).

\begin{figure}[H]
  \centering
  \includegraphics[width=\linewidth]{figures/system_pipeline_diagram.png}
  \caption{End-to-end modular \texttt{flowbench} architecture connecting YAML configurations, CRC-verified dataset loaders, classical/hybrid/deep estimators, statistical evaluation, and reproducible submission exporters.}
  \label{fig:system_arch}
\end{figure}

Key architectural safeguards include:
\begin{itemize}[leftmargin=1.5em]
  \item \textbf{YAML-Driven Declarative Configs:} All paths, hyperparameters, method opt-outs, and dataset slices live under \texttt{configs/} (\texttt{base.yaml}, \texttt{datasets.yaml}, \texttt{train\_hybrid.yaml}, \texttt{ablations\_hybrid.yaml}, \texttt{benchmark\_*.yaml}). Explicit per-method \texttt{allow\_download: false} overrides global CLI download flags.
  \item \textbf{Resumable Hardened Downloader:} \texttt{src/flowbench/io/download.py} supports HTTP 206 Range resuming, 30 retries with capped exponential backoff, partial-file preservation, and ZIP CRC-32 verification (\texttt{testzip()}) prior to extraction.
  \item \textbf{Read-Only Checkpoint Auditing:} \texttt{audit\_hybrid\_checkpoint()} inspects checkpoint integrity, SHA-256 checksum, embedded model config, parameter count, and strict \texttt{state\_dict} loadability without overwriting weights. At runtime, \texttt{HybridDISCNNEstimator} auto-syncs architecture fields directly from the checkpoint's embedded config.
  \item \textbf{Upfront Run Manifests:} Every benchmark writes \texttt{run\_manifest.json} before iterating pairs, capturing Git hash, seed, hardware fingerprint, library versions, split summaries, and SHA-256 weight digests.
  \item \textbf{Single-Cell Colab Pipeline:} \texttt{notebooks/02\_colab\_benchmark\_suite.ipynb} integrates pre-install CUDA root-cause diagnostics (\texttt{diagnose\_cuda\_environment()}), torch-preservation guards, Drive mount recovery, and zip-bundle exporting.
\end{itemize}

% ----------------------------------------------------------------------
\chapter{Dataset Description and Preparation}
Three established open-source benchmarks covering synthetic objects, naturalistic animated cinema, and real-world autonomous driving are evaluated (Table~\ref{tab:datasets}). All raw archives and extracted datasets reside outside OneDrive and outside Git (\texttt{C:\textbackslash ml\_data\textbackslash optical\_flow\textbackslash}).

\begin{table}[htbp]
\centering
\small
\begin{tabular}{lccccp{4.3cm}}
\toprule
Dataset & Native Res. & Total Pairs & Evaluated & Domain (Hybrid / RAFT) & GT Format \& Masks \\
\midrule
FlyingChairs \cite{dosovitskiy2015flownet} & $384\times512$ & 22{,}232 / 640 & \textbf{512} (\texttt{128..639}) & in-domain* & Dense \texttt{.flo}, ZIP64 CRC-32 verified \\
MPI-Sintel Clean \cite{butler2012naturalistic} & $436\times1024$ & 1{,}041 (23 seq) & \textbf{23} (1 mid/seq) & zero-shot & Dense \texttt{.flo}, \texttt{occ}/\texttt{invalid} PNG \\
MPI-Sintel Final \cite{butler2012naturalistic} & $436\times1024$ & 1{,}041 (23 seq) & \textbf{23} (1 mid/seq) & zero-shot & Dense \texttt{.flo}, blur/defocus/fog \\
KITTI Flow 2015 \cite{menze2015object} & $375\times1242$ & 200 & \textbf{25} (+ \textbf{200} cl.) & zero-shot & Sparse 16-bit PNG, \texttt{occ}/\texttt{noc}/\texttt{obj\_map} \\
\bottomrule
\end{tabular}
\caption{Datasets, native evaluation resolutions, evaluated subsets, and ground-truth conventions. *Hybrid \texttt{pilot\_2048} never saw validation indices \texttt{128..639}; RAFT \texttt{C\_T\_V2} pretraining used FlyingChairs.}
\label{tab:datasets}
\end{table}

\section{FlyingChairs (\texttt{val512} Official Held-Out Subset)}
The official \texttt{FlyingChairs\_train\_val.txt} split partitions 22{,}872 pairs into 22{,}232 train (\texttt{label=1}) and 640 validation (\texttt{label=2}) pairs. Because the preliminary \texttt{pilot\_2048} run used the first 128 sorted validation pairs (\texttt{indices 0..127}) for model selection, \texttt{configs/benchmark\_flying\_chairs\_val512\_heldout.yaml} strictly evaluates \texttt{start\_index=128, max\_samples=512} (IDs \texttt{02591..22867}, SHA-256 \texttt{37b9f01b...fcafd}). Rather than downloading the full 32.89\,GB archive over a constrained link, the 8.26\,MB ZIP64 Central Directory was queried via HTTP 206 Range requests to retrieve strictly the 1{,}536 files (737.6\,MB compressed / 1{,}409.3\,MB uncompressed, 44.6$\times$ smaller), verifying every single file's CRC-32 checksum.

\section{MPI-Sintel Clean and Final (Partial Evaluation: 23 / 1,041 Pairs)}
Full \texttt{MPI-Sintel-complete.zip} (5{,}627{,}783{,}629\,B) was downloaded from the official Tuebingen mirror (\texttt{files.is.tue.mpg.de}), CRC-verified, and extracted (1{,}041 flow pairs across 23 sequences with \texttt{occlusions/} and \texttt{invalid/} masks). \textbf{Scope disclosure:} Due to CPU runtime constraints for deep networks (RAFT-Large takes $\sim$19.2\,s/frame on CPU), this report evaluates \textbf{23 deterministic pairs out of 1{,}041}---specifically one mid-sequence frame from \emph{every} official sequence---eliminating single-sequence prefix bias while explicitly remaining a partial subset rather than the full 1{,}041-pair dataset.

\section{KITTI Flow 2015}
Full \texttt{data\_scene\_flow.zip} (1{,}681{,}488{,}619\,B) was CRC-verified and extracted (200 official training pairs at native $375\times1242$ resolution). Optical flow is stored in 16-bit BGR PNG format decoded by \texttt{read\_kitti\_flow\_png()} as:
\begin{equation}
  u = \frac{\mathrm{R} - 32768}{64}, \qquad v = \frac{\mathrm{G} - 32768}{64}, \qquad \mathrm{valid} = (\mathrm{B} > 0).
\end{equation}
We evaluate both the full \textbf{200-pair classical suite} and an \textbf{aligned 25-pair multi-family subset} (\texttt{000000..000024}, SHA-256 \texttt{016ce789...bf449}) spanning all 8 method variants.

% ----------------------------------------------------------------------
\chapter{Experimental Setup and Methodology}
\section{Hardware and Software Environments (Strictly Separated)}
To prevent any confusion between CPU and GPU execution, Table~\ref{tab:env} separates the two environments actually used in this project.

\begin{table}[htbp]
\centering
\small
\begin{tabular}{lp{5.5cm}p{5.5cm}}
\toprule
Attribute & Benchmark Evaluation Environment & Pilot Training Environment (\texttt{pilot\_2048}) \\
\midrule
Device & Windows 11 AMD64, \textbf{8 logical CPU cores} & \textbf{Google Colab NVIDIA T4 GPU} \\
Memory & 7.82\,GB System RAM (CPU RSS logged) & 16\,GB VRAM (5{,}864.2\,MiB peak training) \\
Stack & Python 3.14.2, \texttt{torch 2.13.0+cpu}, \texttt{torchvision 0.28.0+cpu}, \texttt{cv2 5.0.0} & Colab CUDA PyTorch (FP16 AMP training) \\
Runs Executed & FlyingChairs \texttt{val512}, Sintel Clean/Final (23 seq), KITTI ($n=25$, $n=200$) & 3 epochs, 2{,}048 train / 128 val (\texttt{0..127}) \\
CUDA Inference FPS? & \textbf{None (CPU only --- NOT GPU)} & \textbf{Not profiled (training only)} \\
\bottomrule
\end{tabular}
\caption{Strict separation of benchmark evaluation hardware (CPU) and pilot training hardware (Colab T4 GPU).}
\label{tab:env}
\end{table}

\section{Fairness, Warm-up, Timing, and Seed Protocols}
Every run uses \texttt{seed=42} with deterministic flags enabled. Prior to timing, \texttt{evaluation/runner.py} executes warm-up passes (\texttt{n\_warmup=5} on FlyingChairs and KITTI; \texttt{n\_warmup=3} on Sintel) on the first image's native dimensions and excludes warm-up from statistics. For each frame pair, both \texttt{core\_time\_ms} and \texttt{end\_to\_end\_ms} are recorded via \texttt{time.perf\_counter()} (CUDA Events are wired for GPU runs). For Hybrid DIS+CNN, \texttt{end\_to\_end\_ms} captures RGB-to-tensor preprocessing, CPU DIS forward pass, CPU DIS backward pass (when \texttt{use\_fb\_consistency=True}), CNN forward pass, and tensor-to-NumPy export; \texttt{core\_total\_ms} sums DIS forward, DIS backward, and CNN forward times.

% ----------------------------------------------------------------------
\chapter{Evaluation Metrics}
For predicted flow $\mathbf{f}_p=(u_p,v_p)$, ground truth $\mathbf{g}_p=(u_{g,p},v_{g,p})$, and valid finite mask $M$ (excluding \texttt{NaN}, \texttt{Inf}, and \texttt{.flo} sentinels $>10^9$), \texttt{src/flowbench/evaluation/metrics.py} computes:
\begin{align}
  \mathrm{EPE}_p &= \sqrt{(u_p - u_{g,p})^2 + (v_p - v_{g,p})^2}, \qquad
  \mathrm{AEPE} = \frac{1}{|M|}\sum_{p\in M} \mathrm{EPE}_p \quad \text{(px)}, \\
  \mathrm{AAE} &= \frac{1}{|M|}\sum_{p\in M} \arccos\!\left(\mathrm{clip}\!\left(\frac{u_p u_{g,p} + v_p v_{g,p} + 1}{\sqrt{(u_p^2+v_p^2+1)(u_{g,p}^2+v_{g,p}^2+1)}}, -1, 1\right)\right) \quad \text{(deg)} \;\text{\cite{baker2011database}}, \\
  \mathrm{Fl\text{-}all} &= \frac{100}{|M|}\sum_{p\in M} \mathbb{I}\!\left[\mathrm{EPE}_p > 3.0 \;\land\; \frac{\mathrm{EPE}_p}{\|\mathbf{g}_p\|_2} > 0.05\right] \quad (\%), \\
  \mathrm{Acc}{<}\tau &= \frac{100}{|M|}\sum_{p\in M} \mathbb{I}\!\left[\mathrm{EPE}_p < \tau\right] \quad (\%), \qquad \tau \in \{1, 3, 5\}\,\text{px}.
\end{align}
Zero-magnitude ground-truth pixels are handled safely: if $\mathrm{EPE}_p = 0$, relative error is $0$; otherwise it is $+\infty$. In addition, \texttt{metrics.py} implements Sintel speed buckets (\texttt{s0--10}, \texttt{s10--40}, \texttt{s40+}), occlusion splits (\texttt{noc}/\texttt{occ}), boundary proximity (\texttt{d0--10}), and KITTI \texttt{bg}/\texttt{fg} masks. \texttt{photometric.py} logs self-supervised backward-warp fidelity (RMSE, PSNR, and Gaussian SSIM with $\sigma=1.5$, $c_1=0.01^2$, $c_2=0.03^2$). Efficiency metrics report median core/E2E latency (ms) and throughput (FPS), CPU process RSS delta (MiB), CUDA peak VRAM (MiB, GPU only), and total/trainable parameter counts.

% ----------------------------------------------------------------------
\chapter{Implementation Details}
\section{Canonical Tensor and Flow I/O Contracts}
All NumPy flows conform to \texttt{(H, W, 2)} \texttt{float32} arrays representing $(u, v)$ in pixel displacements; PyTorch tensors use \texttt{(B, 2, H, W)}. Images are validated as RGB \texttt{uint8} \texttt{(H, W, 3)} arrays prior to estimator entry. Middlebury \texttt{.flo} files validate the 4-byte magic float \texttt{202021.25}, dimensions, payload count, and sentinel threshold $10^9$. KITTI 16-bit PNGs validate shape \texttt{(H, W, 3)} and dtype \texttt{uint16}.

\section{Reproducible Training Loop and Resume Safety}
\texttt{src/flowbench/training/trainer.py} trains \texttt{HybridDISRefiner} with \texttt{AdamW} (\texttt{lr=3e-4}, \texttt{weight\_decay=1e-4}), \texttt{OneCycleLR} (\texttt{warmup\_pct=0.08}), gradient clipping (\texttt{1.0}), FP16 AMP via \texttt{GradScaler} (advancing the scheduler strictly after real non-overflow optimizer steps), and paired geometric/photometric augmentations (\texttt{crop\_size=[368,496]}, horizontal flip 0.5, vertical flip 0.1, scale $[0.85,1.15]$, color jitter). Checkpoints persist model, optimizer, scheduler, scaler, early-stopping counters, and Python/NumPy/PyTorch/CUDA RNG states for lossless disconnect recovery.

\section{Automated Unit Test Suite}
Eleven test modules under \texttt{tests/} (\texttt{2,270} LOC) validate I/O round-trips, dataset split/ZIP64 prep, warping geometry, pure-PyTorch PWC correlation, Hybrid zero-init identity, checkpoint audit/auto-sync, resume/early-stopping, metrics/thresholds, HTTP Range retry downloader, notebook AST syntax, and headless visualization. At commit \texttt{0bc1bf7}, \textbf{58/58 unit tests passed} (47 non-loopback + 11 download/reporting tests).

% ----------------------------------------------------------------------
\chapter{Experimental Results}
\noindent\textbf{Important Disclosure:} All benchmark tables in Sections~\ref{sec:res_fc}--\ref{sec:res_kitti} report verified \textbf{CPU} execution results. Only Section~\ref{sec:res_pilot} reflects Colab T4 GPU \emph{training}. No numbers have been fabricated or rounded inconsistently relative to \texttt{results/tables/*.csv}.

\section{Hybrid Pilot Training (\texttt{pilot\_2048}, Colab T4 GPU --- Not Held-Out)}
\label{sec:res_pilot}
The existing \texttt{pilot\_2048/best.pt} checkpoint (\texttt{27,118,723}\,B, SHA-256 \texttt{70f40302...e87577}) was audited read-only via \texttt{audit\_hybrid\_checkpoint()} and reused verbatim without retraining. It trained for 3 epochs on 2{,}048 FlyingChairs train pairs (with 128 validation pairs, indices \texttt{0..127}) on a Colab T4 GPU (Table~\ref{tab:pilot_log}, Figure~\ref{fig:pilot_curves}). Training time averaged $\sim$361\,s/epoch with peak training VRAM of 5{,}864.2\,MiB.

\input{tables/pilot_training_log.tex}

\begin{figure}[H]
  \centering
  \includegraphics[width=0.90\linewidth]{figures/hybrid_training_curves.png}
  \caption{Verified \texttt{pilot\_2048} training loss and validation AEPE vs.\ \texttt{DIS MEDIUM} baseline on FlyingChairs validation indices \texttt{0..127} (Colab T4 training log; \emph{not} an independent held-out benchmark).}
  \label{fig:pilot_curves}
\end{figure}

Validation AEPE improved monotonically every epoch ($3.7037\to3.6019\to3.5487$\,px vs.\ DIS baseline 4.1512\,px, $\Delta=-0.6025$\,px), Fl-all fell from 17.31\% to 15.04\%, and Acc$<$1/3/5\,px reached 73.85\%/84.95\%/88.62\%. Because indices \texttt{0..127} governed checkpoint selection, this pilot result is strictly separated from the held-out \texttt{val512} evaluation below.

\section{FlyingChairs Held-Out Validation (\texttt{val512}, $n=512$, CPU)}
\label{sec:res_fc}
Table~\ref{tab:fc_full} reports all six completed methods on official validation indices \texttt{128..639} (strictly disjoint from \texttt{pilot\_2048}). \texttt{hybrid\_pilot\_2048} achieves $3.998\pm4.034$\,px AEPE, improving $-0.6928$\,px over \texttt{dis\_medium} ($4.691\pm4.475$\,px), reducing Fl-all by 2.18 percentage points ($19.54\%\to17.36\%$), and reducing AAE by $1.58^\circ$ ($14.81^\circ\to13.23^\circ$). \texttt{raft\_small\_ct} (0.99\,M params, in-domain) reaches $2.125\pm1.837$\,px (Fl-all 9.50\%, Acc$<$3\,px 90.4\%). \texttt{raft\_large\_ct} and \texttt{pwc\_net} remain \texttt{PENDING}. Note: \texttt{raft\_small\_ct} encountered two laptop sleep interruptions (pairs 28--29); median FPS (0.58) is unaffected.

\input{tables/flying_chairs_full.tex}

\begin{figure}[H]
  \centering
  \begin{subfigure}[b]{0.49\linewidth}
    \includegraphics[width=\linewidth]{figures/flying_chairs_pareto.png}
    \caption{Accuracy vs.\ E2E FPS (CPU)}
  \end{subfigure}
  \hfill
  \begin{subfigure}[b]{0.49\linewidth}
    \includegraphics[width=\linewidth]{figures/flying_chairs_breakdown.png}
    \caption{Error and accuracy breakdown}
  \end{subfigure}
  \caption{FlyingChairs held-out \texttt{val512} ($n=512$, CPU only) Pareto curve and metric breakdown.}
  \label{fig:fc_plots}
\end{figure}

\section{MPI-Sintel Clean Pass ($23/1{,}041$ Pairs, Zero-Shot, CPU)}
\label{sec:res_sc}
Table~\ref{tab:sc_full} evaluates all 8 variants across 1 deterministic mid-sequence frame from every official Sintel sequence (native $436\times1024$). Both \texttt{hybrid\_pilot\_2048} and \texttt{RAFT C\_T\_V2} are strictly zero-shot. \texttt{hybrid\_pilot\_2048} ($5.972\pm12.712$\,px, Fl-all 14.84\%) outperforms \texttt{dis\_medium} ($6.226$\,px, $-0.2533$\,px), \texttt{dis\_fast} ($6.848$\,px, $-0.8759$\,px), and both Farneb\"ack presets ($-7.06$ to $-7.12$\,px), while \texttt{raft\_large\_zs} reaches $2.595\pm7.184$\,px (Fl-all 5.17\%, Acc$<$5\,px 96.3\%) at 0.05 CPU FPS.

\input{tables/sintel_clean_full.tex}

\begin{figure}[H]
  \centering
  \begin{subfigure}[b]{0.49\linewidth}
    \includegraphics[width=\linewidth]{figures/sintel_clean_pareto.png}
    \caption{Accuracy vs.\ E2E FPS (CPU)}
  \end{subfigure}
  \hfill
  \begin{subfigure}[b]{0.49\linewidth}
    \includegraphics[width=\linewidth]{figures/sintel_clean_breakdown.png}
    \caption{Error and accuracy breakdown}
  \end{subfigure}
  \caption{MPI-Sintel Clean ($23/1{,}041$ pairs, zero-shot, CPU only) Pareto curve and metric breakdown.}
  \label{fig:sc_plots}
\end{figure}

\section{MPI-Sintel Final Pass ($23/1{,}041$ Pairs, Zero-Shot, CPU)}
\label{sec:res_sf}
The Final pass introduces severe motion blur, defocus, and atmospheric haze, increasing error across every family (Table~\ref{tab:sf_full}). Notably, \texttt{hybrid\_pilot\_2048} delivers a \emph{larger} absolute improvement over \texttt{dis\_medium} than on Clean ($8.157\to7.679$\,px, $\Delta=-0.4780$\,px, AAE $13.60^\circ\to13.00^\circ$, Fl-all $21.54\%\to21.07\%$), suggesting that learned appearance/edge priors help stabilize DIS matching under photometric degradation. \texttt{raft\_large\_zs} leads at $5.368\pm10.396$\,px (Fl-all 11.49\%).

\input{tables/sintel_final_full.tex}

\begin{figure}[H]
  \centering
  \begin{subfigure}[b]{0.49\linewidth}
    \includegraphics[width=\linewidth]{figures/sintel_final_pareto.png}
    \caption{Accuracy vs.\ E2E FPS (CPU)}
  \end{subfigure}
  \hfill
  \begin{subfigure}[b]{0.49\linewidth}
    \includegraphics[width=\linewidth]{figures/sintel_final_breakdown.png}
    \caption{Error and accuracy breakdown}
  \end{subfigure}
  \caption{MPI-Sintel Final ($23/1{,}041$ pairs, zero-shot, CPU only) Pareto curve and metric breakdown.}
  \label{fig:sf_plots}
\end{figure}

\section{KITTI Flow 2015 ($n=25$ Aligned \& $n=200$ Classical, CPU)}
\label{sec:res_kitti}
Table~\ref{tab:kitti25_full} merges identical-ID runs across all 8 variants on official driving scenes \texttt{000000..000024} (SHA-256 aligned). Here, zero-shot \texttt{hybrid\_pilot\_2048} ($8.546\pm11.240$\,px) substantially beats \texttt{farneback\_default} ($15.903$\,px) and \texttt{farneback\_tuned} ($14.613$\,px), ties \texttt{dis\_fast} ($8.277$\,px), yet regresses $+1.4220$\,px relative to \texttt{dis\_medium} ($7.124\pm10.111$\,px). \texttt{raft\_large\_zs} ($2.421\pm2.352$\,px, Fl-all 8.98\%) and \texttt{raft\_small\_zs} ($3.265\pm3.687$\,px) generalize cleanly to driving ego-motion.

\input{tables/kitti_2015_full.tex}

Table~\ref{tab:kitti200_full} extends classical evaluation across all 200 official KITTI pairs. Errors roughly double compared to \texttt{000000..000024} because the full dataset includes more extreme highway/intersection scenes; \texttt{dis\_medium} ($16.365\pm15.603$\,px) outperforms \texttt{farneback\_tuned} ($26.679\pm19.152$\,px) by $-10.3142$\,px ($p=2.156\times10^{-34}$), while \texttt{dis\_ultrafast} achieves 90.45\,E2E FPS on CPU.

\input{tables/kitti_2015_n200_full.tex}

\begin{figure}[H]
  \centering
  \begin{subfigure}[b]{0.49\linewidth}
    \includegraphics[width=\linewidth]{figures/kitti_2015_pareto.png}
    \caption{Aligned $n=25$ (8 variants, CPU)}
  \end{subfigure}
  \hfill
  \begin{subfigure}[b]{0.49\linewidth}
    \includegraphics[width=\linewidth]{figures/kitti_2015_classical_n200_pareto.png}
    \caption{Full classical $n=200$ (CPU)}
  \end{subfigure}
  \caption{KITTI Flow 2015 Pareto curves (CPU only) illustrating both aligned multi-family accuracy and full-dataset classical scaling.}
  \label{fig:kitti_plots}
\end{figure}

% ----------------------------------------------------------------------
\chapter{Cross-Dataset Comparative Analysis}
Table~\ref{tab:cross_dataset_summary} and Figures~\ref{fig:cd_aepe}--\ref{fig:acc_thresh} synthesize accuracy, threshold recall, and CPU throughput across all four benchmarks.

\input{tables/cross_dataset_summary.tex}

\begin{figure}[H]
  \centering
  \includegraphics[width=0.96\linewidth]{figures/cross_dataset_aepe_chart.png}
  \caption{Cross-dataset mean AEPE comparison derived directly from \texttt{results/tables/*\_summary.csv} (CPU benchmarks only; \texttt{PND} denotes \texttt{PENDING}).}
  \label{fig:cd_aepe}
\end{figure}

\begin{figure}[H]
  \centering
  \includegraphics[width=0.96\linewidth]{figures/accuracy_thresholds_chart.png}
  \caption{Percentage of valid pixels meeting sub-1\,px, sub-3\,px, and sub-5\,px accuracy thresholds across all four datasets (CPU benchmarks).}
  \label{fig:acc_thresh}
\end{figure}

\begin{figure}[H]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/cross_dataset_cpu_fps_chart.png}
  \caption{Median end-to-end throughput on Windows 11 8-core CPU (log scale). Explicitly \textbf{not} GPU throughput; Hybrid latency includes CPU DIS forward/backward prepass.}
  \label{fig:cd_fps}
\end{figure}

Three clear cross-dataset patterns emerge:
\begin{enumerate}[leftmargin=1.5em]
  \item \textbf{Classical dominance on CPU real-time budgets:} \texttt{DIS} consistently dominates \texttt{Farneb\"ack} in \emph{both} accuracy and speed---e.g., on FlyingChairs \texttt{val512}, \texttt{dis\_fast} cuts AEPE from 8.247 to 5.186\,px while running $15.5\times$ faster (116.07 vs.\ 7.47 CPU FPS).
  \item \textbf{Sub-pixel vs.\ outlier accuracy:} On FlyingChairs \texttt{val512}, \texttt{hybrid\_pilot\_2048} improves \texttt{Acc$<$1px} slightly ($70.1\%\to70.7\%$) while lifting \texttt{Acc$<$3px} ($80.4\%\to82.6\%$) and \texttt{Acc$<$5px} ($83.9\%\to86.8\%$), indicating its residual corrections primarily repair medium-to-large boundary halos rather than already-sharp sub-pixel interiors.
  \item \textbf{Compute asymmetry on CPU:} On Sintel Clean ($436\times1024$), \texttt{raft\_large\_zs} requires 19.18\,s/frame (0.05\,FPS) on CPU vs.\ 3.62\,s/frame (0.28\,FPS) for \texttt{hybrid\_pilot\_2048} and 0.059\,s/frame (17.08\,FPS) for \texttt{dis\_medium}---a $328\times$ latency gap between RAFT-Large and DIS MEDIUM on CPU.
\end{enumerate}

% ----------------------------------------------------------------------
\chapter{Statistical Analysis}
Because per-frame optical flow errors are strongly right-skewed (dominated by occasional extreme-motion outliers such as \texttt{cave\_2} at $\sim$55--60\,px), parametric paired $t$-tests violate normality assumptions. We therefore apply \textbf{two-sided paired Wilcoxon signed-rank tests} (\texttt{scipy.stats.wilcoxon}) alongside \textbf{5{,}000-resample paired bootstrap 95\% confidence intervals} (\texttt{seed=42}) on identical frame pairs.

\begin{figure}[H]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/hybrid_delta_ci_forest_plot.png}
  \caption{Forest plot of paired mean $\Delta\mathrm{AEPE} = \mathrm{AEPE}(\texttt{hybrid\_pilot\_2048}) - \mathrm{AEPE}(\text{baseline})$ with 95\% bootstrap CIs and Wilcoxon $p$-values across all four benchmarks.}
  \label{fig:forest}
\end{figure}

Key statistical conclusions (complete tables appear in Appendix~\ref{app:stats}):
\begin{itemize}[leftmargin=1.5em]
  \item \textbf{FlyingChairs \texttt{val512} ($n=512$):} All 8 comparisons are highly significant ($p < 10^{-63}$). In particular, \texttt{hybrid\_pilot\_2048} beats \texttt{dis\_medium} by $-0.6928$\,px (95\% CI $[-0.7807,-0.6098]$, $p=1.302\times10^{-64}$), while \texttt{raft\_small\_ct} beats Hybrid by $-1.8730$\,px ($p=3.751\times10^{-83}$).
  \item \textbf{MPI-Sintel Clean ($n=23$ seq):} \texttt{hybrid\_pilot\_2048} significantly beats \texttt{dis\_fast} ($-0.8759$\,px, $p=6.387\times10^{-4}$) and both Farneb\"ack presets ($p=2.384\times10^{-7}$). Against \texttt{dis\_medium} ($-0.2533$\,px, CI $[-0.6081,+0.0725]$, $p=0.3765$), statistical power is limited by $n=23$.
  \item \textbf{MPI-Sintel Final ($n=23$ seq):} \texttt{hybrid\_pilot\_2048} yields a bootstrap CI strictly below zero against \texttt{dis\_medium} ($-0.4780$\,px, CI $[-1.0215,-0.0107]$) and borderline Wilcoxon significance ($p=0.06504$), while significantly beating \texttt{dis\_fast} ($-0.6404$\,px, $p=1.118\times10^{-3}$).
  \item \textbf{KITTI Flow 2015 ($n=25$):} \texttt{hybrid\_pilot\_2048} significantly regresses relative to \texttt{dis\_medium} ($+1.4220$\,px, CI $[+0.8244,+2.1127]$, $p=1.192\times10^{-7}$), ties \texttt{dis\_fast} ($+0.2694$\,px, $p=0.9158$), and significantly beats Farneb\"ack ($p=5.960\times10^{-8}$).
  \item \textbf{KITTI Flow 2015 classical ($n=200$):} \texttt{dis\_medium} beats \texttt{farneback\_default} by $-11.1890$\,px ($p=2.741\times10^{-34}$) and \texttt{farneback\_tuned} by $-10.3142$\,px ($p=2.156\times10^{-34}$).
\end{itemize}

% ----------------------------------------------------------------------
\chapter{Qualitative Results and Failure Cases}
Visual inspection uses the Middlebury-style HSV colorwheel (Figure~\ref{fig:colorwheel}) and diverging $\Delta\mathrm{EPE} = \mathrm{EPE}_{\mathrm{Hybrid}} - \mathrm{EPE}_{\mathrm{DIS}}$ maps (blue = Hybrid improves, red = Hybrid regresses).

\begin{figure}[H]
  \centering
  \includegraphics[width=0.32\linewidth]{figures/colorwheel_legend.png}
  \caption{HSV optical flow colorwheel legend (hue = motion direction, saturation = normalized magnitude).}
  \label{fig:colorwheel}
\end{figure}

\section{FlyingChairs \texttt{val512} --- Best Win and Worst Regression}
On sample \texttt{02591} (max GT flow 132.0\,px, overlapping chairs), \texttt{dis\_medium} incurs 22.351\,px AEPE due to severe smearing around the occluded left chair region (Figure~\ref{fig:fc_qual}). \texttt{hybrid\_pilot\_2048} cuts error to 15.631\,px ($\Delta=-6.721$\,px), sharply attenuating the yellow/orange halo in the background gap while preserving the right chair silhouette. \texttt{raft\_small\_ct} reaches 3.759\,px via global correlation. Conversely, worst regression \texttt{10202} ($25.891\to28.048$\,px, $\Delta=+2.157$\,px) reflects extreme textureless/high-outlier motion (84.86\% Fl-all).

\begin{figure}[H]
  \centering
  \includegraphics[width=\linewidth]{figures/qualitative/fc_val512_best_win_02591.png}\\[0.2cm]
  \includegraphics[width=0.92\linewidth]{figures/qualitative/fc_val512_delta_hybrid_best_win_02591.png}
  \caption{FlyingChairs \texttt{val512} best Hybrid win (\texttt{02591}): qualitative predictions/EPE maps (top) and diverging $\Delta\mathrm{EPE}$ map showing $-6.721$\,px reduction (blue) along overlapping chair boundaries (bottom).}
  \label{fig:fc_qual}
\end{figure}

\input{tables/flying_chairs_failure_cases.tex}

\section{MPI-Sintel Clean and Final}
On Sintel Clean, Hybrid achieves its largest gain on \texttt{ambush\_4\_\_frame\_0017} ($11.921\to9.347$\,px, $\Delta=-2.574$\,px) and its worst regression on \texttt{temple\_2\_\_frame\_0025} ($13.152\to14.392$\,px, $\Delta=+1.240$\,px). On motion-blurred Sintel Final, Hybrid wins strongly on fast-action combat scenes: \texttt{ambush\_2\_\_frame\_0011} ($-3.911$\,px, Figure~\ref{fig:sf_qual}), \texttt{ambush\_6\_\_frame\_0010} ($-3.069$\,px), and \texttt{ambush\_4\_\_frame\_0017} ($-2.944$\,px). The single largest error across both passes is \texttt{cave\_2\_\_frame\_0025} (55.60--60.03\,px), dominated by extreme camera rotation and severe low-texture darkness.

\begin{figure}[H]
  \centering
  \includegraphics[width=\linewidth]{figures/qualitative/sintel_final_best_win_ambush_2__frame_0011.png}\\[0.2cm]
  \includegraphics[width=0.92\linewidth]{figures/qualitative/sintel_final_delta_hybrid_best_win_ambush_2__frame_0011.png}
  \caption{MPI-Sintel Final best zero-shot Hybrid win (\texttt{ambush\_2\_\_frame\_0011}, $\Delta=-3.911$\,px under heavy motion blur).}
  \label{fig:sf_qual}
\end{figure}

\input{tables/sintel_clean_failure_cases.tex}
\input{tables/sintel_final_failure_cases.tex}

\section{KITTI Flow 2015 --- Diagnosing Zero-Shot Driving Failure}
On KITTI \texttt{000001} (max GT flow 149.4\,px, oncoming left-lane car), sparse LiDAR ground truth reveals why \texttt{hybrid\_pilot\_2048} regresses $+5.925$\,px ($25.514\to31.438$\,px, Figure~\ref{fig:kitti_qual}): both DIS and Hybrid severely underestimate the fast-approaching vehicle, and Hybrid's residual update amplifies noisy patterns along right-side roadside clutter. By contrast, \texttt{raft\_small\_zs} (6.412\,px) and \texttt{raft\_large\_zs} (5.369\,px) recover both the oncoming car and vertical poles cleanly. Across all 25 KITTI pairs, only \texttt{000014} improved ($-0.064$\,px).

\begin{figure}[H]
  \centering
  \includegraphics[width=\linewidth]{figures/qualitative/kitti_worst_regression_000001.png}\\[0.2cm]
  \includegraphics[width=0.92\linewidth]{figures/qualitative/kitti_delta_hybrid_worst_regression_000001.png}
  \caption{KITTI 2015 worst Hybrid regression (\texttt{000001}, $+5.925$\,px): large-motion oncoming car and roadside clutter exceed the 3-epoch FlyingChairs pilot distribution, whereas RAFT generalizes cleanly.}
  \label{fig:kitti_qual}
\end{figure}

\input{tables/kitti_2015_failure_cases.tex}

% ----------------------------------------------------------------------
\chapter{Discussion and Interpretation}
\section{Why Hybrid Behaves Differently Across FlyingChairs, Sintel, and KITTI}
The sharply contrasting outcomes---strong gain on FlyingChairs \texttt{val512} ($-0.693$\,px), positive zero-shot transfer on Sintel Clean ($-0.253$\,px) and Final ($-0.478$\,px), and negative transfer on KITTI 2015 ($+1.422$\,px)---follow directly from three architectural and training factors:
\begin{enumerate}[leftmargin=1.5em]
  \item \textbf{Absence of an explicit cost volume:} Unlike PWC-Net or RAFT, \texttt{HybridDISRefiner} cannot perform global pixel re-matching when the DIS anchor is wrong by tens of pixels (e.g., KITTI's 149.4\,px oncoming car). Its $1/8$-resolution U-Net bottleneck excels at \emph{local} de-smearing, edge sharpening, and occlusion gap filling when $\mathbf{f}_0$ is already in the right basin.
  \item \textbf{Under-trained pilot distribution:} \texttt{pilot\_2048} saw only 2{,}048 affine-planar synthetic chair pairs for 3 epochs ($\sim$9.2\% of the 22{,}232 training split, 7.5\% of the 40-epoch schedule). It lacks projective ego-motion, road perspective, specular reflections, and sparse high-speed vehicles characteristic of KITTI.
  \item \textbf{Photometric robustness on Sintel Final:} Notably, Hybrid outperformed DIS more strongly on motion-blurred Final ($-0.478$\,px) than on sharp Clean ($-0.253$\,px). When brightness constancy degrades locally, DIS's patch matching weakens, creating greater headroom for learned spatial context and edge-aware residual smoothing.
\end{enumerate}

\section{Honest Speed-vs.-Accuracy Trade-offs}
On CPU, \texttt{DIS} occupies an unmatched Pareto sweet spot for real-time robotics and embedded processing (14.8--123.8\,FPS depending on preset and resolution). \texttt{RAFT-Large} provides the best accuracy across zero-shot tests (2.42--5.37\,px) but runs at 0.05\,FPS on CPU---unusable for real-time CPU control loops. \texttt{HybridDISRefiner} targets \emph{GPU-accelerated} residual refinement where the U-Net branch takes only milliseconds, though its end-to-end budget will still include the CPU DIS forward/backward prepass unless replaced by a GPU optical-flow initializer.

% ----------------------------------------------------------------------
\chapter{Limitations}
To preserve complete academic integrity, six concrete limitations bound the conclusions of this report:
\begin{enumerate}[leftmargin=1.5em]
  \item \textbf{CPU-only benchmark inference (NOT GPU benchmarks):} All reported latency, FPS, and RSS values across FlyingChairs, Sintel, and KITTI were collected on a Windows 11 8-core CPU (7.82\,GB RAM). No CUDA inference FPS or inference VRAM profiling has been run; only \texttt{pilot\_2048} \emph{training} ran on Colab T4 (5{,}864.2\,MiB peak VRAM).
  \item \textbf{Partial MPI-Sintel evaluation:} Both Clean and Final passes cover \textbf{23 out of 1{,}041} official training pairs (1 mid-frame per sequence, zero-shot). Full 1{,}041-pair evaluation and \texttt{raft\_large\_indomain} remain \texttt{PENDING}.
  \item \textbf{Missing external PWC-Net weights:} \texttt{network-default.pytorch} is unavailable locally (\texttt{allow\_download: false}, \texttt{allow\_random\_init: false}); PWC-Net was honestly skipped across all runs rather than evaluated with random weights.
  \item \textbf{Missing \texttt{raft\_large\_ct} on FlyingChairs \texttt{val512}:} \texttt{raft\_small\_ct} completed all 512 pairs (with two laptop sleep pauses on pairs 28--29; median FPS 0.58 unaffected). \texttt{raft\_large\_ct} remains \texttt{PENDING}.
  \item \textbf{No full 40-epoch training or \texttt{v0}--\texttt{v6} ablations:} \texttt{pilot\_2048} is a 3-epoch, 2{,}048-pair pilot (with uncertainty head OFF and $K=1$). Full 40-epoch convergence on 22{,}232 pairs and the single-axis \texttt{v0}--\texttt{v6} ablation matrix remain \texttt{PENDING}.
  \item \textbf{KITTI subset size and zero-shot driving shift:} Multi-family KITTI comparison covers $n=25$ aligned pairs (\texttt{000000..000024}); full $n=200$ evaluation covers classical methods only. Zero-shot Hybrid regresses $+1.4220$\,px vs.\ \texttt{dis\_medium}.
\end{enumerate}

% ----------------------------------------------------------------------
\chapter{Future Scope}
\begin{enumerate}[leftmargin=1.5em]
  \item \textbf{Colab T4 GPU Latency and VRAM Profiling:} Execute the ready single-cell \texttt{notebooks/02\_colab\_benchmark\_suite.ipynb} pipeline to measure \texttt{torch.cuda.Event} core vs.\ end-to-end FPS and peak inference VRAM across all methods.
  \item \textbf{Full 40-Epoch Training and \texttt{v0}--\texttt{v6} Ablations:} Train \texttt{HybridDISRefiner} on all 22{,}232 FlyingChairs pairs (with cached DIS flows) and run \texttt{scripts/run\_ablations.py} to isolate photometric residual, Sobel+FB cues, confidence gating, boundary loss, $K=2$ cascaded warping, and heteroscedastic uncertainty calibration.
  \item \textbf{Domain-Shift Mitigation:} Pretrain on FlyingThings3D, fine-tune on sequence-split Sintel and driving datasets, and investigate adding a compact local cost-volume layer inside the bottleneck to recover large displacements exceeding DIS's basin of attraction.
  \item \textbf{Completing Missing Baselines:} Benchmark \texttt{raft\_large\_ct} on \texttt{val512}, full 1{,}041-pair MPI-Sintel (both zero-shot and \texttt{DEFAULT} in-domain), and PWC-Net after verifying upstream license terms.
  \item \textbf{GPU-Native Initialization:} Replace the CPU OpenCV DIS prepass with a lightweight GPU coarse-flow stage (or TensorRT/ONNX export) to eliminate host-device synchronization overhead in end-to-end real-time deployment.
\end{enumerate}

% ----------------------------------------------------------------------
\chapter{Conclusion}
This project designed, implemented, validated, and documented \texttt{flowbench}---a reproducible optical flow benchmarking framework uniting classical, deep, and hybrid methodologies under strict leakage controls and cryptographic provenance. On commodity CPU hardware, classical \textbf{DIS} dominates real-time throughput while outperforming Farneb\"ack by over 10\,px on the full 200-pair KITTI 2015 dataset ($p=2.156\times10^{-34}$). Our original \textbf{Hybrid DIS + CNN Residual Refiner} (\texttt{pilot\_2048}, trained for just 3 epochs on 2{,}048 pairs) achieves statistically overwhelming improvement over its \texttt{DIS MEDIUM} anchor on strictly held-out FlyingChairs \texttt{val512} ($-0.6928$\,px, $p=1.302\times10^{-64}$), transfers positively zero-shot to both MPI-Sintel Clean ($-0.2533$\,px) and motion-blurred Sintel Final ($-0.4780$\,px, CI $[-1.0215,-0.0107]$), and transparently exposes zero-shot failure under extreme driving ego-motion on KITTI 2015 ($+1.4220$\,px). Meanwhile, pretrained \textbf{RAFT-Large} establishes the zero-shot accuracy upper bound (2.42--5.37\,px) at severe CPU latency (0.05\,FPS). Together, these verified results, honest limitation disclosures, and automated reproducible artifacts form a solid foundation for full-scale GPU training, ablation analysis, and academic evaluation.

% ----------------------------------------------------------------------
% REFERENCES
% ----------------------------------------------------------------------
\bibliographystyle{plain}
\bibliography{references}

% ----------------------------------------------------------------------
% APPENDICES
% ----------------------------------------------------------------------
\appendix
\chapter{Repository Layout and Module Summary}
\begin{table}[htbp]
\centering
\small
\begin{tabular}{lp{10.0cm}}
\toprule
Directory / File & Responsibility \\
\midrule
\texttt{src/flowbench/io/} & Middlebury \texttt{.flo}, KITTI 16-bit PNG, masks, DIS \texttt{.npz} cache, hardened HTTP Range downloader with CRC-32 checks. \\
\texttt{src/flowbench/data/} & Official-split \texttt{FlyingChairsDataset}, sequence-split \texttt{SintelDataset}, native-res \texttt{KITTI2015Dataset}, ZIP64/dataset prep, paired augmentations. \\
\texttt{src/flowbench/ops/} & Bilinear backward warping, padding/unpadding, flow resizing, Sundaram FB consistency, Sobel/flow gradients, local correlation. \\
\texttt{src/flowbench/methods/} & \texttt{FarnebackEstimator}, \texttt{DISEstimator}, \texttt{RAFTEstimator}, pure-PyTorch \texttt{PWCNetEstimator}, \texttt{HybridDISRefiner} + \texttt{HybridFlowLoss}. \\
\texttt{src/flowbench/evaluation/} & AEPE, AAE, Fl-all, Acc$<$1/3/5\,px, regime splits, warp RMSE/PSNR/SSIM, warm-up profiler, bootstrap/Wilcoxon tests, suite runner. \\
\texttt{src/flowbench/training/} & FP16 AMP trainer, \texttt{GradScaler}-safe \texttt{OneCycleLR}, RNG-preserving resume checkpoints, CSV logger, early stopping. \\
\texttt{src/flowbench/visualization/} & HSV colorwheel, Pareto curves, regime breakdowns, qualitative grids, diverging $\Delta\mathrm{EPE}$ maps, MD/LaTeX/CSV exporters. \\
\texttt{configs/} & Declarative YAML specs for datasets, methods, full 40-ep training, \texttt{v0}--\texttt{v6} ablations, and held-out/pilot benchmarks. \\
\texttt{scripts/} & Thin CLI runners + report builders (\texttt{generate\_thesis\_figures.py}, \texttt{build\_btech\_latex.py}, \texttt{build\_btech\_docx.py}). \\
\texttt{tests/} & 11 pytest modules (2{,}270 LOC; 58/58 passing at commit \texttt{0bc1bf7}). \\
\bottomrule
\end{tabular}
\caption{Summary of repository modules and line counts (\texttt{src}: 8{,}996 LOC; \texttt{scripts}: 1{,}349 LOC; \texttt{tests}: 2{,}270 LOC).}
\label{tab:repo_layout}
\end{table}

\chapter{Key Configuration Snapshot (\texttt{configs/train\_hybrid.yaml})}
\begin{lstlisting}
experiment_name: hybrid_dis_cnn_flying_chairs
seed: 42 | deterministic: true | precision: fp16 (T4 training)
model:
  dis_preset: MEDIUM | base_channels: 32 | depth: 4 | flow_norm_scale: 20.0
  padding_multiple: 16 | use_warped_image: true | use_photometric_residual: true
  use_edge_cue: true | use_fb_consistency: true | fb_error_scale: 5.0
  use_confidence_gate: true | use_uncertainty_head: false | num_iterations: 1
loss:
  charbonnier_eps: 0.01 | charbonnier_q: 0.4 | boundary_weight: 2.0
  boundary_grad_thresh: 1.5 | smoothness_weight: 0.02 | smoothness_edge_beta: 10.0
  uncertainty_weight: 0.05
training:
  epochs: 40 | batch_size: 8 | val_batch_size: 4 | lr: 3.0e-4 | weight_decay: 1.0e-4
  scheduler: onecycle | warmup_pct: 0.08 | grad_clip_norm: 1.0 | patience: 10
\end{lstlisting}

\chapter{Complete Paired Statistical Test Tables}
\label{app:stats}
\input{tables/flying_chairs_paired_stats.tex}
\input{tables/sintel_clean_paired_stats.tex}
\input{tables/sintel_final_paired_stats.tex}
\input{tables/kitti_2015_paired_stats.tex}
\input{tables/kitti_2015_classical_n200_paired_stats.tex}

\chapter{Checkpoint and Sample-ID SHA-256 Provenance}
\input{tables/provenance.tex}
\noindent\scriptsize\textbf{Full SHA-256 Digests:}
\begin{itemize}[leftmargin=1.2em]
  \item \texttt{pilot\_2048/best.pt}: \texttt{70f403029f133747e329b4d38ad2971a08d1c747f587180bb996e511fde87577}
  \item \texttt{pilot\_2048/training\_log.csv}: \texttt{c1d6820a5a315454f5315945aae56bec3fc93b504f2ec483e08f34b501663544}
  \item \texttt{raft\_small\_C\_T\_V2}: \texttt{01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27}
  \item \texttt{raft\_large\_C\_T\_V2}: \texttt{1bb1363a43b40f8dea96c530217a7e8b1804ffc77506058db2ec0afa428ad4f6}
  \item \texttt{FlyingChairs val512 IDs}: \texttt{37b9f01b064e42839acdf50b9ace42804ec7a0ae6538b81966d47eb2de1fcafd}
  \item \texttt{KITTI 2015 n=25 IDs}: \texttt{016ce789988771ead625df899bfaec029afdb62e5bb9128e5ad71d094c1bf449}
\end{itemize}
\normalsize

\chapter{Reproducibility Commands and Test Verification}
\begin{lstlisting}
# 1. Install package (preserves existing PyTorch) & run test suite
pip install -e . --no-build-isolation --no-deps
pytest -q                                 # 58/58 passed (47 non-loopback + 11 download/report)

# 2. Regenerate all thesis figures, LaTeX/Overleaf bundle, and Word report
python scripts/generate_thesis_figures.py
python scripts/build_btech_latex.py --zip
python scripts/build_btech_docx.py

# 3. Optional future Colab T4 GPU full benchmark / training / ablations
python scripts/run_colab_benchmark.py \
    --hybrid-checkpoint /content/drive/MyDrive/optical_flow/weights/hybrid_runs/pilot_2048/best.pt \
    --pwc-weights /content/drive/MyDrive/optical_flow/weights/pwc_net/network-default.pytorch \
    --flying-chairs-zip /content/FlyingChairs.zip \
    --download-optional-datasets
\end{lstlisting}

\end{document}
"""


def validate_latex_bundle(out_dir: Path) -> None:
    main = (out_dir / "main.tex").read_text(encoding="utf-8")
    bib = (out_dir / "references.bib").read_text(encoding="utf-8")
    errors: list[str] = []

    # Check inputs and images exist
    inputs = re.findall(r"\\input\{([^}]+)\}", main)
    for inp in inputs:
        if not (out_dir / inp).is_file():
            errors.append(f"Missing \\input file: {inp}")
    imgs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", main)
    for img in imgs:
        if not (out_dir / img).is_file():
            errors.append(f"Missing \\includegraphics file: {img}")

    # Environment balance
    stack: list[str] = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", main):
        if m.group(1) == "begin":
            stack.append(m.group(2))
        elif not stack or stack[-1] != m.group(2):
            errors.append(f"Unmatched \\end{{{m.group(2)}}} vs {stack[-1] if stack else None}")
        else:
            stack.pop()
    if stack:
        errors.append(f"Unclosed environments: {stack}")

    # Brace balance
    ob = len(re.findall(r"(?<!\\)\{", main))
    cb = len(re.findall(r"(?<!\\)\}", main))
    if ob != cb:
        errors.append(f"Unbalanced braces in main.tex: {ob} vs {cb}")

    # Non-ASCII check in main.tex
    bad_chars = sorted({ch for ch in main if ord(ch) > 127})
    if bad_chars:
        errors.append(f"Non-ASCII chars in main.tex: {bad_chars}")

    # Labels / refs across main + tables
    labels: dict[str, list[str]] = {}
    for lbl in re.findall(r"\\label\{([^}]+)\}", main):
        labels.setdefault(lbl, []).append("main.tex")
    for tp in sorted((out_dir / "tables").glob("*.tex")):
        t = tp.read_text(encoding="utf-8")
        if "±" in t or "−" in t or "Δ" in t:
            errors.append(f"Stray Unicode math char in {tp.name}")
        for m in re.finditer(r"\\caption\{((?:[^{}]|\{[^{}]*\})*)\}", t):
            cap = re.sub(r"\\texttt\{[^}]*\}", "", m.group(1))
            if re.search(r"(?<!\\)_", cap):
                errors.append(f"Unescaped '_' in caption of {tp.name}: {m.group(1)!r}")
        for lbl in re.findall(r"\\label\{([^}]+)\}", t):
            labels.setdefault(lbl, []).append(tp.name)
    dups = {k: v for k, v in labels.items() if len(v) > 1}
    if dups:
        errors.append(f"Duplicate labels: {dups}")
    missing_refs = [r for r in re.findall(r"\\ref\{([^}]+)\}", main) if r not in labels]
    if missing_refs:
        errors.append(f"Missing \\ref targets: {missing_refs}")

    # Citations
    bibkeys = set(re.findall(r"@\w+\{([^,\s]+)", bib))
    cites = {k.strip() for g in re.findall(r"\\cite\{([^}]+)\}", main) for k in g.split(",")}
    missing_bib = sorted(cites - bibkeys)
    if missing_bib:
        errors.append(f"Missing BibTeX keys: {missing_bib}")

    # Check unescaped & outside tabular/align/verbatim/lstlisting
    amp_envs = {"tabular", "longtable", "align", "align*", "aligned", "array", "bmatrix", "pmatrix", "cases", "verbatim", "lstlisting"}
    tstack: list[str] = []
    for i, ln in enumerate(main.splitlines(), 1):
        code = ln.split("%", 1)[0]
        if not (set(tstack) & amp_envs) and re.search(r"(?<!\\)&", code):
            errors.append(f"Unescaped '&' outside table/math at main.tex line {i}: {ln.strip()[:80]}")
        for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", code):
            if m.group(1) == "begin":
                tstack.append(m.group(2))
            elif tstack and tstack[-1] == m.group(2):
                tstack.pop()

    if errors:
        raise RuntimeError("B.Tech LaTeX validation FAILED:\n  - " + "\n  - ".join(errors))
    print(
        f"B.Tech LaTeX bundle PASSED validation: {len(inputs)} tables, {len(imgs)} images, "
        f"{len(labels)} unique labels, {len(cites)}/{len(bibkeys)} citations."
    )


def build_btech_latex(out_dir: Path, make_zip: bool = False, zip_path: Path | None = None) -> Path:
    tables = load_all_tables(TABLES_DIR)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    _write_generated_tables(out_dir / "tables", tables)
    _copy_figures(out_dir / "figures")
    shutil.copy2(ROOT / "report" / "references.bib", out_dir / "references.bib")
    (out_dir / "main.tex").write_text(_render_main_tex(), encoding="utf-8")

    validate_latex_bundle(out_dir)

    if make_zip:
        zpath = zip_path or (ROOT / "report" / "Optical_Flow_BTech_Report_Overleaf.zip")
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(out_dir.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=p.relative_to(out_dir))
        print(f"Wrote Overleaf ZIP: {zpath} ({zpath.stat().st_size / 1024 / 1024:.2f} MB)")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build complete B.Tech LaTeX report and Overleaf ZIP.")
    parser.add_argument("--out-dir", type=Path, default=Path("report/btech_report"))
    parser.add_argument("--zip", action="store_true")
    parser.add_argument("--zip-path", type=Path, default=None)
    args = parser.parse_args()
    build_btech_latex(args.out_dir, make_zip=args.zip, zip_path=args.zip_path)


if __name__ == "__main__":
    main()
