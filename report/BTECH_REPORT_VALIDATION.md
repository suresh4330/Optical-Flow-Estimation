# B.Tech Project Report — Validation Summary

**Repository:** `https://github.com/suresh4330/Optical-Flow-Estimation`  
**Verified Benchmark Baseline Commit:** `0bc1bf7` *(Docs baseline: `184ad85`)*  
**Report Type:** Final-Year B.Tech. Computer Science Project Report (`report/btech_report/` & `report/Optical_Flow_BTech_Report.docx`)

---

## 1. Automated Verification Results

| Check | Result | Details |
| :--- | :---: | :--- |
| **CSV → DOCX Verbatim Metrics** | **PASS** | `0` missing `AEPE (px)` entries across all 5 summary CSVs (`flying_chairs`, `sintel_clean`, `sintel_final`, `kitti_2015`, `kitti_2015_classical_n200`) |
| **CSV → LaTeX Verbatim Metrics** | **PASS** | `0` missing `AEPE (px)` or `E2E FPS (med)` entries across all 5 generated `.tex` summary tables |
| **31 Required Sections / Chapters** | **PASS** | Title Page, Certificate placeholder, Declaration placeholder, Acknowledgement, Abstract, TOC, LOF, LOT, Chapters 1–21, References, Appendices A–E |
| **LaTeX Syntax & Bundle Check** | **PASS** | `17` tables, `22` embedded figures, `43` unique labels, `0` duplicate labels, `0` missing `\ref`, `0` missing `\input`/`\includegraphics`, `0` unescaped `&`, `0` non-ASCII chars in `main.tex`, `0` stray Unicode math chars in `tables/*.tex`, balanced environments & braces |
| **Bibliography & Citations** | **PASS** | `10 / 10` entries in `report/references.bib` cited in `main.tex` (`0` missing keys, `0` fabricated citations) |
| **Overleaf ZIP Integrity** | **PASS** | `report/Optical_Flow_BTech_Report_Overleaf.zip` — `9,791,120` B (`9.34 MB`), `47` entries, `testzip() = None` |
| **Word DOCX Structure & TOC** | **PASS** | `report/Optical_Flow_BTech_Report.docx` — `6,882,414` B, **45 A4 pages** (9 Roman `i–ix` + 36 Arabic `1–36`), `18` figures, `17` tables, `15` numbered equations, native Word TOC updated (`1. Introduction → 1` through `Appendix E → 36`) + populated LOF & LOT |
| **Thesis Figures Visual Inspection** | **PASS** | All 6 newly generated 300 DPI diagrams/charts inspected (`hybrid_architecture_diagram.png`, `system_pipeline_diagram.png`, `cross_dataset_aepe_chart.png`, `cross_dataset_cpu_fps_chart.png`, `accuracy_thresholds_chart.png`, `hybrid_delta_ci_forest_plot.png`) — zero overlaps |
| **Unit Test Suite** | **PASS** | `58 / 58` tests passed (`47` non-loopback + `11` download/reporting) |

## 2. Academic Integrity & Scope Disclosures Verified

- [x] Personal, supervisor, institutional, certificate, and declaration fields use explicit **`[Placeholder]`** tags (nothing fabricated).
- [x] **CPU vs. GPU strictly separated:** All benchmark latency/FPS/RSS tables are explicitly labeled **CPU** (Windows 11 8-core, `7.82 GB` RAM, `torch 2.13.0+cpu`, `cv2 5.0.0`). Only `pilot_2048` *training* ran on Colab T4 (`5,864.2 MiB` peak training VRAM).
- [x] **MPI-Sintel partial subset disclosed:** Explicitly documented as **23 / 1,041** official pairs (1 deterministic mid-frame per sequence, zero-shot).
- [x] **Missing `PWC-Net` weights disclosed:** `allow_download: false`, `allow_random_init: false`; skipped honestly rather than using random weights.
- [x] **Missing `raft_large_ct` on FlyingChairs `val512` disclosed** (plus `raft_small_ct` laptop sleep pauses on pairs 28–29; median FPS `0.58` unaffected).
- [x] **3-epoch `pilot_2048` distinguished from full 40-epoch training & `v0`–`v6` ablations**, and `use_uncertainty_head = False` (`train_loss_uncertainty = 0.0`) explicitly separated from code implemented for future ablation `v6`.
- [x] **Local PDF compilation limitation:** No `pdflatex`/`xelatex`/`tectonic`/`LibreOffice` compiler is installed locally, and headless Word COM PDF export (`ExportAsFixedFormat`/`SaveAs2`) stalls on this Windows host. To produce the final PDF:
  - **Option A (LaTeX PDF — recommended):** Upload `report/Optical_Flow_BTech_Report_Overleaf.zip` to Overleaf → Compiler: `pdfLaTeX` → Recompile → Download PDF.
  - **Option B (Word PDF):** Open `report/Optical_Flow_BTech_Report.docx` in Microsoft Word → `File → Save As → PDF`.

## 3. Source Code Fact-Checks Confirmed

- `HybridDISRefiner` (`src/flowbench/methods/hybrid/refiner_arch.py`): `14` input channels (`3+2+3+3+1+2`), `base_channels=32`, `depth=4` (`[32, 64, 128, 256]`), `GroupNorm` + `SiLU`, stride-2 conv downsampling, bilinear upsampling, zero-init `delta_head` × `flow_norm_scale=20.0`, zero-init `gate_head` (`sigmoid(0)=0.5`), `log_var` clamped `[-6, 6]`, `2,253,795` total parameters.
- `HybridDISCNNEstimator` (`estimator.py`): `core_total_ms` sums DIS forward + DIS backward + CNN forward times; `end_to_end_ms` captures full preprocessing through export.
- `HybridFlowLoss` (`losses.py`): Charbonnier `eps=0.01, q=0.4`, `boundary_weight=2.0`, `boundary_grad_thresh=1.5`, `smoothness_weight=0.02`, `smoothness_edge_beta=10.0`, `uncertainty_weight=0.05`.
- `read_kitti_flow_png` (`flow_io.py`): BGR 16-bit PNG decoded via `u=(R-32768)/64, v=(G-32768)/64, valid=(B>0)`.
- `flowbench` codebase: `8,996` LOC (`src/`), `2,270` LOC (`tests/`), `1,349` LOC (`scripts/`).
