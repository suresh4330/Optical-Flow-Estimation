# Final Project Submission Checklist — Deep Optical Flow Estimation Benchmark

**Repository:** `https://github.com/suresh4330/Optical-Flow-Estimation`  
**Verified Baseline Benchmark Commit:** `0bc1bf7` *(CPU cross-dataset runs; see latest `main` commit for final submission docs)*

---

## 1. Assignment Criteria Traceability

- [x] **≥2 Classical methods:** `Farnebäck` (`default`, `large_motion`) and `DIS` (`ULTRAFAST`, `FAST`, `MEDIUM`)
- [x] **≥2 ML/DL methods:** `RAFT` (`raft_small`, `raft_large`) and original **Hybrid DIS + CNN Refinement** (`hybrid_pilot_2048`, `2,253,795` params), plus optional pure-PyTorch `PWC-Net` wrapper
- [x] **Public open-source datasets:** FlyingChairs (`val512` held-out), MPI-Sintel (`Clean` & `Final`), KITTI Flow 2015
- [x] **Proper KPI outputs:** `AEPE`, `AAE`, `Fl-all`, `Acc<1/3/5px`, core vs. E2E `FPS`/`ms`, `Params`, `RSS Δ` (CPU), peak training `VRAM` (`pilot_2048`), paired 95% bootstrap CIs & Wilcoxon tests, failure cases, Pareto & qualitative `ΔEPE` visuals
- [x] **Out-of-the-box thinking:** Physics-informed zero-init residual U-Net (`f_hat = f_0 + α · Δf`) with warped photometric residual, Sobel edge magnitude, Sundaram forward-backward consistency cue, confidence gate, and boundary-weighted Charbonnier + edge-aware smoothness objective
- [x] **LaTeX & Word documentation:** Self-contained Overleaf package + `.docx` report + `.pptx` presentation

## 2. Final Deliverables Ready for Submission

| Deliverable | Path | Verification |
| :--- | :--- | :--- |
| **Overleaf-ready LaTeX bundle** | [`report/overleaf/`](overleaf/) | Standalone (`tables/`, `figures/`, `references.bib`, `main.tex`); zero broken links, pure ASCII, escaped `\_` & `$\pm$`, unique labels |
| **Local Overleaf ZIP (one-click upload)** | `report/Optical_Flow_Overleaf_Report.zip` *(gitignored; regenerate via `python scripts/build_overleaf_bundle.py --zip`)* | Ready for **Overleaf → New Project → Upload Project → Compile with `pdfLaTeX`** |
| **Word Technical Report** | [`report/Optical_Flow_Benchmark_Report.docx`](Optical_Flow_Benchmark_Report.docx) | Dynamic CSV tables, paired stats, failure cases, executive summary, limitations, and embedded figures |
| **Project Presentation Deck** | [`report/Optical_Flow_Benchmark_Presentation.pptx`](Optical_Flow_Benchmark_Presentation.pptx) | 14 slides (16:9), vector architecture diagram, CSV-driven charts & tables, real `ΔEPE` maps, speaker notes |
| **LaTeX Source (repo layout)** | [`report/main.tex`](main.tex) + [`report/references.bib`](references.bib) | Validated syntax, citations (`10/10` cited), labels & refs |
| **Verified Tables & Figures** | [`../results/tables/`](../results/tables/) & [`../results/figures/`](../results/figures/) | `61` commit-safe files (`.csv`, `.md`, `.tex`, `.png`) — zero raw dumps, datasets, or weights |
| **Repository README** | [`../README.md`](../README.md) | Accurate cross-dataset summary, links, disclosures, and reproducibility commands |

## 3. Experimental Integrity & Provenance Checks

- [x] **Zero fabricated metrics:** Every table/chart number traces directly to `results/tables/*.csv`
- [x] **CPU vs. GPU strictly separated:** All benchmark FPS/latency tables are explicitly labeled **CPU** (Windows 11 8-core, `7.82 GB` RAM, `torch 2.13.0+cpu`, `cv2 5.0.0`). Only `pilot_2048` **training** ran on Colab T4 (`5864.2 MiB` peak training VRAM).
- [x] **Leakage prevention:** FlyingChairs `val512` (`indices 128..639`, `02591..22867`, `sha256: 37b9f01b…fcafd`) is strictly disjoint from `pilot_2048` val (`indices 0..127`). KITTI aligned `n=25` sample ordering is SHA-256 verified (`016ce789…bf449`).
- [x] **Domain tags explicit:** `hybrid_pilot_2048` and `RAFT C_T_V2` are tagged **`in-domain`** on FlyingChairs and **`zero-shot`** on MPI-Sintel and KITTI 2015.
- [x] **Checkpoint preserved unmodified:** `pilot_2048/best.pt` (`27,118,723` B, `sha256: 70f403029f133747e329b4d38ad2971a08d1c747f587180bb996e511fde87577`)
- [x] **Archives preserved:** `data_scene_flow.zip` (`1.68 GB`) and `MPI-Sintel-complete.zip` (`5.63 GB`) untouched outside Git
- [x] **Unit test suite:** `58/58` passed (`47` non-loopback + `11` download/reporting) at `0bc1bf7`
- [x] **Clean Git repository:** No datasets, `.env*`, checkpoints, `.zip` archives, or raw `results/runs/` committed

## 4. Explicitly Disclosed Limitations / Pending Items

- [ ] **Colab T4 GPU inference profiling** (inference FPS & inference VRAM not yet measured on CUDA)
- [ ] **Full MPI-Sintel evaluation** (`23 / 1,041` official training pairs evaluated — 1 mid-frame per sequence; `raft_large_indomain` pending)
- [ ] **External `PWC-Net` weights** (`network-default.pytorch` absent; `allow_download: false`, skipped honestly — never random init)
- [ ] **`raft_large_ct` on FlyingChairs `val512`** (`raft_small_ct` completed `512/512`, with 2 laptop sleep pauses on pairs 28–29; median E2E FPS `0.58` unaffected)
- [ ] **Full 40-epoch FlyingChairs training (`22,232/640`) & `v0`–`v6` ablations** (current Hybrid checkpoint is a 3-epoch, `2,048`-pair pilot)
- [ ] **Overleaf PDF export** (compile `report/Optical_Flow_Overleaf_Report.zip` on Overleaf with `pdfLaTeX` to obtain final PDF)

## 5. Quick Submission Steps for the Author

1. **Compile PDF on Overleaf:** Run `python scripts/build_overleaf_bundle.py --zip` locally, upload `report/Optical_Flow_Overleaf_Report.zip` to Overleaf (**New Project → Upload Project**), confirm compiler is `pdfLaTeX`, click **Recompile**, and download `main.pdf`.
2. **Review deliverables:** Open `report/Optical_Flow_Benchmark_Report.docx`, `report/Optical_Flow_Benchmark_Presentation.pptx`, and your compiled `main.pdf`.
3. **Attach to submission email:** Attach `main.pdf` (and/or `.docx`), `.pptx`, and share `https://github.com/suresh4330/Optical-Flow-Estimation`.
