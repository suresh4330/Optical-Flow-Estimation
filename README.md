# Deep Optical Flow Estimation Benchmark

**Kosha Labs Technical Assignment** — Research-grade benchmark comparing classical optical flow algorithms against deep neural models and an original **Hybrid DIS + CNN Optical Flow Refinement** architecture.

> **Experimental Integrity Notice:** No training or benchmark numbers have been fabricated or pre-filled. Verified real **CPU** benchmark tables are now populated below for **FlyingChairs held-out `val512` (`n = 512`)**, **MPI-Sintel Clean (`23` sequences)**, **MPI-Sintel Final (`23` sequences)**, and **KITTI Flow 2015 (`n = 25` aligned + `n = 200` classical)**, alongside the T4 `pilot_2048` training log. Remaining runs (PWC-Net external weights, `RAFT-Large` on `val512`, full Sintel `1,041` / `in-domain` RAFT, Colab T4 GPU latency/VRAM profiling, full 40-epoch training, and `v0`–`v6` ablations) stay explicitly marked `PENDING`.

---

## Methods Compared

| Method | Family | Implementation | Execution Device | Pretraining / Domain Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Farnebäck** | Classical | OpenCV (`calcOpticalFlowFarneback`), `default` & `large_motion` | CPU | Training-free |
| **DIS** | Classical | OpenCV (`DISOpticalFlow.create`), `ULTRAFAST` / `FAST` / `MEDIUM` | CPU | Training-free |
| **PWC-Net** | Deep | Pure-PyTorch Sun et al. (2018) / `sniklaus/pytorch-pwc`-compatible (no CuPy) | CPU / CUDA | Strict key-mapping loader + SHA-256; opt-in external weights |
| **RAFT** | Deep | Torchvision `raft_large` & `raft_small` | CPU / CUDA | `C_T_V2` tagged **zero-shot**; `DEFAULT` tagged **in-domain** on Sintel/KITTI; SHA-256 logged |
| **Hybrid DIS + CNN** | Hybrid *(Original)* | Zero-init Residual U-Net conditioned on DIS flow, warped photometric residual, Sobel edges, FB consistency cue, optional confidence gate & uncertainty head | CPU (DIS) + CPU/CUDA (CNN) | Trained on official FlyingChairs split (`22,232` / `640`); DIS prepass included in `end_to_end_ms`; architecture auto-synced from `best.pt` |

---

## Original Contribution: Hybrid DIS + CNN Refinement

1. **Physics-informed conditioning:** Feeds `I1`, backward-warped `W(I2, f_0)`, photometric residual `I1 - W(I2, f_0)`, normalized initial DIS flow `f_0`, Sobel edge magnitude `|∇I1|`, and optional Sundaram et al. forward-backward consistency error/mask from a reverse DIS pass.
2. **Zero-initialized residual head:** At step 0, `f_hat = f_0 + alpha * 0 == f_0` exactly, starting optimization monotonically from the DIS baseline.
3. **Lightweight & T4-friendly:** GroupNorm + SiLU + bilinear upsampling (~1–2M params depending on `base_channels`), trained in FP16 AMP with `OneCycleLR` and full RNG + early-stopping resume state.
4. **Ablatable components** (`configs/ablations_hybrid.yaml`): photometric residual, edge + FB cues, confidence gate `alpha ∈ (0, 1)`, motion-boundary weighted Charbonnier EPE + edge-aware smoothness, 2-iteration cascaded warping, and optional heteroscedastic uncertainty `log(σ²)`.

---

## Setup

### 1. Local Windows Machine (Development, Unit Tests & Classical Smoke Runs)

> Do **not** download multi-GB datasets (`FlyingChairs`, `Sintel`, `KITTI`) onto OneDrive or a low-RAM laptop.

```powershell
# Editable install (preserves local PyTorch)
pip install -e . --no-build-isolation --no-deps

# Inspect environment, hardware, and external paths
python scripts/verify_env.py

# Run full unit test suite (synthetic fixtures only; no downloads)
pytest
```

Copy `.env.example` to `.env` (gitignored) to keep external directories outside OneDrive and outside Git:

```env
FLOW_DATA_DIR=C:/ml_data/optical_flow/datasets
FLOW_WEIGHTS_DIR=C:/ml_data/optical_flow/weights
FLOW_CACHE_DIR=C:/ml_data/optical_flow/cache
FLOW_RESULTS_DIR=C:/ml_data/optical_flow/results
```

### 2. Google Colab NVIDIA T4 (Training & Full GPU Benchmarks)

Use **fast local Colab SSD** (`/content/datasets`, `/content/cache`) for large raw archives and optional DIS flow caches, and **persistent Google Drive** (`/content/drive/MyDrive/optical_flow/{weights,results}`) for checkpoints, `TORCH_HOME`, CSV logs, and figures. *(Free Google Drive is 15 GB and cannot hold extracted FlyingChairs ~30.63 GB.)*

#### Step A — Train Hybrid DIS + CNN (`notebooks/01_colab_train_hybrid_dis_cnn.ipynb`)

1. Open [notebooks/01_colab_train_hybrid_dis_cnn.ipynb](notebooks/01_colab_train_hybrid_dis_cnn.ipynb) on a **T4 GPU** runtime.
2. Mount Drive, clone/pull this repo, install `requirements/colab.txt` (does **not** overwrite Colab's CUDA `torch`/`torchvision`), and run `pip install -e . --no-build-isolation --no-deps`.
3. Inspect, **resume if interrupted**, **CRC-verify**, and extract `/content/FlyingChairs.zip` (~30.63 GB) onto local SSD and validate the official split (`22,232` train / `640` val):
   ```bash
   python scripts/prepare_flying_chairs.py --zip-path /content/FlyingChairs.zip --inspect-only
   python scripts/prepare_flying_chairs.py \
       --zip-path /content/FlyingChairs.zip \
       --output-dir /content/datasets/FlyingChairs_release \
       --resume-download \
       --download-split-file
   ```
   *(`--resume-download` resumes partial archives in-place via HTTP Range without restarting from zero. CRC integrity via `testzip()` runs before extraction. `--download-split-file` fetches only the ~45 KB official `FlyingChairs_train_val.txt` if missing inside the ZIP. Pass `--remove-zip-after-verify` only if disk space is tight and verification passed.)*
4. Run a quick 1-epoch smoke check (`--epochs 1 --max-train-samples 64 --max-val-samples 16 --no-dis-cache`), optional DIS cache (`scripts/cache_dis_flows.py`), then full training (`scripts/train_hybrid.py --config configs/train_hybrid.yaml --num-workers 2`).
5. Resume cleanly after any Colab disconnect with `--resume .../last.pt` (restores model, optimizer, scheduler, AMP scaler, early-stopping counters, CSV headers, and RNG states).

#### Step B — Single-Cell Automated Benchmark Suite & Report Assets (`notebooks/02_colab_benchmark_suite.ipynb`)

Open [notebooks/02_colab_benchmark_suite.ipynb](notebooks/02_colab_benchmark_suite.ipynb) on a **T4 GPU** runtime and run **Cell 1** only. It automatically mounts Google Drive safely, syncs `main`, audits `pilot_2048/best.pt` read-only (never retrains or overwrites), checks PWC-Net weights (`allow_download: false`, never random init), resumes/CRC-verifies/extracts FlyingChairs (single CRC pass) + exports disjoint `pilot128`/`heldout512` IDs, runs the held-out 512 benchmark, optionally prepares & runs **MPI-Sintel** (`clean`/`final`) and **KITTI 2015** (`configs/benchmark_sintel_kitti_pilot.yaml` with honest `hybrid_pilot_2048` zero-shot tags), generates all tables/plots/qualitative grids for every run, and saves a commit-safe `.zip` export bundle to Google Drive.

Equivalent CLI invocation (once Drive is mounted and env vars are configured):

```bash
python -u scripts/run_colab_benchmark.py \
    --hybrid-checkpoint /content/drive/MyDrive/optical_flow/weights/hybrid_runs/pilot_2048/best.pt \
    --pwc-weights /content/drive/MyDrive/optical_flow/weights/pwc_net/network-default.pytorch \
    --flying-chairs-zip /content/FlyingChairs.zip \
    --download-optional-datasets
```

Manual / granular suite commands:

1. Place **MPI-Sintel** (`clean`, `final`, `flow`, `occlusions`, `invalid`) and **KITTI Flow 2015** (`image_2`, `flow_occ`, `flow_noc`, `obj_map`) under `$FLOW_DATA_DIR` (`/content/datasets/`), or let `run_colab_benchmark.py --download-optional-datasets` resume official mirrors safely.
2. Run the unified benchmark suite without manually editing YAML configs:
   ```bash
   python scripts/run_benchmark.py \
       --config configs/benchmark_sintel_kitti_pilot.yaml \
       --hybrid-checkpoint /content/drive/MyDrive/optical_flow/weights/hybrid_runs/pilot_2048/best.pt \
       --pwc-weights /content/drive/MyDrive/optical_flow/weights/pwc_net/network-default.pytorch \
       --allow-download
   ```
   *(Use `configs/benchmark_full.yaml` when evaluating a full 40-epoch `hybrid_dis_cnn` checkpoint. Explicit per-method `allow_download: false` in YAML always overrides `--allow-download`, so PWC-Net never silently downloads or uses random weights. Omit `--allow-download` once RAFT weights are cached in Google Drive `TORCH_HOME`.)*
3. Generate verified Markdown/LaTeX/**CSV** tables (incl. `Params`, `AAE`, `Fl-all`, `Acc<1/3/5px`, `Core/E2E FPS`, `VRAM`, `RSS Δ`, status & skipped disclosures), paired stats CSV+MD, failure-case analysis tables/CSVs, colorwheel legend, Pareto curves, regime breakdowns, training curves, optional ablation deltas, and `report_index.json`:
   ```bash
   python scripts/generate_report_assets.py \
       --run-dir "<RUN_DIR>" \
       --training-csv "<WEIGHTS_DIR>/hybrid_runs/pilot_2048/training_log.csv" \
       --ablation-csv "<WEIGHTS_DIR>/ablations_hybrid/ablation_summary.csv"
   ```

#### Preliminary Held-Out FlyingChairs Benchmark (`pilot_2048`)
- `configs/benchmark_flying_chairs_val512_heldout.yaml` — **primary** comparison on official validation indices `128..639` (`512` pairs excluded from `pilot_2048` model selection).
- `configs/benchmark_sintel_kitti_pilot.yaml` — cross-dataset MPI-Sintel (`clean`/`final`) and KITTI 2015 evaluation reusing `pilot_2048/best.pt` (explicitly labeled `hybrid_pilot_2048`, zero-shot on Sintel/KITTI).
- `configs/benchmark_flying_chairs_val128_diagnostic.yaml` — **diagnostic/smoke only** on indices `0..127` (**overlaps `pilot_2048` model selection; NOT independent**).
- `configs/benchmark_flying_chairs_val.yaml` — full `640`-pair official val split (discloses overlap of indices `0..127`).

---

## Experiment Methodology & Logged Metrics

- **Accuracy Metrics:**
  - `AEPE` / `EPE` (px): masked Euclidean endpoint error over valid finite pixels.
  - `AAE` (deg): Barron/Baker angular error with `+1` homogeneous temporal component.
  - **Accuracy thresholds:** `acc_1px_pct`, `acc_3px_pct`, `acc_5px_pct` (`%` of valid pixels with `EPE < 1, 3, 5 px`).
  - `Fl-all` (`%`): KITTI outlier rate (`EPE > 3.0 px` **and** `EPE / ||gt|| > 0.05`, safe for zero GT magnitude).
  - **Regime breakdowns:** Sintel `noc`/`occ`, speed (`s0–10`, `s10–40`, `s40+`), boundary (`d0–10` vs. interior); KITTI `noc`/`occ`, `bg`/`fg`; plus warped photometric `RMSE`/`PSNR`/`SSIM` and optional FB-consistency error.
- **Efficiency & Complexity Logging:**
  - Warm-up passes excluded; separate `core_time_ms` (`torch.cuda.Event` on GPU) and `end_to_end_ms` (wall-clock incl. transfers and **full DIS forward/backward prepass for Hybrid**).
  - `fps_core`, `fps_e2e`, median FPS, `peak_vram_mb` (CUDA), `rss_delta_mb` (CPU RSS), `total_params`, `trainable_params`, precision, and explicit CPU vs. GPU device tags.
- **Statistical Rigor & Reproducibility:**
  - Per-pair CSV logs (`per_pair_metrics.csv`) + aggregated `summary_metrics.json` (mean, std, median, IQR, P95).
  - Paired bootstrap 95% CIs and two-sided Wilcoxon signed-rank tests (`hybrid vs dis_medium/dis_fast`, `raft_large_zs vs pwc_net/dis_medium`, `raft_large_indomain vs raft_large_zs`).
  - `run_manifest.json` written **upfront** (survives mid-run disconnects) capturing git hash, seed, hardware fingerprint, library versions, dataset split summaries, and checkpoint SHA-256 digests.
- **Leakage Prevention:** Official FlyingChairs `22,232`/`640` split verified before training; MPI-Sintel splits strictly by sequence; KITTI 2015 evaluated at native resolution only; `RAFT C_T_V2` tagged `zero-shot` and `RAFT DEFAULT` tagged `in-domain`.

---

## Benchmark Results Status

| Dataset | Split / Domain | Status |
| :--- | :--- | :--- |
| **FlyingChairs Held-Out (`val512`)** | Official val indices `128..639` (`02591..22867`, `512/512` pairs), CPU (`sha256: 37b9f01b…fcafd`) | **Verified** — Farnebäck, DIS, `Hybrid pilot_2048`, `RAFT-Small C_T_V2` ([flying_chairs_summary.md](results/tables/flying_chairs_summary.md)) |
| **MPI-Sintel Clean** | `23/23` official sequences (1 mid-frame/seq), zero-shot, CPU | **Verified** — All 8 variants ([sintel_clean_summary.md](results/tables/sintel_clean_summary.md)) |
| **MPI-Sintel Final** | `23/23` official sequences (1 mid-frame/seq), zero-shot, CPU | **Verified** — All 8 variants ([sintel_final_summary.md](results/tables/sintel_final_summary.md)) |
| **KITTI Flow 2015 (All 4 Families — 8 Variants)** | Aligned `n=25` pairs (`000000..000024`), zero-shot, CPU (`sha256: 016ce789…bf449`) | **Verified** — ([kitti_2015_summary.md](results/tables/kitti_2015_summary.md)) |
| **KITTI Flow 2015 (Classical Full Set)** | Full official `n=200` pairs, CPU | **Verified** — ([kitti_2015_classical_n200_summary.md](results/tables/kitti_2015_classical_n200_summary.md)) |
| **FlyingChairs Pilot (`pilot_2048`)** | 2,048 train / 128 val (`0..127`), 3 epochs (T4) | **Verified from `training_log.csv`** (`3.5487` vs. DIS `4.1512 px`; not held-out) |
| PWC-Net, `RAFT-Large` on `val512`, full Sintel `1,041`, T4 GPU profiling, full 40-ep training & `v0`–`v6` ablations | External weights / Colab T4 | `PENDING` |

### Cross-Dataset Executive Summary (Real Verified CPU Benchmarks)

| Dataset | Scope / Domain | `dis_medium` AEPE | `hybrid_pilot_2048` AEPE | `Δ = Hybrid − DIS` | Wilcoxon `p` | `raft_small` AEPE | `raft_large` AEPE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FlyingChairs `val512`** | `n = 512` held-out (`in-domain`) | `4.691 px` | **`3.998 px`** | **`−0.6928 px`** | **`1.302e-64`** | `2.125 px` | `PENDING` |
| **MPI-Sintel Clean** | `n = 23` seq (`zero-shot`) | `6.226 px` | **`5.972 px`** | **`−0.2533 px`** | `0.3765` *(vs `dis_fast`: `6.39e-04`)* | `3.255 px` | `2.595 px` |
| **MPI-Sintel Final** | `n = 23` seq (`zero-shot`) | `8.157 px` | **`7.679 px`** | **`−0.4780 px`** | `0.0650` *(CI `[-1.022, -0.011]`)* | `5.823 px` | `5.368 px` |
| **KITTI Flow 2015** | `n = 25` driving (`zero-shot`) | `7.124 px` | `8.546 px` | `+1.4220 px` | `1.192e-07` *(vs Farnebäck: `5.96e-08`)* | `3.265 px` | `2.421 px` |

*(Key insight: Even trained for only 3 epochs on 2,048 FlyingChairs pairs, `hybrid_pilot_2048` significantly improves over its `DIS MEDIUM` anchor on held-out FlyingChairs `val512` and transfers positively zero-shot to both Sintel Clean and motion-blurred Sintel Final, saving up to `−6.72 px` on FlyingChairs `02591` and `−3.91 px` on Sintel Final `ambush_2`. It regresses `+1.42 px` vs. `DIS MEDIUM` only on large-motion real-world driving KITTI 2015, pinpointing domain shift. Full per-method tables, paired bootstrap CIs, and failure cases live in [results/tables/](results/tables/).)*

### Verified Real Benchmark Results — KITTI Flow 2015 (CPU, seed `42`)

> **Hardware & Provenance:** Windows 11, AMD64 8 logical cores, 7.82 GB RAM, `torch 2.13.0+cpu`, `torchvision 0.28.0+cpu`, `cv2 5.0.0`, native resolution `375 × 1242`, `n_warmup = 5`, deterministic. Merged from identical-ID runs (`sample_ids_sha256 = 016ce789988771ead625df899bfaec029afdb62e5bb9128e5ad71d094c1bf449`). `hybrid_pilot_2048` checkpoint SHA-256: `70f403029f133747e329b4d38ad2971a08d1c747f587180bb996e511fde87577` (`2,253,795` params, `DIS=MEDIUM`, `base_ch=32`, `depth=4`, `fb=True`, `gate=True`, `iters=1`). Both `hybrid_pilot_2048` and `RAFT C_T_V2` are strictly **zero-shot** on KITTI. `PWC-Net` remains skipped (`allow_download: false`).

#### A. Aligned Multi-Family Comparison (`n = 25` pairs, `000000..000024`)

| Method | Family | Device | Eval Domain | Params | AEPE (px) | AAE (deg) | Fl-all (%) | Acc<1px (%) | Acc<3px (%) | Acc<5px (%) | Core FPS (med) | E2E FPS (med) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `farneback_default` | classical | cpu | N/A | 0 | `15.903 ± 15.118` | `20.26 ± 9.85` | `40.16 ± 21.75` | `50.1 ± 23.0` | `59.8 ± 21.8` | `63.0 ± 21.4` | `4.77` | `4.75` |
| `farneback_tuned` | classical | cpu | N/A | 0 | `14.613 ± 13.808` | `19.80 ± 8.82` | `40.04 ± 20.63` | `47.2 ± 22.1` | `59.9 ± 20.6` | `63.9 ± 20.0` | `3.23` | `3.23` |
| `dis_ultrafast` | classical | cpu | N/A | 0 | `8.695 ± 10.850` | `10.75 ± 7.78` | `28.51 ± 17.88` | `49.6 ± 22.0` | `71.2 ± 18.1` | `77.2 ± 16.7` | `92.63` | `85.72` |
| `dis_fast` | classical | cpu | N/A | 0 | `8.277 ± 10.799` | `9.68 ± 8.39` | `26.24 ± 16.96` | `55.4 ± 20.9` | `73.5 ± 17.1` | `78.6 ± 16.0` | `54.64` | `51.47` |
| `dis_medium` | classical | cpu | N/A | 0 | `7.124 ± 10.111` | `7.24 ± 6.51` | `20.20 ± 15.41` | `69.4 ± 18.1` | `79.5 ± 15.6` | `82.8 ± 14.8` | `14.95` | `14.83` |
| `hybrid_pilot_2048` | hybrid | cpu | zero-shot | `2.25M` | `8.546 ± 11.240` | `8.50 ± 8.00` | `21.75 ± 16.01` | `68.1 ± 18.2` | `78.0 ± 16.2` | `81.2 ± 15.5` | `0.26` | `0.26` |
| `raft_small_zs` | deep | cpu | zero-shot | `0.99M` | `3.265 ± 3.687` | `4.19 ± 1.89` | `14.24 ± 12.55` | `66.5 ± 19.4` | `84.9 ± 13.6` | `89.1 ± 11.4` | `0.25` | `0.24` |
| `raft_large_zs` | deep | cpu | zero-shot | `5.26M` | `2.421 ± 2.352` | `3.28 ± 1.58` | `8.98 ± 8.33` | `78.0 ± 16.3` | `90.1 ± 9.7` | `92.7 ± 7.6` | `0.05` | `0.05` |

*Paired Wilcoxon signed-rank tests (`n = 25`, 5,000 bootstrap resamples):* `hybrid_pilot_2048 − dis_medium`: `+1.4220 px` (`95% CI [+0.8244, +2.1127]`, `p = 1.192e-07`); `hybrid_pilot_2048 − dis_fast`: `+0.2694 px` (`p = 0.9158`); `hybrid_pilot_2048 − farneback_default`: `−7.3566 px` (`p = 5.96e-08`); `hybrid_pilot_2048 − farneback_tuned`: `−6.0664 px` (`p = 5.96e-08`); `raft_large_zs − hybrid_pilot_2048`: `−6.1258 px` (`p = 5.96e-08`); `raft_small_zs − hybrid_pilot_2048`: `−5.2812 px` (`p = 5.96e-08`); `raft_large_zs − dis_medium`: `−4.7038 px` (`p = 5.96e-08`); `raft_large_zs − raft_small_zs`: `−0.8446 px` (`p = 3.195e-05`).

*Domain-Shift Finding:* While `hybrid_pilot_2048` improves monotonically over `DIS MEDIUM` on its in-domain **FlyingChairs** pilot val split (`4.1512 → 3.5487 px`, `Fl-all 17.31% → 15.04%` in `results/tables/pilot_2048_training_log.csv`), it **regresses `+1.4220 px` vs. `dis_medium`** in zero-shot transfer to large-motion KITTI driving scenes (improving only on `000014`: `−0.0638 px`; worst regressions: `000001` `+5.925 px`, `000006` `+5.380 px`, `000021` `+5.213 px`). Training on the full `22,232`-pair FlyingChairs split (+ FlyingThings3D) and `v0`–`v6` ablations remain key next steps.

#### B. Full Official Classical Benchmark (`n = 200` pairs, CPU)

| Method | AEPE (px) | AAE (deg) | Fl-all (%) | Acc<1px (%) | Acc<3px (%) | Acc<5px (%) | Core FPS (med) | E2E FPS (med) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `farneback_default` | `27.554 ± 20.028` | `26.17 ± 14.38` | `53.63 ± 22.70` | `36.2 ± 23.1` | `46.4 ± 22.7` | `49.9 ± 22.7` | `4.72` | `4.71` |
| `farneback_tuned` | `26.679 ± 19.152` | `25.96 ± 13.63` | `54.63 ± 22.12` | `33.2 ± 22.7` | `45.3 ± 22.1` | `49.6 ± 21.9` | `3.22` | `3.21` |
| `dis_ultrafast` | `18.834 ± 16.732` | `12.38 ± 11.30` | `44.37 ± 23.96` | `35.5 ± 23.9` | `55.4 ± 24.1` | `62.2 ± 23.0` | `96.43` | `90.45` |
| `dis_fast` | `17.992 ± 16.225` | `10.44 ± 10.31` | `41.56 ± 23.30` | `40.3 ± 23.7` | `58.2 ± 23.4` | `64.0 ± 22.5` | `55.14` | `53.11` |
| `dis_medium` | `16.365 ± 15.603` | `9.08 ± 9.70` | `33.49 ± 20.93` | `54.0 ± 23.0` | `66.2 ± 21.1` | `70.0 ± 20.3` | `17.07` | `16.88` |

*Paired Wilcoxon (`n = 200`):* `dis_medium − farneback_default`: `−11.1890 px` (`p = 2.741e-34`); `dis_medium − farneback_tuned`: `−10.3142 px` (`p = 2.156e-34`).

Generated assets: [results/tables/](results/tables/) (`csv`, `md`, `tex`), [results/figures/](results/figures/) (Pareto curves, regime breakdowns, colorwheel legend, and KITTI qualitative + ΔEPE grids under `results/figures/qualitative/`).

### Final Submission Deliverables

| Deliverable | Path | Status |
| :--- | :--- | :--- |
| **Overleaf-ready LaTeX package** | [report/overleaf/](report/overleaf/) (`main.tex`, `references.bib`, fixed `tables/*.tex`, `figures/`) | Ready (upload folder or run `scripts/build_overleaf_bundle.py --zip`) |
| **LaTeX source (repo layout)** | [report/main.tex](report/main.tex) + [report/references.bib](report/references.bib) | Validated (pure ASCII, `0` citation/ref errors) |
| **Word technical report** | [report/Optical_Flow_Benchmark_Report.docx](report/Optical_Flow_Benchmark_Report.docx) | Ready (CSV tables + paired stats + failure cases + figures) |
| **Project presentation deck** | [report/Optical_Flow_Benchmark_Presentation.pptx](report/Optical_Flow_Benchmark_Presentation.pptx) | Ready (14 slides, 16:9 widescreen, CSV-driven + speaker notes) |
| **Submission checklist** | [report/SUBMISSION_CHECKLIST.md](report/SUBMISSION_CHECKLIST.md) | Ready |
| **Verified benchmark artifacts** | [results/tables/](results/tables/) & [results/figures/](results/figures/) | Verified **CPU** benchmarks (no fabricated metrics) |

### Limitations & Scope Disclosures

1. **CPU-only benchmark inference (NOT GPU FPS):** All reported benchmark throughput (`FPS`) and latency numbers across FlyingChairs `val512`, MPI-Sintel Clean/Final, and KITTI 2015 were measured on a **Windows 11 8-core CPU** (`torch 2.13.0+cpu`, `cv2 5.0.0`, `7.82 GB` RAM). No CUDA inference FPS or inference VRAM profiling exists yet; only the `pilot_2048` **training** run executed on a Google Colab T4 GPU (`5864.2 MiB` peak training VRAM).
2. **Partial MPI-Sintel evaluation:** Both Clean and Final passes evaluate **23 / 1,041** official training pairs (1 deterministic mid-sequence frame from every one of the 23 official sequences, zero-shot). Full `1,041`-pair Sintel evaluation and `raft_large_indomain` remain `PENDING`.
3. **Missing PWC-Net weights:** External `network-default.pytorch` weights are not supplied (`allow_download: false`, `allow_random_init: false`); PWC-Net is honestly skipped (`completed_with_skips`) rather than evaluated with random initialization.
4. **Missing `raft_large_ct` on FlyingChairs `val512`:** `raft_small_ct` completed all `512/512` pairs (encountering 2 laptop sleep pauses on pairs 28–29; median E2E FPS `0.58` unaffected). `raft_large_ct` remains `PENDING`.
5. **No full 40-epoch training or `v0`–`v6` ablations:** `hybrid_pilot_2048` was trained for only **3 epochs on 2,048 FlyingChairs pairs** (val indices `0..127` used for model selection and excluded from held-out `val512`). Full 40-epoch training on `22,232` pairs and the single-axis `v0`–`v6` ablation matrix remain `PENDING`.
6. **Zero-shot driving domain shift:** `hybrid_pilot_2048` beats `dis_medium` on FlyingChairs `val512` (`−0.6928 px`, `p = 1.302e-64`), Sintel Clean (`−0.2533 px`, `p = 0.3765`), and Sintel Final (`−0.4780 px`, `p = 0.06504`), but regresses `+1.4220 px` vs. `dis_medium` on large-motion KITTI 2015 driving scenes (`p = 1.192e-07`).

### Updating With Future Colab T4 GPU Runs
If optional T4 GPU profiling, full 40-epoch training, or `v0`–`v6` ablations are executed later, copy only lightweight summaries (`run_manifest.json`, `summary_metrics.json`, `report_assets/tables/*.{md,tex,csv}`, `report_assets/figures/*.png`) into `results/`, then re-run `python scripts/build_word_report.py`, `python scripts/build_overleaf_bundle.py --zip`, and `python scripts/build_presentation.py` to refresh every submission artifact cleanly. Never commit datasets, `.env*` credentials, `.pt`/`.pth`/`.pytorch` checkpoints, caches, or raw arrays (enforced in `.gitignore`).

---

## Repository Layout

- `src/flowbench/` — modular package (`io`, `data` incl. `flying_chairs_prep.py` & `dataset_prep.py`, `ops`, `methods/{classical,deep,hybrid}`, `evaluation`, `training`, `visualization`, `colab_pipeline`, `config`, `reproducibility`, `device`, `cli`)
- `configs/` — YAML experiment, dataset, method, training, ablation, and benchmark specifications (incl. `benchmark_flying_chairs_val512_heldout.yaml` & `benchmark_sintel_kitti_pilot.yaml`)
- `scripts/` — thin CLI entry points (`verify_env.py`, `prepare_flying_chairs.py`, `cache_dis_flows.py`, `train_hybrid.py`, `run_ablations.py`, `run_benchmark.py`, `run_colab_benchmark.py`, `generate_report_assets.py`)
- `notebooks/` — thin Colab T4 orchestration notebooks (`01_colab_train_hybrid_dis_cnn.ipynb`, single-cell `02_colab_benchmark_suite.ipynb`)
- `tests/` — analytical unit tests covering I/O, FlyingChairs/Sintel/KITTI zip & split prep, warping/transforms/worker RNG, metrics + accuracy thresholds, pure-PyTorch correlation, Hybrid zero-init identity & checkpoint audit/auto-sync, resume/early-stopping, manifest/profiling logging, end-to-end Colab pipeline orchestration, notebook syntax, and headless visualization
