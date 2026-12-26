# Deep Optical Flow Estimation Benchmark

**Kosha Labs Technical Assignment** — Research-grade benchmark comparing classical optical flow algorithms against deep neural models and an original **Hybrid DIS + CNN Optical Flow Refinement** architecture.

> **Experimental Integrity Notice:** No benchmark numbers have been fabricated or pre-filled. All tables below remain `PENDING` until real datasets are evaluated on hardware (planned on **Google Colab NVIDIA T4 GPU**) and verified `run_manifest.json` + CSV artifacts are generated.

---

## Methods Compared

| Method | Family | Implementation | Execution Device | Pretraining / Domain Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Farneback** | Classical | OpenCV (`calcOpticalFlowFarneback`), default & tuned | CPU | Training-free |
| **DIS** | Classical | OpenCV (`DISOpticalFlow.create`), `ULTRAFAST` / `FAST` / `MEDIUM` | CPU | Training-free |
| **PWC-Net** | Deep | Pure-PyTorch Sun et al. (2018) / `sniklaus/pytorch-pwc`-compatible (no CuPy) | CPU / CUDA | Strict key-mapping loader; opt-in external weights |
| **RAFT** | Deep | Torchvision `raft_large` & `raft_small` | CPU / CUDA | `C_T_V2` tagged **zero-shot**; `DEFAULT` tagged **in-domain** on Sintel/KITTI |
| **Hybrid DIS + CNN** | Hybrid *(Original)* | Compact zero-init Residual U-Net conditioned on DIS flow, warped photometric residual, Sobel edges, FB consistency cue, optional confidence gate & uncertainty head | CPU (DIS) + CPU/CUDA (CNN) | Trained on FlyingChairs (`22,232`/`640`); DIS prepass time included in end-to-end FPS |

---

## Original Contribution: Hybrid DIS + CNN Refinement

1. **Physics-informed conditioning:** Feeds `I1`, backward-warped `W(I2, f_0)`, photometric residual `I1 - W(I2, f_0)`, normalized initial DIS flow `f_0`, Sobel edge magnitude `|∇I1|`, and optional Sundaram et al. forward-backward consistency error/mask from a reverse DIS pass.
2. **Zero-initialized residual head:** At step 0, `f_hat = f_0 + alpha * 0 == f_0` exactly, starting optimization monotonically from the DIS baseline.
3. **Lightweight & T4-friendly:** GroupNorm + SiLU + bilinear upsampling (~1–2M params depending on `base_channels`), trained in FP16 AMP with `OneCycleLR`.
4. **Ablatable components** (`configs/ablations_hybrid.yaml`): photometric residual, edge + FB cues, confidence gate `alpha ∈ (0, 1)`, motion-boundary weighted Charbonnier EPE + edge-aware smoothness, 2-iteration cascaded warping, and optional heteroscedastic uncertainty `log(σ²)`.

---

## Quick Start

### 1. Local Windows Environment (Development, Unit Tests & Classical Smoke Runs)

```powershell
# Install package without overwriting local PyTorch
pip install -e . --no-build-isolation --no-deps

# Verify Python, PyTorch/CUDA, OpenCV, RAM, and external paths
python scripts/verify_env.py

# Run unit tests (synthetic analytical fixtures only; no downloads)
pytest
```

Copy `.env.example` to `.env` to keep datasets, pretrained weights, and caches **outside OneDrive and outside git**:

```env
FLOW_DATA_DIR=C:/ml_data/optical_flow/datasets
FLOW_WEIGHTS_DIR=C:/ml_data/optical_flow/weights
FLOW_CACHE_DIR=C:/ml_data/optical_flow/cache
FLOW_RESULTS_DIR=C:/ml_data/optical_flow/results
```

### 2. Google Colab NVIDIA T4 (Training & Full GPU Benchmarks)

1. Open [notebooks/01_colab_train_hybrid_dis_cnn.ipynb](notebooks/01_colab_train_hybrid_dis_cnn.ipynb) to mount Drive, install `requirements/colab.txt` (preserving Colab's CUDA `torch`/`torchvision`), optionally cache DIS flows, and train/resume `HybridDISRefiner` with FP16 AMP.
2. Open [notebooks/02_colab_benchmark_suite.ipynb](notebooks/02_colab_benchmark_suite.ipynb) to evaluate all methods on MPI-Sintel (`clean` & `final`) and KITTI Flow 2015, then generate Markdown/LaTeX tables, Pareto plots, breakdown charts, and paired Wilcoxon tests.

---

## Benchmark Results Status

| Dataset | Split / Domain | Status |
| :--- | :--- | :--- |
| MPI-Sintel Clean | Full training set (zero-shot for Chairs/Things models; *in-domain* flagged for `RAFT DEFAULT`) | `PENDING (not yet executed)` |
| MPI-Sintel Final | Full training set | `PENDING (not yet executed)` |
| KITTI Flow 2015 | Sparse LiDAR/CAD GT (`Fl-all`, `Fl-noc`, `Fl-occ`, `Fl-bg`, `Fl-fg`) | `PENDING (not yet executed)` |
| Hybrid DIS + CNN Ablations (`v0`–`v6`) | FlyingChairs official val split (`640` pairs) | `PENDING (not yet executed)` |

---

## Metrics & Fairness Protocol

- **Accuracy:** AEPE (px), Barron/Baker AAE (deg, `+1` temporal component), KITTI `Fl-all` (`EPE > 3.0 px` AND `EPE / ||gt|| > 0.05`), Sintel `noc`/`occ`, speed regimes (`s0–10`, `s10–40`, `s40+`), boundary proximity (`d0–10`), KITTI `bg`/`fg`.
- **Timing:** Discarded warm-up runs; separate `core_time_ms` (`torch.cuda.Event` on GPU) and `end_to_end_ms` (including preprocessing, transfers, and **full DIS prepass for Hybrid**). CPU vs. GPU devices are explicitly labeled in every table and plot.
- **Statistics:** Per-pair CSV logs, mean ± std, median/IQR, paired bootstrap 95% CIs, and two-sided Wilcoxon signed-rank tests.
- **Reproducibility:** Global seeding, strict sequence-level Sintel splits, SHA-256 weight checks, and `run_manifest.json` per run.
- **Data/Weight Separation:** `.gitignore` blocks all datasets, `.flo`/`.png`/`.ppm` binaries, `.pth`/`.pt`/`.pytorch` checkpoints, caches, and raw outputs.

---

## Repository Layout

- `src/flowbench/` — modular package (`io`, `data`, `ops`, `methods/{classical,deep,hybrid}`, `evaluation`, `training`, `visualization`, `config`, `reproducibility`, `device`, `cli`)
- `configs/` — YAML experiment, dataset, method, training, ablation, and benchmark specifications
- `scripts/` — thin CLI entry points (`verify_env.py`, `cache_dis_flows.py`, `train_hybrid.py`, `run_ablations.py`, `run_benchmark.py`, `generate_report_assets.py`)
- `notebooks/` — thin Colab T4 orchestration notebooks
- `tests/` — analytical unit tests covering I/O, warping/transforms, metrics, pure-PyTorch correlation, Hybrid zero-init identity, datasets, and plotting
