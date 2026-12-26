"""Tests for automated Colab benchmark pipeline, Sintel/KITTI prep, CSV reports, and notebooks."""

from __future__ import annotations

import ast
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from flowbench.cli import generate_report_for_run
from flowbench.colab_pipeline import run_colab_benchmark_pipeline
from flowbench.config import load_yaml
from flowbench.data.dataset_prep import (
    is_kitti_extracted,
    is_sintel_extracted,
    prepare_kitti_from_zip,
    prepare_sintel_from_zip,
)
from flowbench.data.synthetic import make_analytical_pair
from flowbench.device import diagnose_cuda_environment, format_cuda_diagnosis
from flowbench.exceptions import CheckpointMismatchError, DatasetFormatError, DeviceUnavailableError
from flowbench.io.flow_io import write_flo, write_kitti_flow_png
from flowbench.io.images import save_image_rgb
from flowbench.methods.hybrid.estimator import audit_hybrid_checkpoint
from flowbench.methods.hybrid.refiner_arch import HybridDISRefiner, HybridRefinerConfig
from flowbench.reproducibility import compute_sha256

ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_pilot_checkpoint(path: Path) -> Path:
    cfg = {
        "experiment_name": "pilot_2048",
        "model": {
            "dis_preset": "ULTRAFAST",
            "base_channels": 8,
            "depth": 3,
            "padding_multiple": 16,
            "use_fb_consistency": False,
            "use_confidence_gate": True,
            "num_iterations": 1,
        },
    }
    model = HybridDISRefiner(HybridRefinerConfig.from_dict(cfg["model"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": 3,
            "best_val_aepe": 3.5487,
            "config": cfg,
            "model_state_dict": model.state_dict(),
        },
        path,
    )
    return path


def _strip_magics(src: str) -> str:
    lines: list[str] = []
    skip_cont = False
    for ln in src.splitlines():
        stripped = ln.lstrip()
        if skip_cont:
            lines.append("pass")
            skip_cont = ln.rstrip().endswith("\\")
            continue
        if stripped.startswith(("!", "%")):
            lines.append("pass")
            skip_cont = ln.rstrip().endswith("\\")
        else:
            lines.append(ln)
    return "\n".join(lines)


def test_notebooks_valid_json_and_python_ast() -> None:
    for rel in (
        "notebooks/01_colab_train_hybrid_dis_cnn.ipynb",
        "notebooks/02_colab_benchmark_suite.ipynb",
    ):
        nb_path = ROOT / rel
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 2
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                ast.parse(_strip_magics(src), filename=f"{rel}#cell{idx}")

    nb02_text = (ROOT / "notebooks/02_colab_benchmark_suite.ipynb").read_text(encoding="utf-8")
    assert "run_colab_benchmark.py" in nb02_text
    assert "benchmark_sintel_kitti_pilot.yaml" in nb02_text
    assert "--skip-crc" in nb02_text
    assert "st_mtime" in nb02_text


def test_sintel_kitti_pilot_config_honest_labels_and_opt_out() -> None:
    cfg = load_yaml(ROOT / "configs/benchmark_sintel_kitti_pilot.yaml")
    ds_names = [d["name"] for d in cfg["datasets"]]
    assert ds_names == ["sintel_clean", "sintel_final", "kitti_2015"]
    by_label = {m["label"]: m for m in cfg["methods"]}
    assert "hybrid_pilot_2048" in by_label
    assert "2,048" in by_label["hybrid_pilot_2048"]["overrides"]["trained_on"]
    assert by_label["hybrid_pilot_2048"]["overrides"]["allow_random_init"] is False
    assert by_label["pwc_net"]["overrides"]["allow_download"] is False
    assert by_label["pwc_net"]["overrides"]["allow_random_init"] is False


def test_audit_hybrid_checkpoint_read_only_and_corrupt_guard(tmp_path: Path) -> None:
    ckpt = _make_synthetic_pilot_checkpoint(tmp_path / "weights/hybrid_runs/pilot_2048/best.pt")
    sha_before = compute_sha256(ckpt)
    info = audit_hybrid_checkpoint("hybrid_runs/pilot_2048/best.pt", weights_root=tmp_path / "weights")
    assert info["strict_load_ok"] is True
    assert info["epoch"] == 3
    assert info["dis_preset"] == "ULTRAFAST"
    assert info["experiment_name"] == "pilot_2048"
    assert info["sha256"] == sha_before
    assert compute_sha256(ckpt) == sha_before

    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes(b"NOT_A_VALID_TORCH_FILE")
    with pytest.raises(CheckpointMismatchError, match="Failed to read Hybrid DIS\\+CNN checkpoint"):
        audit_hybrid_checkpoint(corrupt)


def test_sintel_and_kitti_zip_prep_and_path_traversal_guard(tmp_path: Path) -> None:
    staging = tmp_path / "stage"
    img1, img2, flow_gt, _ = make_analytical_pair(32, 48, shift_xy=(1.5, -0.5), seed=3)

    # Sintel ZIP includes training/ + unlabeled test/ (test/ must be skipped).
    sintel_zip = tmp_path / "MPI-Sintel-complete.zip"
    with zipfile.ZipFile(sintel_zip, "w") as zf:
        c1 = save_image_rgb(staging / "s_clean_1.png", img1)
        c2 = save_image_rgb(staging / "s_clean_2.png", img2)
        f1 = save_image_rgb(staging / "s_final_1.png", img1)
        f2 = save_image_rgb(staging / "s_final_2.png", img2)
        fl = write_flo(staging / "frame_0001.flo", flow_gt)
        zf.write(c1, "training/clean/seq_a/frame_0001.png")
        zf.write(c2, "training/clean/seq_a/frame_0002.png")
        zf.write(f1, "training/final/seq_a/frame_0001.png")
        zf.write(f2, "training/final/seq_a/frame_0002.png")
        zf.write(fl, "training/flow/seq_a/frame_0001.flo")
        zf.write(c1, "test/clean/seq_t/frame_0001.png")

    sintel_out = tmp_path / "datasets/MPI-Sintel-complete"
    rep_s = prepare_sintel_from_zip(sintel_zip, sintel_out, min_pairs=1)
    assert rep_s["verification"]["ready"] is True
    assert not (sintel_out / "test").exists()
    assert is_sintel_extracted(sintel_out, min_pairs=1)["flow_count"] == 1

    # KITTI ZIP includes training/ + testing/ (testing/ must be skipped).
    kitti_zip = tmp_path / "data_scene_flow.zip"
    with zipfile.ZipFile(kitti_zip, "w") as zf:
        k1 = save_image_rgb(staging / "000000_10.png", img1)
        k2 = save_image_rgb(staging / "000000_11.png", img2)
        kf = write_kitti_flow_png(staging / "000000_10_flow.png", flow_gt, np.ones((32, 48), dtype=bool))
        zf.write(k1, "training/image_2/000000_10.png")
        zf.write(k2, "training/image_2/000000_11.png")
        zf.write(kf, "training/flow_occ/000000_10.png")
        zf.write(k1, "testing/image_2/000000_10.png")

    kitti_out = tmp_path / "datasets/KITTI_2015"
    rep_k = prepare_kitti_from_zip(kitti_zip, kitti_out, min_pairs=1)
    assert rep_k["verification"]["ready"] is True
    assert not (kitti_out / "testing").exists()
    assert is_kitti_extracted(kitti_out, min_pairs=1)["flow_occ_count"] == 1

    # Path traversal member MUST be rejected cleanly.
    bad_zip = tmp_path / "traversal.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("training/flow/../../evil.flo", b"bad")
    with pytest.raises(DatasetFormatError, match="Unsafe ZIP member"):
        prepare_sintel_from_zip(bad_zip, tmp_path / "evil_out", min_pairs=1)


def test_colab_pipeline_end_to_end_synthetic_preserves_weights_and_exports_clean_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "datasets"
    weights_root = tmp_path / "weights"
    cache_root = tmp_path / "cache"
    results_root = tmp_path / "results"

    # Synthetic FlyingChairs (130 val pairs -> 2 held-out at indices 128..129; max_samples=2 keeps test fast).
    fc_data = data_root / "FlyingChairs_release" / "data"
    fc_split = data_root / "FlyingChairs_release" / "FlyingChairs_train_val.txt"
    img1, img2, flow_gt, _ = make_analytical_pair(48, 64, shift_xy=(2.0, -1.0), seed=7)
    labels = []
    for i in range(1, 131):
        sid = f"{i:05d}"
        save_image_rgb(fc_data / f"{sid}_img1.ppm", img1)
        save_image_rgb(fc_data / f"{sid}_img2.ppm", img2)
        write_flo(fc_data / f"{sid}_flow.flo", flow_gt)
        labels.append("2")
    fc_split.write_text("\n".join(labels) + "\n", encoding="utf-8")

    # Synthetic Sintel clean+final (1 pair each)
    sintel_root = data_root / "MPI-Sintel-complete" / "training"
    save_image_rgb(sintel_root / "clean/seq_a/frame_0001.png", img1)
    save_image_rgb(sintel_root / "clean/seq_a/frame_0002.png", img2)
    save_image_rgb(sintel_root / "final/seq_a/frame_0001.png", img1)
    save_image_rgb(sintel_root / "final/seq_a/frame_0002.png", img2)
    write_flo(sintel_root / "flow/seq_a/frame_0001.flo", flow_gt)

    # Synthetic KITTI (1 pair)
    kitti_root = data_root / "KITTI_2015" / "training"
    save_image_rgb(kitti_root / "image_2/000000_10.png", img1)
    save_image_rgb(kitti_root / "image_2/000000_11.png", img2)
    write_kitti_flow_png(kitti_root / "flow_occ/000000_10.png", flow_gt, np.ones((48, 64), dtype=bool))

    pilot_ckpt = _make_synthetic_pilot_checkpoint(weights_root / "hybrid_runs/pilot_2048/best.pt")
    pilot_sha_before = compute_sha256(pilot_ckpt)
    (pilot_ckpt.parent / "training_log.csv").write_text(
        "epoch,lr,train_loss_total,val_loss,val_aepe,val_dis_aepe\n1,0.001,1.0,1.0,3.8,4.1\n2,0.0005,0.8,0.9,3.5,4.1\n",
        encoding="utf-8",
    )

    # Bypass full-dataset count checks (130 < 22872, 1 < 1041, 1 < 200) strictly for this unit test.
    monkeypatch.setattr(
        "flowbench.colab_pipeline.is_flying_chairs_extracted",
        lambda d, **kw: {"ready": True, "output_dir": str(d)},
    )
    monkeypatch.setattr(
        "flowbench.colab_pipeline.ensure_sintel_ready",
        lambda d, **kw: {"ready": True, "action": "already_extracted"},
    )
    monkeypatch.setattr(
        "flowbench.colab_pipeline.ensure_kitti_ready",
        lambda d, **kw: {"ready": True, "action": "already_extracted"},
    )

    def _forbid_download(*args, **kwargs):
        raise AssertionError("PWC-Net MUST NEVER attempt download when allow_download=false!")

    monkeypatch.setattr("flowbench.methods.deep.weights.download_with_resume", _forbid_download)

    out = run_colab_benchmark_pipeline(
        project_root=ROOT,
        data_root=data_root,
        weights_root=weights_root,
        cache_root=cache_root,
        results_root=results_root,
        hybrid_checkpoint="hybrid_runs/pilot_2048/best.pt",
        allow_download_for_raft=True,
        allow_cpu=True,
        max_samples=2,
        only_methods=["dis_medium", "hybrid_pilot_2048", "pwc_net"],
    )

    # Existing checkpoint MUST remain byte-identical.
    assert compute_sha256(pilot_ckpt) == pilot_sha_before
    # PWC-Net missing -> honest completed_with_skips status.
    assert out["overall_status"] == "completed_with_skips"
    assert len(out["run_dirs"]) == 2
    assert out["pwc_net_weights"]["found"] is False

    # Verify CSV/MD/LaTeX/JSON/failure-case/qualitative outputs for BOTH runs.
    for rdir_str in out["run_dirs"]:
        rdir = Path(rdir_str)
        assert (rdir / "report_assets/report_index.json").is_file()
        assert list((rdir / "report_assets/tables").glob("*_summary.csv"))
        assert list((rdir / "report_assets/tables").glob("*_paired_stats.csv"))
        assert list((rdir / "report_assets/tables").glob("*_summary.md"))
        assert list((rdir / "report_assets/tables").glob("*_summary.tex"))
        assert list((rdir / "report_assets/figures").glob("*_pareto.png"))
        assert list((rdir / "report_assets/figures").glob("*_breakdown.png"))
        assert (rdir / "report_assets/figures/hybrid_training_curves.png").is_file()
        assert list((rdir / "report_assets/figures/qualitative").rglob("delta_*.png"))

    # Verify leading zeros preserved in FlyingChairs and KITTI failure-case CSVs
    fc_run = [Path(p) for p in out["run_dirs"] if "flying_chairs_val512_heldout" in p][0]
    fc_fail = pd.read_csv(
        fc_run / "report_assets/tables/flying_chairs_failure_cases.csv",
        dtype={"sample_id": str},
    )
    assert all(len(sid) == 5 for sid in fc_fail["sample_id"].tolist())

    # Verify cross-dataset run used honest hybrid_pilot_2048 label & zero-shot flag.
    cross_run = [Path(p) for p in out["run_dirs"] if "sintel_kitti_pilot_2048" in p][0]
    cross_df = pd.read_csv(cross_run / "per_pair_metrics.csv")
    hyb_rows = cross_df[cross_df["method"] == "hybrid_pilot_2048"]
    assert not hyb_rows.empty
    assert bool(hyb_rows["is_zero_shot"].all()) is True

    # Verify export bundle zip is strictly commit-safe (zero .pt/.pth/.pytorch/.ppm/.flo files).
    bundle_zip = Path(out["export_bundle"]["bundle_zip"])
    assert bundle_zip.is_file()
    with zipfile.ZipFile(bundle_zip, "r") as zf:
        names = zf.namelist()
    assert any(n.endswith("EXPORT_SUMMARY.json") for n in names)
    assert any(n.endswith("flying_chairs_summary.csv") for n in names)
    assert not any(n.endswith((".pt", ".pth", ".pytorch", ".ppm", ".flo")) for n in names)

    # Also verify direct generate_report_for_run handles empty/all-skipped runs cleanly.
    empty_run = tmp_path / "empty_run"
    empty_run.mkdir()
    (empty_run / "summary_metrics.json").write_text(
        json.dumps({"status": "incomplete_no_results", "summaries": [], "skipped": []}),
        encoding="utf-8",
    )
    empty_idx = generate_report_for_run(empty_run)
    assert empty_idx["status"] == "incomplete_no_results"
    assert (empty_run / "report_assets/report_index.json").is_file()


def test_diagnose_cuda_environment_classifications(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    # 1. No GPU attached (nvidia-smi missing) + CPU-only PyTorch wheel (Colab CPU VM signature!)
    # MUST classify as no_gpu_attached_or_runtime_not_reconnected, NOT mislabel as pip wheel error.
    monkeypatch.setattr("flowbench.device.torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("flowbench.device.torch.version", types.SimpleNamespace(cuda=None))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr("flowbench.device.shutil.which", lambda _: None)
    d_cpu_vm = diagnose_cuda_environment()
    assert d_cpu_vm["diagnosis"] == "no_gpu_attached_or_runtime_not_reconnected"
    assert d_cpu_vm["cuda_available"] is False
    assert "Disconnect and delete runtime" in d_cpu_vm["recovery"]
    assert "do NOT pip-install a random PyTorch build" in d_cpu_vm["recovery"]

    # 2. GPU attached (nvidia-smi OK) + CPU-only PyTorch wheel -> true cpu_only_pytorch_build
    monkeypatch.setattr("flowbench.device.shutil.which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(
        "flowbench.device.subprocess.run",
        lambda *a, **kw: types.SimpleNamespace(returncode=0, stdout="Tesla T4, 15360 MiB, 535.104.05\n", stderr=""),
    )
    d_cpu = diagnose_cuda_environment()
    assert d_cpu["diagnosis"] == "cpu_only_pytorch_build"
    assert "CPU-only PyTorch" in format_cuda_diagnosis(d_cpu)

    # 3. GPU attached + CUDA_VISIBLE_DEVICES masking GPU
    monkeypatch.setattr("flowbench.device.torch.version", types.SimpleNamespace(cuda="12.1"))
    monkeypatch.setattr("flowbench.device.torch.cuda.init", lambda: None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    d_mask = diagnose_cuda_environment()
    assert d_mask["diagnosis"] == "cuda_visible_devices_masked"

    # 4. Runtime not reconnected / nvidia-smi missing even with CUDA PyTorch
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr("flowbench.device.shutil.which", lambda _: None)
    d_nogpu = diagnose_cuda_environment()
    assert d_nogpu["diagnosis"] == "no_gpu_attached_or_runtime_not_reconnected"

    # 5. nvidia-smi succeeds but torch.cuda.init fails
    monkeypatch.setattr("flowbench.device.shutil.which", lambda _: "/usr/bin/nvidia-smi")

    def _fail_init() -> None:
        raise RuntimeError("Found no NVIDIA driver mismatch")

    monkeypatch.setattr("flowbench.device.torch.cuda.init", _fail_init)
    d_err = diagnose_cuda_environment()
    assert d_err["diagnosis"] == "cuda_driver_or_init_error"
    assert "driver mismatch" in str(d_err["cuda_init_error"])

    # 6. Healthy CUDA T4 (with verify_tensor_op=True failure guard)
    monkeypatch.setattr("flowbench.device.torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("flowbench.device.torch.cuda.device_count", lambda: 1)
    monkeypatch.setattr(
        "flowbench.device.torch.cuda.get_device_properties",
        lambda _: types.SimpleNamespace(name="Tesla T4", total_memory=15_835_660_288),
    )
    d_ok = diagnose_cuda_environment()
    assert d_ok["diagnosis"] == "cuda_ready"
    assert d_ok["cuda_available"] is True
    assert d_ok["gpu_name"] == "Tesla T4"
    assert d_ok["device_count"] == 1

    def _fail_cuda_op(*a, **kw):
        raise RuntimeError("CUDA kernel image invalid")

    monkeypatch.setattr("flowbench.device.torch.zeros", _fail_cuda_op)
    d_op_fail = diagnose_cuda_environment(verify_tensor_op=True)
    assert d_op_fail["diagnosis"] == "cuda_driver_or_init_error"
    assert d_op_fail["cuda_available"] is False
    assert d_op_fail["cuda_op_ok"] is False


def test_colab_pipeline_raises_diagnostic_device_unavailable_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "flowbench.colab_pipeline.diagnose_cuda_environment",
        lambda **kw: {
            "diagnosis": "no_gpu_attached_or_runtime_not_reconnected",
            "cuda_available": False,
            "device_count": 0,
            "gpu_name": None,
            "gpu_total_vram_gb": None,
            "python_executable": "python",
            "torch_version": "2.4.0+cu121",
            "torch_cuda_version": "12.1",
            "cuda_visible_devices": None,
            "cuda_init_error": "RuntimeError: no CUDA-capable device",
            "nvidia_smi_found": False,
            "nvidia_smi_ok": False,
            "nvidia_smi_output": None,
            "recovery": "Reconnect runtime with T4 GPU.",
        },
    )
    with pytest.raises(DeviceUnavailableError, match="no_gpu_attached_or_runtime_not_reconnected"):
        run_colab_benchmark_pipeline(
            project_root=ROOT,
            data_root=tmp_path / "data",
            weights_root=tmp_path / "weights",
            cache_root=tmp_path / "cache",
            results_root=tmp_path / "results",
            allow_cpu=False,
        )

