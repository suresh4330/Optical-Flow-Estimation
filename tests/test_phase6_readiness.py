"""Phase 6 readiness tests: FlyingChairs zip prep, resume, accuracy thresholds, and logging."""

from __future__ import annotations

import json
import math
import random
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from flowbench.config import resolve_paths
from flowbench.data.base import BaseFlowDataset, FlowSample
from flowbench.data.flying_chairs import FlyingChairsDataset
from flowbench.data.flying_chairs_prep import (
    inspect_flying_chairs_zip,
    prepare_flying_chairs_from_zip,
)
from flowbench.data.synthetic import make_analytical_pair
from flowbench.data.transforms import FlowTrainTransform, PairedTransformConfig
from flowbench.evaluation.metrics import compute_accuracy_thresholds
from flowbench.evaluation.runner import run_benchmark_suite
from flowbench.exceptions import DatasetFormatError
from flowbench.io.flow_io import write_flo
from flowbench.io.images import save_image_rgb
from flowbench.methods.hybrid.estimator import HybridDISCNNEstimator
from flowbench.training.trainer import train_hybrid_model
from flowbench.visualization.tables import generate_markdown_summary_table


class _MiniDataset(BaseFlowDataset):
    name = "mini_chairs"

    def __init__(self, split: str, n: int = 2) -> None:
        self.split = split
        self._items = [
            FlowSample(
                sample_id=f"{split}_{i:03d}",
                dataset=self.name,
                sequence="seq0",
                img1=pair[0],
                img2=pair[1],
                flow_gt=pair[2],
                valid_mask=pair[3],
            )
            for i in range(n)
            for pair in (make_analytical_pair(64, 64, shift_xy=(1.5 + 0.2 * i, -1.0), seed=i),)
        ]

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> FlowSample:
        return self._items[index]

    def manifest_summary(self) -> dict[str, object]:
        return {"name": self.name, "split": self.split, "num_samples": len(self._items)}


@pytest.mark.parametrize("prefix", ["FlyingChairs_release/data", "data"])
def test_flying_chairs_zip_prep_handles_layouts_and_split(tmp_path: Path, prefix: str) -> None:
    staging = tmp_path / "staging"
    img = np.zeros((8, 12, 3), dtype=np.uint8)
    flow = np.ones((8, 12, 2), dtype=np.float32)

    zip_path = tmp_path / "FlyingChairs.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for idx in ("00001", "00002", "00003"):
            p1 = save_image_rgb(staging / f"{idx}_img1.ppm", img)
            p2 = save_image_rgb(staging / f"{idx}_img2.ppm", img)
            pf = write_flo(staging / f"{idx}_flow.flo", flow)
            zf.write(p1, f"{prefix}/{p1.name}")
            zf.write(p2, f"{prefix}/{p2.name}")
            zf.write(pf, f"{prefix}/{pf.name}")

    info = inspect_flying_chairs_zip(zip_path)
    assert info["img1_count"] == 3 and info["img2_count"] == 3 and info["flow_count"] == 3
    assert info["has_split_file"] is False

    split_txt = tmp_path / "FlyingChairs_train_val.txt"
    split_txt.write_text("1\n1\n2\n", encoding="utf-8")
    out_dir = tmp_path / "extracted" / "FlyingChairs_release"
    rep = prepare_flying_chairs_from_zip(zip_path, out_dir, split_file_path=split_txt)
    assert rep["split"]["train_count"] == 2
    assert rep["split"]["val_count"] == 1

    ds_train = FlyingChairsDataset(out_dir / "data", split="train")
    ds_val = FlyingChairsDataset(out_dir / "data", split="val")
    assert len(ds_train) == 2 and len(ds_val) == 1
    assert ds_train.manifest_summary()["train_split_count"] == 2
    assert ds_val.manifest_summary()["val_split_count"] == 1

    # Invalid split label must raise DatasetFormatError
    bad_split = tmp_path / "bad_split.txt"
    bad_split.write_text("1\n3\n2\n", encoding="utf-8")
    with pytest.raises(DatasetFormatError, match="Unexpected split labels"):
        FlyingChairsDataset(out_dir / "data", split_file=bad_split, split="train")


def test_accuracy_thresholds_exact_and_empty_mask() -> None:
    gt = np.zeros((1, 4, 2), dtype=np.float32)
    pred = np.zeros((1, 4, 2), dtype=np.float32)
    pred[0, :, 0] = np.array([0.5, 2.0, 4.0, 6.0], dtype=np.float32)  # EPE = 0.5, 2, 4, 6
    valid = np.ones((1, 4), dtype=bool)
    acc = compute_accuracy_thresholds(pred, gt, valid)
    assert math.isclose(acc["acc_1px_pct"], 25.0)
    assert math.isclose(acc["acc_3px_pct"], 50.0)
    assert math.isclose(acc["acc_5px_pct"], 75.0)

    empty = np.zeros((1, 4), dtype=bool)
    acc_empty = compute_accuracy_thresholds(pred, gt, empty)
    assert all(math.isnan(v) for v in acc_empty.values())


def test_transform_uses_global_random_when_rng_omitted() -> None:
    img = np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
    gt = np.ones((64, 64, 2), dtype=np.float32)
    mask = np.ones((64, 64), dtype=bool)
    tfm = FlowTrainTransform(
        PairedTransformConfig(crop_size=(32, 32), hflip_prob=0.5, vflip_prob=0.5, scale_prob=0.0, color_jitter_prob=0.0),
        seed=42,
    )
    random.seed(1)
    out1 = tfm(img, img, gt, mask)
    random.seed(999)
    out2 = tfm(img, img, gt, mask)
    assert not np.array_equal(out1["img1"], out2["img1"])


def test_trainer_resume_and_hybrid_checkpoint_auto_config(tmp_path: Path) -> None:
    paths = resolve_paths(
        tmp_path,
        data_root=tmp_path / "data",
        weights_root=tmp_path / "weights",
        cache_root=tmp_path / "cache",
        results_root=tmp_path / "results",
        warn_onedrive=False,
    )
    run_out = tmp_path / "run"
    cfg = {
        "experiment_name": "resume_test",
        "seed": 42,
        "deterministic": True,
        "device": "cpu",
        "precision": "fp32",
        "dataset": {"use_dis_cache": False},
        "model": {
            "dis_preset": "ULTRAFAST",
            "base_channels": 8,
            "depth": 3,
            "padding_multiple": 16,
            "use_fb_consistency": False,
            "use_confidence_gate": True,
            "num_iterations": 1,
        },
        "loss": {"boundary_weight": 0.0, "smoothness_weight": 0.0},
        "augmentations": {"crop_size": [64, 64], "scale_prob": 0.0, "color_jitter_prob": 0.0},
        "training": {
            "epochs": 1,
            "batch_size": 2,
            "val_batch_size": 2,
            "num_workers": 0,
            "lr": 1e-3,
            "save_every_epochs": 1,
        },
    }
    train_hybrid_model(
        cfg,
        paths,
        datasets_cfg_path=tmp_path / "unused.yaml",
        project_root=tmp_path,
        output_dir=run_out,
        train_dataset_override=_MiniDataset("train", 2),
        val_dataset_override=_MiniDataset("val", 1),
    )
    last_pt = run_out / "last.pt"
    ckpt = torch.load(last_pt, map_location="cpu", weights_only=False)
    assert "early_stop_state" in ckpt and "rng_states" in ckpt
    ckpt["early_stop_state"]["bad_epochs"] = 3
    torch.save(ckpt, last_pt)

    # Resume to epoch 2
    cfg["training"]["epochs"] = 2
    cfg["training"]["resume_from"] = str(last_pt)
    train_hybrid_model(
        cfg,
        paths,
        datasets_cfg_path=tmp_path / "unused.yaml",
        project_root=tmp_path,
        output_dir=run_out,
        train_dataset_override=_MiniDataset("train", 2),
        val_dataset_override=_MiniDataset("val", 1),
    )
    log_df = pd.read_csv(run_out / "training_log.csv")
    assert len(log_df) == 2
    assert list(log_df["epoch"]) == [1, 2]
    for col in ("val_aae_deg", "val_fl_all", "val_acc_1px_pct", "val_acc_3px_pct", "val_acc_5px_pct", "epoch_time_s"):
        assert col in log_df.columns

    # Intentionally pass mismatched defaults -> auto-sync from checkpoint config must succeed!
    est = HybridDISCNNEstimator(
        params={
            "dis_preset": "MEDIUM",
            "base_channels": 32,
            "depth": 4,
            "use_fb_consistency": True,
            "checkpoint_filename": str(run_out / "best.pt"),
        },
        device=torch.device("cpu"),
    )
    est.prepare()
    assert est.dis_preset == "ULTRAFAST"
    assert est.refiner_cfg.base_channels == 8
    assert est.refiner_cfg.depth == 3
    assert est.refiner_cfg.use_fb_consistency is False
    assert est.metadata.checkpoint_sha256 is not None


def test_benchmark_runner_logs_all_required_metrics_and_manifest(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_root = tmp_path / "datasets"
    sintel_root = data_root / "MPI-Sintel-complete" / "training"
    img1, img2, flow_gt, _ = make_analytical_pair(64, 96, shift_xy=(2.0, -1.0), seed=5)
    save_image_rgb(sintel_root / "clean" / "seq_a" / "frame_0001.png", img1)
    save_image_rgb(sintel_root / "clean" / "seq_a" / "frame_0002.png", img2)
    write_flo(sintel_root / "flow" / "seq_a" / "frame_0001.flo", flow_gt)

    paths = resolve_paths(
        tmp_path,
        data_root=data_root,
        weights_root=tmp_path / "weights",
        cache_root=tmp_path / "cache",
        results_root=tmp_path / "results",
        warn_onedrive=False,
    )
    out_dir = run_benchmark_suite(
        project_root / "configs" / "benchmark_full.yaml",
        project_root / "configs" / "datasets.yaml",
        paths,
        project_root=project_root,
        run_id="unit_bench",
        only_datasets=["sintel_clean"],
        only_methods=["dis_ultrafast", "farneback_default"],
    )
    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["extra"]["status"] == "completed"

    df = pd.read_csv(out_dir / "per_pair_metrics.csv")
    for col in (
        "aepe",
        "aae_deg",
        "fl_all",
        "acc_1px_pct",
        "acc_3px_pct",
        "acc_5px_pct",
        "fps_core",
        "fps_e2e",
        "total_params",
        "trainable_params",
    ):
        assert col in df.columns

    summaries = json.loads((out_dir / "summary_metrics.json").read_text(encoding="utf-8"))["summaries"]
    assert len(summaries) == 2
    assert "rss_delta_mb" in summaries[0]
    md = generate_markdown_summary_table(summaries, "sintel_clean")
    assert "Acc<1px (%)" in md and "Core FPS (med)" in md and "RSS Δ (MiB)" in md
