"""Unit tests for Hybrid DIS + CNN architecture, loss functions, and training loop."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from flowbench.config import resolve_paths
from flowbench.data.base import BaseFlowDataset, FlowSample
from flowbench.data.synthetic import make_analytical_pair
from flowbench.methods.hybrid.losses import HybridFlowLoss, HybridLossConfig
from flowbench.methods.hybrid.refiner_arch import HybridDISRefiner, HybridRefinerConfig
from flowbench.training.trainer import train_hybrid_model


class _TinyFixtureDataset(BaseFlowDataset):
    """In-memory synthetic fixture strictly for testing training/resume mechanics."""

    name = "tiny_fixture"

    def __init__(self, split: str, count: int = 2) -> None:
        self.split = split
        self._items: list[FlowSample] = []
        for idx in range(count):
            img1, img2, gt, valid = make_analytical_pair(
                64, 64, shift_xy=(1.5 + 0.25 * idx, -1.0), seed=idx
            )
            self._items.append(
                FlowSample(
                    sample_id=f"{split}_{idx:03d}",
                    dataset=self.name,
                    sequence="seq0",
                    img1=img1,
                    img2=img2,
                    flow_gt=gt,
                    valid_mask=valid,
                )
            )

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> FlowSample:
        return self._items[index]

    def manifest_summary(self) -> dict[str, object]:
        return {"name": self.name, "split": self.split, "num_samples": len(self._items)}


@pytest.mark.parametrize("use_gate", [False, True])
def test_zero_init_identity_equals_exact_dis_flow(use_gate: bool) -> None:
    cfg = HybridRefinerConfig(
        base_channels=16,
        depth=3,
        use_confidence_gate=use_gate,
        use_uncertainty_head=True,
        num_iterations=2,
    )
    model = HybridDISRefiner(cfg).eval()
    img1 = torch.rand(1, 3, 50, 62)  # Intentionally non-multiple of 16
    img2 = torch.rand(1, 3, 50, 62)
    dis_fwd = torch.randn(1, 2, 50, 62) * 3.0
    dis_bwd = -dis_fwd

    with torch.inference_mode():
        out = model(img1, img2, dis_fwd, dis_bwd)

    assert len(out.flows_per_iter) == 2
    assert out.flow.shape == dis_fwd.shape
    torch.testing.assert_close(out.flow, dis_fwd, atol=1e-6, rtol=1e-6)
    if use_gate:
        assert out.confidence_gate is not None
        assert bool((out.confidence_gate > 0.0).all() and (out.confidence_gate < 1.0).all())
    assert out.log_var is not None
    assert bool((out.log_var >= -6.0).all() and (out.log_var <= 6.0).all())


def test_loss_and_gradient_flow_all_components() -> None:
    cfg = HybridRefinerConfig(
        base_channels=16,
        depth=3,
        use_confidence_gate=True,
        use_uncertainty_head=True,
        num_iterations=2,
    )
    model = HybridDISRefiner(cfg)
    criterion = HybridFlowLoss(
        HybridLossConfig(
            boundary_weight=2.0,
            smoothness_weight=0.02,
            uncertainty_weight=0.05,
            aux_weights=[0.5, 1.0],
        )
    )
    img1 = torch.rand(2, 3, 48, 48)
    img2 = torch.rand(2, 3, 48, 48)
    dis_fwd = torch.randn(2, 2, 48, 48)
    dis_bwd = -dis_fwd
    gt = dis_fwd + torch.randn(2, 2, 48, 48) * 0.5
    valid = torch.ones(2, 1, 48, 48, dtype=torch.bool)

    out = model(img1, img2, dis_fwd, dis_bwd)
    loss, breakdown = criterion(out, img1, gt, valid)
    assert torch.isfinite(loss)
    assert breakdown["loss_flow"] > 0.0
    loss.backward()
    assert model.delta_head.weight.grad is not None
    assert float(model.delta_head.weight.grad.abs().sum()) > 0.0


def test_trainer_runs_and_saves_checkpoints_and_manifest(tmp_path: Path) -> None:
    paths = resolve_paths(
        tmp_path,
        data_root=tmp_path / "data",
        weights_root=tmp_path / "weights",
        cache_root=tmp_path / "cache",
        results_root=tmp_path / "results",
        warn_onedrive=False,
    )
    cfg = {
        "experiment_name": "unit_test_run",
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
            "use_fb_consistency": True,
            "use_confidence_gate": True,
            "num_iterations": 1,
        },
        "loss": {"boundary_weight": 1.0, "smoothness_weight": 0.01},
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
    run_dir = train_hybrid_model(
        cfg,
        paths,
        datasets_cfg_path=tmp_path / "unused.yaml",
        project_root=tmp_path,
        output_dir=tmp_path / "out",
        train_dataset_override=_TinyFixtureDataset("train", count=2),
        val_dataset_override=_TinyFixtureDataset("val", count=1),
    )
    assert (run_dir / "best.pt").is_file()
    assert (run_dir / "last.pt").is_file()
    assert (run_dir / "training_log.csv").is_file()
    assert (run_dir / "run_manifest.json").is_file()
    assert np.isfinite(float((run_dir / "training_log.csv").read_text().splitlines()[1].split(",")[2]))
