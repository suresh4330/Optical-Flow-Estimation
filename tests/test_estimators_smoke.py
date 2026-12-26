"""CPU smoke tests verifying unified estimator contracts across all method families."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from flowbench.data.synthetic import make_analytical_pair
from flowbench.exceptions import CheckpointMismatchError
from flowbench.methods.classical.dis import DISEstimator
from flowbench.methods.classical.farneback import FarnebackEstimator
from flowbench.methods.deep.pwc_net import PWCNetEstimator
from flowbench.methods.deep.raft import RAFTEstimator
from flowbench.methods.hybrid.estimator import HybridDISCNNEstimator


def test_farneback_and_dis_smoke_on_translation() -> None:
    img1, img2, flow_gt, valid = make_analytical_pair(
        96, 128, pattern="translation", shift_xy=(2.0, -1.0), seed=10
    )
    for est in (
        FarnebackEstimator({"levels": 3, "winsize": 15, "iterations": 3, "poly_n": 5, "poly_sigma": 1.2}),
        DISEstimator({"preset": "ULTRAFAST"}),
        DISEstimator({"preset": "FAST"}),
        DISEstimator({"preset": "MEDIUM"}),
    ):
        pred = est.predict(img1, img2)
        assert pred.flow.shape == (96, 128, 2)
        assert pred.flow.dtype == np.float32
        assert np.isfinite(pred.flow).all()
        assert pred.end_to_end_ms >= pred.core_time_ms >= 0.0
        # Sanity check that classical methods recover the direction of clean translation.
        err = np.linalg.norm(pred.flow[valid] - flow_gt[valid], axis=-1).mean()
        assert float(err) < 1.5


def test_pwc_net_fails_loudly_without_weights() -> None:
    est = PWCNetEstimator(
        params={"weights_filename": "missing.pytorch", "allow_random_init": False, "allow_download": False},
        device=torch.device("cpu"),
    )
    with pytest.raises(CheckpointMismatchError):
        est.prepare()


def test_raft_small_cpu_smoke_without_download() -> None:
    img1, img2, _, _ = make_analytical_pair(128, 128, shift_xy=(1.0, 0.0), seed=2)
    est = RAFTEstimator(
        params={"variant": "raft_small", "weights_name": None, "num_flow_updates": 2, "allow_download": False},
        device=torch.device("cpu"),
    )
    pred = est.predict(img1, img2)
    assert pred.flow.shape == (128, 128, 2)
    assert pred.flow.dtype == np.float32
    assert np.isfinite(pred.flow).all()

    # Verify small input (< 128) is safely padded and cropped back to exact input size.
    small1, small2, _, _ = make_analytical_pair(64, 80, shift_xy=(1.0, 0.0), seed=2)
    pred_small = est.predict(small1, small2)
    assert pred_small.flow.shape == (64, 80, 2)
    assert np.isfinite(pred_small.flow).all()


def test_hybrid_estimator_fails_without_checkpoint_unless_explicit() -> None:
    est_strict = HybridDISCNNEstimator(
        params={"checkpoint_filename": None, "allow_random_init": False},
        device=torch.device("cpu"),
    )
    with pytest.raises(CheckpointMismatchError):
        est_strict.prepare()

    img1, img2, _, _ = make_analytical_pair(64, 64, shift_xy=(2.0, 0.0), seed=4)
    est_test = HybridDISCNNEstimator(
        params={"dis_preset": "FAST", "base_channels": 16, "depth": 3, "allow_random_init": True},
        device=torch.device("cpu"),
    )
    pred = est_test.predict(img1, img2)
    assert pred.flow.shape == (64, 64, 2)
    assert pred.confidence is not None and pred.confidence.shape == (64, 64)
    assert "dis_fwd_ms" in pred.aux and "cnn_core_ms" in pred.aux
