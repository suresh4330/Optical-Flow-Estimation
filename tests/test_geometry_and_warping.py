"""Unit tests for warping, padding, flow resizing, FB consistency, and transforms."""

from __future__ import annotations

import random

import numpy as np
import torch

from flowbench.data.synthetic import make_analytical_pair
from flowbench.data.transforms import FlowTrainTransform, PairedTransformConfig
from flowbench.ops.geometry import (
    compute_fb_consistency_torch,
    pad_to_multiple,
    resize_flow_np,
    resize_flow_torch,
    unpad_tensor,
)
from flowbench.ops.warping import backward_warp_np, backward_warp_torch


def test_backward_warp_recovers_pure_translation() -> None:
    img1, img2, flow_gt, valid = make_analytical_pair(
        64, 80, pattern="translation", shift_xy=(3.0, -2.0), seed=1
    )
    warped_np, in_bounds_np = backward_warp_np(img2, flow_gt)
    inner = valid & in_bounds_np
    # Zero error expected on integer-pixel translation away from borders.
    diff = np.abs(img1[inner].astype(np.float32) - warped_np[inner].astype(np.float32))
    assert float(diff.mean()) < 1e-3

    # Verify PyTorch parity
    t_img2 = torch.from_numpy(img2.transpose(2, 0, 1)).float().unsqueeze(0)
    t_flow = torch.from_numpy(flow_gt.transpose(2, 0, 1)).float().unsqueeze(0)
    warped_t, in_bounds_t = backward_warp_torch(t_img2, t_flow)
    warped_t_np = warped_t[0].numpy().transpose(1, 2, 0)
    np.testing.assert_allclose(
        warped_t_np[in_bounds_t[0, 0].numpy()],
        warped_np[in_bounds_t[0, 0].numpy()].astype(np.float32),
        atol=1e-3,
    )


def test_pad_unpad_roundtrip() -> None:
    x = torch.randn(1, 3, 37, 53)
    padded, spec = pad_to_multiple(x, 16)
    assert padded.shape[2] % 16 == 0 and padded.shape[3] % 16 == 0
    restored = unpad_tensor(padded, spec)
    assert torch.equal(x, restored)


def test_resize_flow_scales_magnitudes() -> None:
    flow_np = np.zeros((32, 64, 2), dtype=np.float32)
    flow_np[..., 0] = 4.0
    flow_np[..., 1] = -2.0
    resized_np = resize_flow_np(flow_np, (64, 128))
    np.testing.assert_allclose(resized_np[..., 0], 8.0, atol=1e-4)
    np.testing.assert_allclose(resized_np[..., 1], -4.0, atol=1e-4)

    flow_t = torch.from_numpy(flow_np.transpose(2, 0, 1)).unsqueeze(0)
    resized_t = resize_flow_torch(flow_t, (64, 128))
    np.testing.assert_allclose(resized_t[0, 0].numpy(), 8.0, atol=1e-4)
    np.testing.assert_allclose(resized_t[0, 1].numpy(), -4.0, atol=1e-4)


def test_fb_consistency_zero_for_exact_opposite_translation() -> None:
    fwd = torch.zeros(1, 2, 32, 32)
    fwd[:, 0] = 2.0
    bwd = -fwd
    fb_err, consistent = compute_fb_consistency_torch(fwd, bwd)
    inner = consistent[:, :, 4:-4, 4:-4]
    assert bool(inner.all())
    assert float(fb_err[:, :, 4:-4, 4:-4].max()) < 1e-4

    # Corrupt backward flow -> should mark inconsistent
    bad_bwd = fwd.clone()
    _, cons_bad = compute_fb_consistency_torch(fwd, bad_bwd)
    assert not bool(cons_bad[:, :, 4:-4, 4:-4].any())


def test_transform_flips_negate_flow_components() -> None:
    img1 = np.zeros((40, 50, 3), dtype=np.uint8)
    img2 = np.zeros((40, 50, 3), dtype=np.uint8)
    gt = np.zeros((40, 50, 2), dtype=np.float32)
    gt[..., 0] = 5.0
    gt[..., 1] = -3.0
    mask = np.ones((40, 50), dtype=bool)
    mask[0, 0] = False

    tfm = FlowTrainTransform(
        PairedTransformConfig(
            crop_size=(40, 50),
            hflip_prob=1.0,
            vflip_prob=1.0,
            scale_prob=0.0,
            color_jitter_prob=0.0,
        )
    )
    out = tfm(img1, img2, gt, mask, dis_fwd=gt, dis_bwd=-gt, rng=random.Random(0))
    assert out["flow_gt"] is not None and out["dis_fwd"] is not None and out["dis_bwd"] is not None
    assert out["valid_mask"] is not None
    np.testing.assert_allclose(out["flow_gt"][..., 0], -5.0)
    np.testing.assert_allclose(out["flow_gt"][..., 1], 3.0)
    np.testing.assert_allclose(out["dis_fwd"][..., 0], -5.0)
    np.testing.assert_allclose(out["dis_bwd"][..., 0], 5.0)
    assert not bool(out["valid_mask"][-1, -1])
