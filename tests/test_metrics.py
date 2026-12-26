"""Analytical correctness tests for AEPE, AAE, Fl-all, breakdowns, and stats."""

from __future__ import annotations

import math

import numpy as np

from flowbench.data.synthetic import make_analytical_pair
from flowbench.evaluation.metrics import (
    compute_aae,
    compute_aepe,
    compute_fl_outlier_rate,
    compute_kitti_breakdown,
    compute_sintel_breakdown,
)
from flowbench.evaluation.photometric import compute_warped_photometric_metrics
from flowbench.evaluation.stats import paired_bootstrap_ci, paired_wilcoxon_test


def test_exact_match_gives_zero_error() -> None:
    gt = np.full((16, 16, 2), 3.0, dtype=np.float32)
    mask = np.ones((16, 16), dtype=bool)
    assert compute_aepe(gt, gt, mask) == 0.0
    assert compute_aae(gt, gt, mask) == 0.0
    assert compute_fl_outlier_rate(gt, gt, mask) == 0.0


def test_known_aepe_aae_and_fl_outlier() -> None:
    gt = np.zeros((10, 10, 2), dtype=np.float32)
    pred = np.zeros((10, 10, 2), dtype=np.float32)
    pred[..., 0] = 3.0
    pred[..., 1] = 4.0  # EPE = 5.0 px exactly everywhere

    mask = np.ones((10, 10), dtype=bool)
    assert math.isclose(compute_aepe(pred, gt, mask), 5.0, abs_tol=1e-6)
    # cos(theta) = 1 / sqrt((25 + 1) * 1) = 1 / sqrt(26)
    expected_aae = math.degrees(math.acos(1.0 / math.sqrt(26.0)))
    assert math.isclose(compute_aae(pred, gt, mask), expected_aae, abs_tol=1e-5)
    # With zero GT magnitude and EPE=5.0 > 3.0 -> 100% outliers (no divide-by-zero error).
    assert math.isclose(compute_fl_outlier_rate(pred, gt, mask), 100.0, abs_tol=1e-6)

    # Large GT magnitude (200 px) with EPE=5.0 -> 5/200 = 0.025 < 0.05 -> 0% outliers!
    gt_large = np.zeros_like(gt)
    gt_large[..., 0] = 200.0
    pred_large = gt_large.copy()
    pred_large[..., 1] = 5.0
    assert math.isclose(compute_fl_outlier_rate(pred_large, gt_large, mask), 0.0, abs_tol=1e-6)


def test_empty_mask_returns_nan() -> None:
    gt = np.zeros((8, 8, 2), dtype=np.float32)
    empty = np.zeros((8, 8), dtype=bool)
    assert math.isnan(compute_aepe(gt, gt, empty))
    assert math.isnan(compute_aae(gt, gt, empty))
    assert math.isnan(compute_fl_outlier_rate(gt, gt, empty))


def test_sintel_and_kitti_breakdowns() -> None:
    gt = np.zeros((20, 30, 2), dtype=np.float32)
    gt[:, :10, 0] = 5.0    # s0-10
    gt[:, 10:20, 0] = 20.0 # s10-40
    gt[:, 20:, 0] = 50.0   # s40+
    pred = gt.copy()
    pred[:, 20:, 0] += 10.0  # error strictly in s40+
    valid = np.ones((20, 30), dtype=bool)
    occ = np.zeros((20, 30), dtype=bool)
    occ[:, 20:] = True

    sb = compute_sintel_breakdown(pred, gt, valid, occ_mask=occ)
    assert math.isclose(sb["epe_s0_10"], 0.0, abs_tol=1e-6)
    assert math.isclose(sb["epe_s10_40"], 0.0, abs_tol=1e-6)
    assert math.isclose(sb["epe_s40_plus"], 10.0, abs_tol=1e-6)
    assert math.isclose(sb["epe_noc"], 0.0, abs_tol=1e-6)
    assert math.isclose(sb["epe_occ"], 10.0, abs_tol=1e-6)

    kb = compute_kitti_breakdown(pred, gt, valid, valid_noc=~occ, fg_mask=occ)
    assert math.isclose(kb["fl_noc"], 0.0, abs_tol=1e-6)
    assert math.isclose(kb["fl_bg"], 0.0, abs_tol=1e-6)
    assert math.isclose(kb["fl_fg"], 100.0, abs_tol=1e-6)


def test_photometric_and_paired_stats() -> None:
    img1, img2, flow_gt, valid = make_analytical_pair(48, 64, shift_xy=(2.0, 1.0), seed=3)
    ph = compute_warped_photometric_metrics(img1, img2, flow_gt, valid)
    assert ph["warp_rmse"] < 0.01
    assert ph["warp_ssim"] > 0.99

    rng = np.random.default_rng(0)
    b = rng.uniform(1.0, 5.0, size=40)
    a = b - 0.5  # strictly better
    ci = paired_bootstrap_ci(a, b, n_bootstrap=1000, seed=42)
    assert ci["ci_high"] < 0.0
    wilc = paired_wilcoxon_test(a, b)
    assert wilc["p_value"] < 1e-4
