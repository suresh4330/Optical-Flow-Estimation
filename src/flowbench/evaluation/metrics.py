"""Mathematically exact optical flow benchmark metrics with mask safety."""

from __future__ import annotations

import logging
import math

import numpy as np

from flowbench.exceptions import InvalidFlowShapeError
from flowbench.ops.gradients import motion_boundary_mask

logger = logging.getLogger(__name__)


def _validate_pair(
    pred: np.ndarray,
    gt: np.ndarray,
    valid_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate shapes/dtypes and intersect `valid_mask` with finite values."""
    if pred.ndim != 3 or pred.shape[2] != 2:
        raise InvalidFlowShapeError(f"pred flow must have shape (H, W, 2), got {pred.shape}.")
    if gt.ndim != 3 or gt.shape[2] != 2:
        raise InvalidFlowShapeError(f"gt flow must have shape (H, W, 2), got {gt.shape}.")
    if pred.shape != gt.shape:
        raise InvalidFlowShapeError(f"pred shape {pred.shape} != gt shape {gt.shape}.")

    pred_f = pred.astype(np.float64, copy=False)
    gt_f = gt.astype(np.float64, copy=False)
    mask = (
        np.isfinite(pred_f[..., 0])
        & np.isfinite(pred_f[..., 1])
        & np.isfinite(gt_f[..., 0])
        & np.isfinite(gt_f[..., 1])
    )
    if valid_mask is not None:
        if valid_mask.shape != pred.shape[:2]:
            raise InvalidFlowShapeError(
                f"valid_mask shape {valid_mask.shape} != flow spatial shape {pred.shape[:2]}."
            )
        mask = mask & valid_mask.astype(bool)
    return pred_f, gt_f, mask


def compute_epe_map(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Compute per-pixel Euclidean end-point error map `(H, W)` in float32."""
    if pred.shape != gt.shape or pred.ndim != 3 or pred.shape[2] != 2:
        raise InvalidFlowShapeError(f"Incompatible shapes: pred={pred.shape}, gt={gt.shape}.")
    diff = pred.astype(np.float64) - gt.astype(np.float64)
    return np.sqrt(diff[..., 0] ** 2 + diff[..., 1] ** 2).astype(np.float32)


def compute_aepe(
    pred: np.ndarray,
    gt: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> float:
    """Compute Average End-Point Error (pixels) over valid pixels."""
    pred_f, gt_f, mask = _validate_pair(pred, gt, valid_mask)
    if not mask.any():
        logger.warning("AEPE requested on empty valid mask; returning NaN.")
        return float("nan")
    du = pred_f[..., 0][mask] - gt_f[..., 0][mask]
    dv = pred_f[..., 1][mask] - gt_f[..., 1][mask]
    return float(np.mean(np.sqrt(du * du + dv * dv)))


def compute_aae(
    pred: np.ndarray,
    gt: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> float:
    """Compute Average Angular Error (degrees) using Barron/Baker `+1` homogeneous vectors."""
    pred_f, gt_f, mask = _validate_pair(pred, gt, valid_mask)
    if not mask.any():
        logger.warning("AAE requested on empty valid mask; returning NaN.")
        return float("nan")

    u_p = pred_f[..., 0][mask]
    v_p = pred_f[..., 1][mask]
    u_g = gt_f[..., 0][mask]
    v_g = gt_f[..., 1][mask]

    num = u_p * u_g + v_p * v_g + 1.0
    den = np.sqrt((u_p * u_p + v_p * v_p + 1.0) * (u_g * u_g + v_g * v_g + 1.0))
    cos_angle = np.clip(num / den, -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(cos_angle))
    return float(np.mean(angles_deg))


def compute_fl_outlier_rate(
    pred: np.ndarray,
    gt: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    abs_thresh_px: float = 3.0,
    rel_thresh: float = 0.05,
) -> float:
    """Compute KITTI outlier rate (%) where `EPE > 3.0 px AND EPE / ||gt|| > 0.05`."""
    pred_f, gt_f, mask = _validate_pair(pred, gt, valid_mask)
    if not mask.any():
        logger.warning("Fl-outlier rate requested on empty valid mask; returning NaN.")
        return float("nan")

    du = pred_f[..., 0][mask] - gt_f[..., 0][mask]
    dv = pred_f[..., 1][mask] - gt_f[..., 1][mask]
    epe = np.sqrt(du * du + dv * dv)
    gt_mag = np.sqrt(gt_f[..., 0][mask] ** 2 + gt_f[..., 1][mask] ** 2)

    rel_err = np.zeros_like(epe)
    nonzero = gt_mag > 0.0
    rel_err[nonzero] = epe[nonzero] / gt_mag[nonzero]
    # Zero GT magnitude: non-zero error > abs_thresh_px has unbounded relative error.
    rel_err[~nonzero] = np.where(epe[~nonzero] > 0.0, np.inf, 0.0)

    outliers = (epe > abs_thresh_px) & (rel_err > rel_thresh)
    return float(100.0 * np.mean(outliers))


def _safe_subset_aepe(epe_map: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        return float("nan")
    return float(np.mean(epe_map[mask]))


def compute_sintel_breakdown(
    pred: np.ndarray,
    gt: np.ndarray,
    valid_mask: np.ndarray,
    *,
    occ_mask: np.ndarray | None = None,
    boundary_thresh: float = 1.5,
    boundary_px: int = 10,
) -> dict[str, float]:
    """Compute Sintel-style accuracy breakdowns (`noc`/`occ`, speed buckets, `d0-10`)."""
    _, gt_f, mask = _validate_pair(pred, gt, valid_mask)
    epe_map = compute_epe_map(pred, gt).astype(np.float64)
    gt_mag = np.sqrt(gt_f[..., 0] ** 2 + gt_f[..., 1] ** 2)

    out: dict[str, float] = {
        "epe_all": _safe_subset_aepe(epe_map, mask),
        "epe_s0_10": _safe_subset_aepe(epe_map, mask & (gt_mag < 10.0)),
        "epe_s10_40": _safe_subset_aepe(epe_map, mask & (gt_mag >= 10.0) & (gt_mag < 40.0)),
        "epe_s40_plus": _safe_subset_aepe(epe_map, mask & (gt_mag >= 40.0)),
    }

    if occ_mask is not None:
        occ = occ_mask.astype(bool)
        out["epe_noc"] = _safe_subset_aepe(epe_map, mask & (~occ))
        out["epe_occ"] = _safe_subset_aepe(epe_map, mask & occ)
    else:
        out["epe_noc"] = float("nan")
        out["epe_occ"] = float("nan")

    near_boundary = motion_boundary_mask(
        gt, mask, threshold=boundary_thresh, proximity_px=boundary_px
    )
    out["epe_d0_10"] = _safe_subset_aepe(epe_map, mask & near_boundary)
    out["epe_interior"] = _safe_subset_aepe(epe_map, mask & (~near_boundary))
    return out


def compute_kitti_breakdown(
    pred: np.ndarray,
    gt_occ: np.ndarray,
    valid_occ: np.ndarray,
    *,
    valid_noc: np.ndarray | None = None,
    fg_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute KITTI 2015 official-style metrics (`Fl-all`, `noc`, `occ`, `bg`, `fg`)."""
    out: dict[str, float] = {
        "fl_all": compute_fl_outlier_rate(pred, gt_occ, valid_occ),
        "epe_all": compute_aepe(pred, gt_occ, valid_occ),
    }
    if valid_noc is not None:
        noc = valid_noc.astype(bool) & valid_occ.astype(bool)
        occ_only = valid_occ.astype(bool) & (~noc)
        out["fl_noc"] = compute_fl_outlier_rate(pred, gt_occ, noc)
        out["fl_occ"] = compute_fl_outlier_rate(pred, gt_occ, occ_only)
        out["epe_noc"] = compute_aepe(pred, gt_occ, noc)
    else:
        out["fl_noc"] = float("nan")
        out["fl_occ"] = float("nan")
        out["epe_noc"] = float("nan")

    if fg_mask is not None:
        fg = fg_mask.astype(bool) & valid_occ.astype(bool)
        bg = (~fg_mask.astype(bool)) & valid_occ.astype(bool)
        out["fl_fg"] = compute_fl_outlier_rate(pred, gt_occ, fg)
        out["fl_bg"] = compute_fl_outlier_rate(pred, gt_occ, bg)
    else:
        out["fl_fg"] = float("nan")
        out["fl_bg"] = float("nan")
    return out


def compute_accuracy_thresholds(
    pred: np.ndarray,
    gt: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    thresholds_px: tuple[float, ...] = (1.0, 3.0, 5.0),
) -> dict[str, float]:
    """Compute percentage of valid pixels with `EPE < tau` for each threshold `tau` (px)."""
    pred_f, gt_f, mask = _validate_pair(pred, gt, valid_mask)
    keys = [f"acc_{int(t) if float(t).is_integer() else str(t).replace('.', 'p')}px_pct" for t in thresholds_px]
    if not mask.any():
        logger.warning("Accuracy thresholds requested on empty valid mask; returning NaN.")
        return {k: float("nan") for k in keys}

    du = pred_f[..., 0][mask] - gt_f[..., 0][mask]
    dv = pred_f[..., 1][mask] - gt_f[..., 1][mask]
    epe = np.sqrt(du * du + dv * dv)
    return {k: float(100.0 * np.mean(epe < float(t))) for k, t in zip(keys, thresholds_px)}


def evaluate_flow_pair(
    pred: np.ndarray,
    gt: np.ndarray,
    valid_mask: np.ndarray,
    *,
    dataset_name: str,
    occ_mask: np.ndarray | None = None,
    valid_noc: np.ndarray | None = None,
    fg_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute full metric bundle tailored to the evaluation dataset."""
    metrics: dict[str, float] = {
        "aepe": compute_aepe(pred, gt, valid_mask),
        "aae_deg": compute_aae(pred, gt, valid_mask),
        "fl_all": compute_fl_outlier_rate(pred, gt, valid_mask),
        "valid_pixels": float(np.count_nonzero(valid_mask)),
    }
    metrics.update(compute_accuracy_thresholds(pred, gt, valid_mask))
    ds_lower = dataset_name.lower()
    if "sintel" in ds_lower:
        metrics.update(compute_sintel_breakdown(pred, gt, valid_mask, occ_mask=occ_mask))
    elif "kitti" in ds_lower:
        metrics.update(
            compute_kitti_breakdown(pred, gt, valid_mask, valid_noc=valid_noc, fg_mask=fg_mask)
        )
    else:
        metrics.update(compute_sintel_breakdown(pred, gt, valid_mask, occ_mask=occ_mask))

    # Ensure Python floats (not numpy scalars) for clean JSON serialization.
    return {k: (float("nan") if math.isnan(float(v)) else float(v)) for k, v in metrics.items()}
