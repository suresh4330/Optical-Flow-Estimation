"""Padding, magnitude-preserving flow resizing, and forward-backward consistency."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from flowbench.exceptions import InvalidFlowShapeError
from flowbench.ops.warping import backward_warp_np, backward_warp_torch


@dataclass(frozen=True)
class PadSpec:
    """Padding metadata applied to spatial bottom/right edges (top=0, left=0)."""

    pad_left: int
    pad_right: int
    pad_top: int
    pad_bottom: int
    orig_h: int
    orig_w: int


def pad_to_multiple(
    tensor: torch.Tensor,
    multiple: int,
    *,
    mode: str = "replicate",
) -> tuple[torch.Tensor, PadSpec]:
    """Pad `(B, C, H, W)` tensor on right/bottom so H and W divide evenly by `multiple`."""
    if tensor.ndim != 4:
        raise InvalidFlowShapeError(f"Expected 4D tensor (B, C, H, W), got {tuple(tensor.shape)}.")
    if multiple <= 0:
        raise ValueError(f"multiple must be positive, got {multiple}.")

    _, _, h, w = tensor.shape
    pad_h = (multiple - (h % multiple)) % multiple
    pad_w = (multiple - (w % multiple)) % multiple
    spec = PadSpec(pad_left=0, pad_right=pad_w, pad_top=0, pad_bottom=pad_h, orig_h=h, orig_w=w)
    if pad_h == 0 and pad_w == 0:
        return tensor, spec
    padded = F.pad(tensor, (0, pad_w, 0, pad_h), mode=mode)
    return padded, spec


def unpad_tensor(tensor: torch.Tensor, spec: PadSpec) -> torch.Tensor:
    """Crop a padded `(B, C, H_pad, W_pad)` tensor back to `(spec.orig_h, spec.orig_w)`."""
    top = spec.pad_top
    left = spec.pad_left
    return tensor[:, :, top : top + spec.orig_h, left : left + spec.orig_w]


def resize_flow_torch(
    flow: torch.Tensor,
    target_hw: tuple[int, int],
    *,
    mode: str = "bilinear",
    align_corners: bool = True,
) -> torch.Tensor:
    """Resize `(B, 2, H, W)` flow to `target_hw` while scaling `(u, v)` magnitudes."""
    if flow.ndim != 4 or flow.shape[1] != 2:
        raise InvalidFlowShapeError(f"Expected flow (B, 2, H, W), got {tuple(flow.shape)}.")
    target_h, target_w = target_hw
    _, _, src_h, src_w = flow.shape
    if (src_h, src_w) == (target_h, target_w):
        return flow

    kwargs = {"align_corners": align_corners} if mode in ("bilinear", "bicubic") else {}
    resized = F.interpolate(flow, size=(target_h, target_w), mode=mode, **kwargs)
    scale_x = float(target_w) / float(src_w)
    scale_y = float(target_h) / float(src_h)
    u = resized[:, 0:1] * scale_x
    v = resized[:, 1:2] * scale_y
    return torch.cat((u, v), dim=1)


def resize_flow_np(
    flow: np.ndarray,
    target_hw: tuple[int, int],
    *,
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """Resize `(H, W, 2)` NumPy flow to `target_hw` while scaling `(u, v)` magnitudes."""
    if flow.ndim != 3 or flow.shape[2] != 2:
        raise InvalidFlowShapeError(f"Expected flow (H, W, 2), got {flow.shape}.")
    target_h, target_w = target_hw
    src_h, src_w = flow.shape[:2]
    if (src_h, src_w) == (target_h, target_w):
        return flow.astype(np.float32, copy=False)

    resized = cv2.resize(flow, (target_w, target_h), interpolation=interpolation).astype(np.float32)
    resized[..., 0] *= float(target_w) / float(src_w)
    resized[..., 1] *= float(target_h) / float(src_h)
    return resized


def compute_fb_consistency_torch(
    flow_fwd: torch.Tensor,
    flow_bwd: torch.Tensor,
    *,
    alpha1: float = 0.01,
    alpha2: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Sundaram et al. forward-backward consistency error and occlusion mask.

    Returns:
        Tuple `(fb_error, consistent_mask)` where `fb_error` has shape `(B, 1, H, W)`
        and `consistent_mask` is a boolean tensor of shape `(B, 1, H, W)` (`True` = consistent).
    """
    warped_bwd, in_bounds = backward_warp_torch(flow_bwd, flow_fwd, mode="bilinear")
    residual = flow_fwd + warped_bwd
    fb_sq = (residual**2).sum(dim=1, keepdim=True)
    fb_err = torch.sqrt(fb_sq + 1e-12)

    mag_sq = (flow_fwd**2).sum(dim=1, keepdim=True) + (warped_bwd**2).sum(dim=1, keepdim=True)
    consistent = in_bounds & (fb_sq <= alpha1 * mag_sq + alpha2)
    return fb_err, consistent


def compute_fb_consistency_np(
    flow_fwd: np.ndarray,
    flow_bwd: np.ndarray,
    *,
    alpha1: float = 0.01,
    alpha2: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """NumPy version of Sundaram et al. forward-backward consistency check."""
    warped_bwd, in_bounds = backward_warp_np(flow_bwd, flow_fwd)
    residual = flow_fwd + warped_bwd
    fb_sq = residual[..., 0] ** 2 + residual[..., 1] ** 2
    fb_err = np.sqrt(fb_sq + 1e-12).astype(np.float32)

    fwd_sq = flow_fwd[..., 0] ** 2 + flow_fwd[..., 1] ** 2
    bwd_sq = warped_bwd[..., 0] ** 2 + warped_bwd[..., 1] ** 2
    consistent = in_bounds & (fb_sq <= alpha1 * (fwd_sq + bwd_sq) + alpha2)
    return fb_err, consistent
