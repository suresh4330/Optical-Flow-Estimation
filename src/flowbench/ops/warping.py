"""Backward warping operators for PyTorch tensors and NumPy arrays."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from flowbench.exceptions import InvalidFlowShapeError


def backward_warp_torch(
    tensor: torch.Tensor,
    flow: torch.Tensor,
    *,
    mode: str = "bilinear",
    padding_mode: str = "border",
    align_corners: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backward-warp `tensor` (e.g., frame `I2`) into frame `I1` coordinates using `flow` (`I1->I2`).

    For pixel `(x, y)` in `I1`, samples `tensor` at `(x + u(x, y), y + v(x, y))`.

    Args:
        tensor: Source tensor of shape `(B, C, H, W)`.
        flow: Optical flow tensor of shape `(B, 2, H, W)` in pixel units (`u`, `v`).
        mode: Interpolation mode (`bilinear` or `nearest`).
        padding_mode: Grid sample padding mode (`border`, `zeros`, `reflection`).
        align_corners: Must match grid normalization convention (`True` recommended).

    Returns:
        Tuple `(warped, in_bounds_mask)` where `warped` has shape `(B, C, H, W)`
        and `in_bounds_mask` is a boolean tensor of shape `(B, 1, H, W)`.
    """
    if tensor.ndim != 4:
        raise InvalidFlowShapeError(f"Expected 4D tensor (B, C, H, W), got {tuple(tensor.shape)}.")
    if flow.ndim != 4 or flow.shape[1] != 2:
        raise InvalidFlowShapeError(f"Expected flow (B, 2, H, W), got {tuple(flow.shape)}.")
    if tensor.shape[0] != flow.shape[0] or tensor.shape[2:] != flow.shape[2:]:
        raise InvalidFlowShapeError(
            f"Tensor shape {tuple(tensor.shape)} incompatible with flow shape {tuple(flow.shape)}."
        )

    b, _, h, w = tensor.shape
    device = tensor.device
    dtype = flow.dtype

    ys = torch.arange(h, device=device, dtype=dtype)
    xs = torch.arange(w, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

    sample_x = grid_x.unsqueeze(0).expand(b, -1, -1) + flow[:, 0]
    sample_y = grid_y.unsqueeze(0).expand(b, -1, -1) + flow[:, 1]

    in_bounds = (
        (sample_x >= 0.0) & (sample_x <= float(w - 1)) & (sample_y >= 0.0) & (sample_y <= float(h - 1))
    ).unsqueeze(1)

    if align_corners:
        norm_x = 2.0 * sample_x / float(max(w - 1, 1)) - 1.0
        norm_y = 2.0 * sample_y / float(max(h - 1, 1)) - 1.0
    else:
        norm_x = (2.0 * sample_x + 1.0) / float(w) - 1.0
        norm_y = (2.0 * sample_y + 1.0) / float(h) - 1.0

    grid = torch.stack((norm_x, norm_y), dim=-1)
    if grid.dtype != tensor.dtype:
        grid = grid.to(dtype=tensor.dtype)
    warped = F.grid_sample(
        tensor,
        grid,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
    )
    return warped, in_bounds


def backward_warp_np(
    image: np.ndarray,
    flow: np.ndarray,
    *,
    interpolation: int = cv2.INTER_LINEAR,
    border_mode: int = cv2.BORDER_REPLICATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Backward-warp a NumPy `(H, W, C)` or `(H, W)` image with `(H, W, 2)` flow."""
    if flow.ndim != 3 or flow.shape[2] != 2:
        raise InvalidFlowShapeError(f"Expected flow (H, W, 2), got {flow.shape}.")
    if image.shape[:2] != flow.shape[:2]:
        raise InvalidFlowShapeError(
            f"Image spatial shape {image.shape[:2]} does not match flow {flow.shape[:2]}."
        )
    h, w = flow.shape[:2]
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = xs + flow[..., 0].astype(np.float32, copy=False)
    map_y = ys + flow[..., 1].astype(np.float32, copy=False)
    in_bounds = (map_x >= 0.0) & (map_x <= float(w - 1)) & (map_y >= 0.0) & (map_y <= float(h - 1))
    warped = cv2.remap(image, map_x, map_y, interpolation=interpolation, borderMode=border_mode)
    return warped, in_bounds
