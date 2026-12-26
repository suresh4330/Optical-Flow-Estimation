"""Spatial image edge cues and motion-boundary detection helpers."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage


def sobel_edge_magnitude_torch(image: torch.Tensor) -> torch.Tensor:
    """Compute Sobel edge magnitude `(B, 1, H, W)` from normalized RGB/gray tensor `(B, C, H, W)`."""
    if image.ndim != 4:
        raise ValueError(f"Expected 4D tensor (B, C, H, W), got {tuple(image.shape)}.")
    if image.shape[1] == 3:
        weights = image.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        gray = (image * weights).sum(dim=1, keepdim=True)
    else:
        gray = image.mean(dim=1, keepdim=True)

    kx = image.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3) / 4.0
    ky = image.new_tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3) / 4.0

    padded = F.pad(gray, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(padded, kx)
    gy = F.conv2d(padded, ky)
    return torch.sqrt(gx * gx + gy * gy + 1e-12)


def sobel_edge_magnitude_np(image: np.ndarray) -> np.ndarray:
    """Compute normalized Sobel edge magnitude `(H, W)` float32 from RGB or grayscale image."""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    gray_f = gray.astype(np.float32)
    if gray.dtype == np.uint8:
        gray_f /= 255.0
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    return np.sqrt(gx * gx + gy * gy + 1e-12).astype(np.float32)


def flow_gradient_magnitude_torch(flow: torch.Tensor) -> torch.Tensor:
    """Compute L2 flow spatial gradient norm `(B, 1, H, W)` using forward differences."""
    du_dx = F.pad(flow[:, 0:1, :, 1:] - flow[:, 0:1, :, :-1], (0, 1, 0, 0))
    du_dy = F.pad(flow[:, 0:1, 1:, :] - flow[:, 0:1, :-1, :], (0, 0, 0, 1))
    dv_dx = F.pad(flow[:, 1:2, :, 1:] - flow[:, 1:2, :, :-1], (0, 1, 0, 0))
    dv_dy = F.pad(flow[:, 1:2, 1:, :] - flow[:, 1:2, :-1, :], (0, 0, 0, 1))
    return torch.sqrt(du_dx**2 + du_dy**2 + dv_dx**2 + dv_dy**2 + 1e-12)


def flow_gradient_magnitude_np(flow: np.ndarray) -> np.ndarray:
    """Compute L2 flow spatial gradient norm `(H, W)` float32."""
    du_dy, du_dx = np.gradient(flow[..., 0].astype(np.float32, copy=False))
    dv_dy, dv_dx = np.gradient(flow[..., 1].astype(np.float32, copy=False))
    return np.sqrt(du_dx**2 + du_dy**2 + dv_dx**2 + dv_dy**2 + 1e-12).astype(np.float32)


def motion_boundary_mask(
    flow: np.ndarray,
    valid_mask: np.ndarray,
    *,
    threshold: float = 1.5,
    proximity_px: int = 0,
) -> np.ndarray:
    """Detect motion-discontinuity pixels and optionally dilate to a proximity band (`d0-k`)."""
    grad_mag = flow_gradient_magnitude_np(flow)
    # Suppress gradient edges adjacent to invalid pixels to avoid sparse GT boundary artifacts.
    eroded_valid = ndimage.binary_erosion(valid_mask.astype(bool), iterations=1, border_value=0)
    boundaries = (grad_mag > threshold) & eroded_valid
    if proximity_px > 0 and boundaries.any():
        dist = ndimage.distance_transform_edt(~boundaries)
        return (dist <= float(proximity_px)) & valid_mask.astype(bool)
    return boundaries
