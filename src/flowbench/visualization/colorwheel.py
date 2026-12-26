"""Middlebury (Baker et al., 2011) 55-bin HSV colorwheel optical flow renderer."""

from __future__ import annotations

import numpy as np


def make_colorwheel() -> np.ndarray:
    """Construct the standard 55-color Middlebury optical flow colorwheel (RGB float64 [0, 255])."""
    ry, yg, gc, cb, bm, mr = 15, 6, 4, 11, 13, 6
    ncols = ry + yg + gc + cb + bm + mr
    colorwheel = np.zeros((ncols, 3), dtype=np.float64)
    col = 0

    colorwheel[0:ry, 0] = 255
    colorwheel[0:ry, 1] = np.floor(255 * np.arange(0, ry) / ry)
    col += ry

    colorwheel[col : col + yg, 0] = 255 - np.floor(255 * np.arange(0, yg) / yg)
    colorwheel[col : col + yg, 1] = 255
    col += yg

    colorwheel[col : col + gc, 1] = 255
    colorwheel[col : col + gc, 2] = np.floor(255 * np.arange(0, gc) / gc)
    col += gc

    colorwheel[col : col + cb, 1] = 255 - np.floor(255 * np.arange(0, cb) / cb)
    colorwheel[col : col + cb, 2] = 255
    col += cb

    colorwheel[col : col + bm, 2] = 255
    colorwheel[col : col + bm, 0] = np.floor(255 * np.arange(0, bm) / bm)
    col += bm

    colorwheel[col : col + mr, 2] = 255 - np.floor(255 * np.arange(0, mr) / mr)
    colorwheel[col : col + mr, 0] = 255
    return colorwheel


def flow_to_color(
    flow: np.ndarray,
    *,
    max_flow: float | None = None,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Convert `(H, W, 2)` flow array into RGB `uint8` image using shared `max_flow` scale."""
    if flow.ndim != 3 or flow.shape[2] != 2:
        raise ValueError(f"Expected flow shape (H, W, 2), got {flow.shape}.")

    u = np.nan_to_num(flow[..., 0].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    v = np.nan_to_num(flow[..., 1].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    rad = np.sqrt(u * u + v * v)

    if max_flow is None:
        if valid_mask is not None and valid_mask.any():
            max_rad = float(np.max(rad[valid_mask.astype(bool)]))
        else:
            max_rad = float(np.max(rad))
        max_rad = max(max_rad, 1e-6)
    else:
        max_rad = max(float(max_flow), 1e-6)

    u_n = u / max_rad
    v_n = v / max_rad
    rad_n = np.sqrt(u_n * u_n + v_n * v_n)

    colorwheel = make_colorwheel()
    ncols = colorwheel.shape[0]
    angle = np.arctan2(-v_n, -u_n) / np.pi
    fk = (angle + 1.0) / 2.0 * (ncols - 1)
    k0 = np.floor(fk).astype(np.int32)
    k1 = (k0 + 1) % ncols
    f = fk - k0

    rgb = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    for ch in range(3):
        tmp = colorwheel[:, ch] / 255.0
        col0 = tmp[k0]
        col1 = tmp[k1]
        col = (1.0 - f) * col0 + f * col1
        in_unit = rad_n <= 1.0
        col[in_unit] = 1.0 - rad_n[in_unit] * (1.0 - col[in_unit])
        col[~in_unit] = col[~in_unit] * 0.75
        rgb[..., ch] = np.clip(np.floor(255.0 * col), 0, 255).astype(np.uint8)

    if valid_mask is not None:
        rgb[~valid_mask.astype(bool)] = 0
    return rgb


def render_colorwheel_legend(size: int = 256) -> np.ndarray:
    """Generate a square RGB `uint8` legend image showing Middlebury direction/magnitude encoding."""
    coords = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords)
    flow = np.stack([xx, yy], axis=-1)
    circle_mask = (xx * xx + yy * yy) <= 1.0
    rgb = flow_to_color(flow, max_flow=1.0, valid_mask=circle_mask)
    rgb[~circle_mask] = 255
    return rgb
