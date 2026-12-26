"""Analytical synthetic optical flow pairs for UNIT TESTING ONLY.

WARNING:
Never report metrics computed on these synthetic fixtures as benchmark results.
They exist strictly to verify warping math, file I/O, metric formulas, and
estimator shape/finiteness smoke tests without downloading datasets.
"""

from __future__ import annotations

import numpy as np

from flowbench.ops.warping import backward_warp_np


def _make_textured_image(height: int, width: int, seed: int = 0) -> np.ndarray:
    """Create a smooth multi-frequency textured RGB uint8 image for stable testing."""
    rng = np.random.default_rng(seed)
    ys, xs = np.meshgrid(
        np.linspace(0.0, 1.0, height, dtype=np.float32),
        np.linspace(0.0, 1.0, width, dtype=np.float32),
        indexing="ij",
    )
    r = 0.5 + 0.35 * np.sin(2.0 * np.pi * (4.0 * xs + 1.5 * ys)) + 0.1 * np.cos(14.0 * np.pi * xs)
    g = 0.5 + 0.35 * np.sin(2.0 * np.pi * (2.0 * xs + 5.0 * ys)) + 0.1 * np.sin(12.0 * np.pi * ys)
    b = 0.5 + 0.35 * np.cos(2.0 * np.pi * (3.5 * xs - 3.0 * ys))
    noise = rng.normal(0.0, 0.04, size=(height, width, 3)).astype(np.float32)
    img = np.clip(np.stack([r, g, b], axis=-1) + noise, 0.0, 1.0)
    return (img * 255.0).astype(np.uint8)


def make_analytical_pair(
    height: int = 128,
    width: int = 192,
    *,
    pattern: str = "translation",
    shift_xy: tuple[float, float] = (3.5, -2.0),
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `(img1, img2, flow_fwd_gt, valid_mask)` with exact forward motion.

    Since `img2(x + u, y + v) = img1(x, y)`, we construct `img2` by backward-warping
    `img1` with `-flow_fwd_gt` for small smooth motions (exact for pure translation).
    """
    ys, xs = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing="ij",
    )
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0

    if pattern == "translation":
        u = np.full((height, width), shift_xy[0], dtype=np.float32)
        v = np.full((height, width), shift_xy[1], dtype=np.float32)
    elif pattern == "radial":
        u = 0.04 * (xs - cx)
        v = 0.04 * (ys - cy)
    elif pattern == "rotation":
        theta = 0.03
        u = -(ys - cy) * theta
        v = (xs - cx) * theta
    elif pattern == "shear":
        u = 0.05 * (ys - cy)
        v = np.zeros((height, width), dtype=np.float32)
    else:
        raise ValueError(f"Unsupported pattern '{pattern}'.")

    flow_gt = np.stack([u, v], axis=-1).astype(np.float32)
    img1 = _make_textured_image(height, width, seed=seed)
    img2, in_bounds = backward_warp_np(img1, -flow_gt)
    return img1, img2, flow_gt, in_bounds.astype(bool)
