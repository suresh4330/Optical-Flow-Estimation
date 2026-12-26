"""Self-supervised photometric warp quality metrics (RMSE, PSNR, SSIM)."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from flowbench.ops.warping import backward_warp_np


def _compute_ssim_map(img_a: np.ndarray, img_b: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """Compute channel-averaged Gaussian SSIM map for `[0, 1]` float images."""
    c1 = 0.01**2
    c2 = 0.03**2
    a = img_a.astype(np.float64)
    b = img_b.astype(np.float64)
    if a.ndim == 2:
        a = a[..., None]
        b = b[..., None]

    ssim_channels = []
    for ch in range(a.shape[2]):
        x = a[..., ch]
        y = b[..., ch]
        mu_x = gaussian_filter(x, sigma=sigma)
        mu_y = gaussian_filter(y, sigma=sigma)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sig_x2 = np.maximum(gaussian_filter(x * x, sigma=sigma) - mu_x2, 0.0)
        sig_y2 = np.maximum(gaussian_filter(y * y, sigma=sigma) - mu_y2, 0.0)
        sig_xy = gaussian_filter(x * y, sigma=sigma) - mu_xy

        num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
        ssim_channels.append(num / den)
    return np.mean(np.stack(ssim_channels, axis=-1), axis=-1)


def compute_warped_photometric_metrics(
    img1_rgb: np.ndarray,
    img2_rgb: np.ndarray,
    flow: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Measure reconstruction fidelity between `I1` and backward-warped `W(I2, flow)`."""
    warped_i2, in_bounds = backward_warp_np(img2_rgb, flow)
    mask = in_bounds.astype(bool)
    if valid_mask is not None:
        mask = mask & valid_mask.astype(bool)

    if not mask.any():
        return {"warp_rmse": float("nan"), "warp_psnr": float("nan"), "warp_ssim": float("nan")}

    i1_f = img1_rgb.astype(np.float64) / 255.0
    w2_f = warped_i2.astype(np.float64) / 255.0
    diff_sq = np.mean((i1_f - w2_f) ** 2, axis=-1)
    mse = float(np.mean(diff_sq[mask]))
    rmse = float(np.sqrt(mse))
    psnr = float("inf") if mse == 0.0 else float(-10.0 * np.log10(mse))
    ssim_map = _compute_ssim_map(i1_f, w2_f)
    ssim_val = float(np.mean(ssim_map[mask]))

    return {"warp_rmse": rmse, "warp_psnr": psnr, "warp_ssim": ssim_val}
