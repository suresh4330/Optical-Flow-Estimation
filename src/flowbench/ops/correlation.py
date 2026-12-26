"""Pure-PyTorch local cost volume / correlation layer (CPU and CUDA compatible)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_cost_volume(
    feat1: torch.Tensor,
    feat2: torch.Tensor,
    *,
    max_displacement: int = 4,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute local 2D correlation cost volume without custom CUDA/CuPy extensions.

    For every offset `(dy, dx)` in `[-max_displacement, max_displacement]^2`, evaluates the
    inner product between `feat1[:, :, y, x]` and `feat2[:, :, y + dy, x + dx]`.
    Channel ordering iterates `dy` (outer) then `dx` (inner), matching standard
    PWC-Net / `sniklaus/pytorch-pwc` cost volumes.

    Args:
        feat1: Reference feature map `(B, C, H, W)`.
        feat2: Warped target feature map `(B, C, H, W)`.
        max_displacement: Correlation radius (`md=4` gives `9*9=81` channels).
        reduction: `"mean"` divides by channel count `C` (PWC-Net default); `"sum"` does not.

    Returns:
        Cost volume tensor of shape `(B, (2*md+1)**2, H, W)`.
    """
    if feat1.shape != feat2.shape or feat1.ndim != 4:
        raise ValueError(
            f"feat1 and feat2 must share shape (B, C, H, W), got {feat1.shape} and {feat2.shape}."
        )
    if max_displacement < 0:
        raise ValueError(f"max_displacement must be >= 0, got {max_displacement}.")
    if reduction not in ("mean", "sum"):
        raise ValueError(f"Unsupported reduction '{reduction}'; expected 'mean' or 'sum'.")

    _, _, h, w = feat1.shape
    md = max_displacement
    padded_f2 = F.pad(feat2, (md, md, md, md), mode="constant", value=0.0)

    corr_slices: list[torch.Tensor] = []
    for dy in range(2 * md + 1):
        for dx in range(2 * md + 1):
            shifted = padded_f2[:, :, dy : dy + h, dx : dx + w]
            if reduction == "mean":
                corr_slices.append((feat1 * shifted).mean(dim=1, keepdim=True))
            else:
                corr_slices.append((feat1 * shifted).sum(dim=1, keepdim=True))

    return torch.cat(corr_slices, dim=1)
