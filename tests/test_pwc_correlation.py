"""Numerical correctness tests for pure-PyTorch cost volume & PWC-Net forward pass."""

from __future__ import annotations

import torch

from flowbench.methods.deep.pwc_net_arch import PWCNet
from flowbench.ops.correlation import compute_cost_volume


def _brute_force_corr(
    f1: torch.Tensor, f2: torch.Tensor, md: int, reduction: str
) -> torch.Tensor:
    b, c, h, w = f1.shape
    out = torch.zeros((b, (2 * md + 1) ** 2, h, w), dtype=f1.dtype)
    for bi in range(b):
        for y in range(h):
            for x in range(w):
                idx = 0
                for dy in range(-md, md + 1):
                    for dx in range(-md, md + 1):
                        y2 = y + dy
                        x2 = x + dx
                        if 0 <= y2 < h and 0 <= x2 < w:
                            dot = (f1[bi, :, y, x] * f2[bi, :, y2, x2]).sum()
                            out[bi, idx, y, x] = dot / float(c) if reduction == "mean" else dot
                        idx += 1
    return out


def test_cost_volume_matches_brute_force() -> None:
    torch.manual_seed(0)
    f1 = torch.randn(2, 4, 7, 8)
    f2 = torch.randn(2, 4, 7, 8)
    for red in ("mean", "sum"):
        fast = compute_cost_volume(f1, f2, max_displacement=2, reduction=red)
        ref = _brute_force_corr(f1, f2, md=2, reduction=red)
        torch.testing.assert_close(fast, ref, atol=1e-5, rtol=1e-5)


def test_pwc_net_cpu_forward_shape_and_finiteness() -> None:
    model = PWCNet(max_displacement=4, output_flow_scale=20.0).eval()
    x1 = torch.rand(1, 3, 64, 64)
    x2 = torch.rand(1, 3, 64, 64)
    with torch.inference_mode():
        flow = model(x1, x2)
    assert flow.shape == (1, 2, 64, 64)
    assert flow.dtype == torch.float32
    assert bool(torch.isfinite(flow).all())
