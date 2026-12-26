"""Compact physics-informed Residual U-Net for refining DIS optical flow.

Key design choices:
  1. Zero-initialized residual head so initialization outputs the EXACT DIS baseline.
  2. GroupNorm + SiLU for batch-size invariance (safe on batch_size=1..8 on Colab T4).
  3. Bilinear upsampling + conv (no checkerboard artifacts from transposed convolutions).
  4. Optional confidence gate `alpha in (0, 1)`, heteroscedastic log-variance `log(sigma^2)`,
     and shared-weight multi-iteration cascaded warping refinement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from flowbench.ops.geometry import compute_fb_consistency_torch, pad_to_multiple, unpad_tensor
from flowbench.ops.gradients import sobel_edge_magnitude_torch
from flowbench.ops.warping import backward_warp_torch


@dataclass
class HybridRefinerConfig:
    """Architectural and feature-cue configuration for `HybridDISRefiner`."""

    base_channels: int = 32
    depth: int = 4
    flow_norm_scale: float = 20.0
    padding_multiple: int = 16
    use_warped_image: bool = True
    use_photometric_residual: bool = True
    use_edge_cue: bool = True
    use_fb_consistency: bool = True
    fb_error_scale: float = 5.0
    use_confidence_gate: bool = True
    use_uncertainty_head: bool = False
    num_iterations: int = 1
    num_groups: int = 8

    @property
    def in_channels(self) -> int:
        ch = 3 + 2  # I1 (3) + normalized flow (2)
        if self.use_warped_image:
            ch += 3
        if self.use_photometric_residual:
            ch += 3
        if self.use_edge_cue:
            ch += 1
        if self.use_fb_consistency:
            ch += 2  # normalized FB error + binary consistency mask
        return ch

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> HybridRefinerConfig:
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in cfg.items() if k in valid_fields}
        return cls(**filtered)


@dataclass
class HybridRefinerOutput:
    """Structured output returned by `HybridDISRefiner.forward`."""

    flow: torch.Tensor
    flows_per_iter: list[torch.Tensor]
    confidence_gate: torch.Tensor | None = None
    log_var: torch.Tensor | None = None


def _pick_groups(channels: int, requested: int) -> int:
    for g in (requested, 8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class _ResBlock(nn.Module):
    """Two-conv residual block using GroupNorm + SiLU."""

    def __init__(self, in_ch: int, out_ch: int, num_groups: int = 8) -> None:
        super().__init__()
        g1 = _pick_groups(out_ch, num_groups)
        g2 = _pick_groups(out_ch, num_groups)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(g1, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(g2, out_ch)
        self.act = nn.SiLU(inplace=True)
        self.skip = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act(h + residual)


class HybridDISRefiner(nn.Module):
    """Lightweight residual U-Net refiner conditioned on DIS flow & physics cues."""

    def __init__(self, config: HybridRefinerConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or HybridRefinerConfig()
        if self.cfg.depth < 2:
            raise ValueError(f"depth must be >= 2, got {self.cfg.depth}.")
        if self.cfg.num_iterations < 1:
            raise ValueError(f"num_iterations must be >= 1, got {self.cfg.num_iterations}.")

        ch_list = [min(self.cfg.base_channels * (2**i), 256) for i in range(self.cfg.depth)]
        g = self.cfg.num_groups

        self.stem = _ResBlock(self.cfg.in_channels, ch_list[0], num_groups=g)
        self.encoders = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for i in range(self.cfg.depth - 1):
            self.downsamples.append(
                nn.Conv2d(ch_list[i], ch_list[i], kernel_size=3, stride=2, padding=1, bias=False)
            )
            self.encoders.append(_ResBlock(ch_list[i], ch_list[i + 1], num_groups=g))

        self.decoders = nn.ModuleList()
        for i in reversed(range(self.cfg.depth - 1)):
            self.decoders.append(
                _ResBlock(ch_list[i + 1] + ch_list[i], ch_list[i], num_groups=g)
            )

        self.delta_head = nn.Conv2d(ch_list[0], 2, kernel_size=3, padding=1)
        # Zero-init guarantees step-0 identity: refined_flow == dis_flow.
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

        self.gate_head: nn.Conv2d | None = None
        if self.cfg.use_confidence_gate:
            self.gate_head = nn.Conv2d(ch_list[0], 1, kernel_size=3, padding=1)
            nn.init.zeros_(self.gate_head.weight)
            nn.init.zeros_(self.gate_head.bias)  # sigmoid(0) = 0.5 initial gate

        self.uncertainty_head: nn.Conv2d | None = None
        if self.cfg.use_uncertainty_head:
            self.uncertainty_head = nn.Conv2d(ch_list[0], 1, kernel_size=3, padding=1)
            nn.init.zeros_(self.uncertainty_head.weight)
            nn.init.zeros_(self.uncertainty_head.bias)

    def _build_features(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor,
        curr_flow: torch.Tensor,
        edge_cue: torch.Tensor | None,
        fb_feat: torch.Tensor | None,
    ) -> torch.Tensor:
        feats: list[torch.Tensor] = [img1, curr_flow / self.cfg.flow_norm_scale]
        need_warp = self.cfg.use_warped_image or self.cfg.use_photometric_residual
        warped_i2: torch.Tensor | None = None
        if need_warp:
            warped_i2, _ = backward_warp_torch(img2, curr_flow, mode="bilinear", padding_mode="border")
        if self.cfg.use_warped_image and warped_i2 is not None:
            feats.append(warped_i2)
        if self.cfg.use_photometric_residual and warped_i2 is not None:
            feats.append(img1 - warped_i2)
        if self.cfg.use_edge_cue:
            assert edge_cue is not None
            feats.append(edge_cue)
        if self.cfg.use_fb_consistency:
            if fb_feat is None:
                fb_feat = img1.new_zeros((img1.shape[0], 2, img1.shape[2], img1.shape[3]))
            feats.append(fb_feat)
        return torch.cat(feats, dim=1)

    def _forward_once(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        skips: list[torch.Tensor] = []
        h = self.stem(x)
        skips.append(h)
        for down, enc in zip(self.downsamples, self.encoders):
            h = enc(down(h))
            skips.append(h)

        # Pop deepest bottleneck; iterate remaining encoder skips from deep to shallow.
        h = skips.pop()
        for dec in self.decoders:
            skip = skips.pop()
            h = F.interpolate(h, size=skip.shape[2:], mode="bilinear", align_corners=False)
            h = dec(torch.cat((h, skip), dim=1))

        delta_flow = self.delta_head(h) * self.cfg.flow_norm_scale
        gate = torch.sigmoid(self.gate_head(h)) if self.gate_head is not None else None
        log_var = (
            torch.clamp(self.uncertainty_head(h), min=-6.0, max=6.0)
            if self.uncertainty_head is not None
            else None
        )
        return delta_flow, gate, log_var

    def forward(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor,
        dis_flow_fwd: torch.Tensor,
        dis_flow_bwd: torch.Tensor | None = None,
    ) -> HybridRefinerOutput:
        """Refine `dis_flow_fwd` using image pair `(img1, img2)` normalized in `[0, 1]`."""
        pad_mult = max(self.cfg.padding_multiple, 2 ** (self.cfg.depth - 1))
        img1_p, pad_spec = pad_to_multiple(img1, pad_mult, mode="replicate")
        img2_p, _ = pad_to_multiple(img2, pad_mult, mode="replicate")
        flow_p, _ = pad_to_multiple(dis_flow_fwd, pad_mult, mode="replicate")

        edge_cue = sobel_edge_magnitude_torch(img1_p) if self.cfg.use_edge_cue else None
        fb_feat: torch.Tensor | None = None
        if self.cfg.use_fb_consistency and dis_flow_bwd is not None:
            bwd_p, _ = pad_to_multiple(dis_flow_bwd, pad_mult, mode="replicate")
            fb_err, fb_cons = compute_fb_consistency_torch(flow_p, bwd_p)
            fb_err_norm = torch.clamp(fb_err / self.cfg.fb_error_scale, 0.0, 5.0)
            fb_feat = torch.cat((fb_err_norm, fb_cons.to(dtype=img1_p.dtype)), dim=1)

        curr_flow = flow_p
        flows_per_iter: list[torch.Tensor] = []
        last_gate: torch.Tensor | None = None
        last_log_var: torch.Tensor | None = None

        for _ in range(self.cfg.num_iterations):
            x = self._build_features(img1_p, img2_p, curr_flow, edge_cue, fb_feat)
            delta, gate, log_var = self._forward_once(x)
            curr_flow = curr_flow + (gate * delta if gate is not None else delta)
            flows_per_iter.append(unpad_tensor(curr_flow, pad_spec))
            last_gate = unpad_tensor(gate, pad_spec) if gate is not None else None
            last_log_var = unpad_tensor(log_var, pad_spec) if log_var is not None else None

        return HybridRefinerOutput(
            flow=flows_per_iter[-1],
            flows_per_iter=flows_per_iter,
            confidence_gate=last_gate,
            log_var=last_log_var,
        )
