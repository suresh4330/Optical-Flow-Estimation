"""Composite masked losses for Hybrid DIS + CNN optical flow refinement."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from flowbench.methods.hybrid.refiner_arch import HybridRefinerOutput
from flowbench.ops.gradients import flow_gradient_magnitude_torch, sobel_edge_magnitude_torch


@dataclass
class HybridLossConfig:
    """Loss component hyperparameters (set weights to 0.0 for ablations)."""

    charbonnier_eps: float = 0.01
    charbonnier_q: float = 0.4
    boundary_weight: float = 2.0
    boundary_grad_thresh: float = 1.5
    smoothness_weight: float = 0.02
    smoothness_edge_beta: float = 10.0
    uncertainty_weight: float = 0.05
    aux_weights: list[float] = field(default_factory=list)

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> HybridLossConfig:
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in cfg.items() if k in valid_fields}
        return cls(**filtered)


def _edge_aware_smoothness(
    pred_flow: torch.Tensor,
    img1: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    """Edge-aware first-order smoothness keeping flow crisp across image edges."""
    flow_grad = flow_gradient_magnitude_torch(pred_flow)
    img_edge = sobel_edge_magnitude_torch(img1)
    weights = torch.exp(-beta * img_edge)
    return (flow_grad * weights).mean()


class HybridFlowLoss(nn.Module):
    """Robust Charbonnier EPE + boundary weighting + edge-aware smoothness + optional NLL."""

    def __init__(self, config: HybridLossConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or HybridLossConfig()

    def _masked_flow_term(
        self,
        pred_flow: torch.Tensor,
        gt_flow: torch.Tensor,
        valid_mask: torch.Tensor,
        boundary_weights: torch.Tensor,
    ) -> torch.Tensor:
        diff_sq = ((pred_flow - gt_flow) ** 2).sum(dim=1, keepdim=True)
        charb = (diff_sq + self.cfg.charbonnier_eps**2) ** self.cfg.charbonnier_q
        weighted = charb * boundary_weights * valid_mask
        denom = (boundary_weights * valid_mask).sum().clamp_min(1.0)
        return weighted.sum() / denom

    def forward(
        self,
        output: HybridRefinerOutput,
        img1: torch.Tensor,
        gt_flow: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute total loss and scalar breakdown dict."""
        mask_f = valid_mask.to(dtype=gt_flow.dtype)
        if mask_f.ndim == 3:
            mask_f = mask_f.unsqueeze(1)

        if self.cfg.boundary_weight > 0.0:
            gt_grad = flow_gradient_magnitude_torch(gt_flow)
            # Suppress boundary emphasis right next to invalid sparse pixels.
            eroded_valid = -F.max_pool2d(-mask_f, kernel_size=3, stride=1, padding=1)
            is_boundary = (gt_grad > self.cfg.boundary_grad_thresh).to(gt_flow.dtype) * eroded_valid
            b_weights = 1.0 + self.cfg.boundary_weight * is_boundary
        else:
            b_weights = torch.ones_like(mask_f)

        flows = output.flows_per_iter
        if self.cfg.aux_weights and len(self.cfg.aux_weights) == len(flows):
            iter_weights = list(self.cfg.aux_weights)
        else:
            # Default: progressive emphasis ending at 1.0 on final iteration.
            n = len(flows)
            iter_weights = [0.6 ** (n - 1 - i) for i in range(n)]

        w_sum = sum(iter_weights)
        flow_loss = gt_flow.new_tensor(0.0)
        for w, pred_f in zip(iter_weights, flows):
            flow_loss = flow_loss + (w / w_sum) * self._masked_flow_term(
                pred_f, gt_flow, mask_f, b_weights
            )

        smooth_loss = gt_flow.new_tensor(0.0)
        if self.cfg.smoothness_weight > 0.0:
            smooth_loss = _edge_aware_smoothness(
                output.flow, img1, beta=self.cfg.smoothness_edge_beta
            )

        unc_loss = gt_flow.new_tensor(0.0)
        if self.cfg.uncertainty_weight > 0.0 and output.log_var is not None:
            epe = torch.sqrt(((output.flow - gt_flow) ** 2).sum(dim=1, keepdim=True) + 1e-6)
            log_var = output.log_var
            nll = 0.5 * torch.exp(-log_var) * epe + 0.5 * log_var
            denom = mask_f.sum().clamp_min(1.0)
            unc_loss = (nll * mask_f).sum() / denom

        total = (
            flow_loss
            + self.cfg.smoothness_weight * smooth_loss
            + self.cfg.uncertainty_weight * unc_loss
        )
        return total, {
            "loss_total": float(total.detach().item()),
            "loss_flow": float(flow_loss.detach().item()),
            "loss_smooth": float(smooth_loss.detach().item()),
            "loss_uncertainty": float(unc_loss.detach().item()),
        }
