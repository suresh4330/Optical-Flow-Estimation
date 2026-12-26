"""Differentiable warping, geometry, correlation, and gradient operators."""

from flowbench.ops.correlation import compute_cost_volume
from flowbench.ops.geometry import (
    PadSpec,
    compute_fb_consistency_np,
    compute_fb_consistency_torch,
    pad_to_multiple,
    resize_flow_np,
    resize_flow_torch,
    unpad_tensor,
)
from flowbench.ops.gradients import (
    flow_gradient_magnitude_np,
    flow_gradient_magnitude_torch,
    motion_boundary_mask,
    sobel_edge_magnitude_np,
    sobel_edge_magnitude_torch,
)
from flowbench.ops.warping import backward_warp_np, backward_warp_torch

__all__ = [
    "PadSpec",
    "backward_warp_np",
    "backward_warp_torch",
    "compute_cost_volume",
    "compute_fb_consistency_np",
    "compute_fb_consistency_torch",
    "flow_gradient_magnitude_np",
    "flow_gradient_magnitude_torch",
    "motion_boundary_mask",
    "pad_to_multiple",
    "resize_flow_np",
    "resize_flow_torch",
    "sobel_edge_magnitude_np",
    "sobel_edge_magnitude_torch",
    "unpad_tensor",
]
