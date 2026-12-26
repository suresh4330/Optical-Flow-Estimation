"""Optical flow evaluation metrics, profiling, and statistical analysis."""

from flowbench.evaluation.metrics import (
    compute_aae,
    compute_accuracy_thresholds,
    compute_aepe,
    compute_epe_map,
    compute_fl_outlier_rate,
    compute_kitti_breakdown,
    compute_sintel_breakdown,
    evaluate_flow_pair,
)
from flowbench.evaluation.photometric import compute_warped_photometric_metrics
from flowbench.evaluation.stats import (
    paired_bootstrap_ci,
    paired_wilcoxon_test,
    summarize_numeric,
)

__all__ = [
    "compute_aae",
    "compute_accuracy_thresholds",
    "compute_aepe",
    "compute_epe_map",
    "compute_fl_outlier_rate",
    "compute_kitti_breakdown",
    "compute_sintel_breakdown",
    "compute_warped_photometric_metrics",
    "evaluate_flow_pair",
    "paired_bootstrap_ci",
    "paired_wilcoxon_test",
    "summarize_numeric",
]
