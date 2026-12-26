"""Unified optical flow estimator interfaces and factory."""

from flowbench.methods.base import (
    BaseFlowEstimator,
    EstimatorMetadata,
    FlowPrediction,
    create_estimator,
)

__all__ = [
    "BaseFlowEstimator",
    "EstimatorMetadata",
    "FlowPrediction",
    "create_estimator",
]
