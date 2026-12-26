"""Classical OpenCV optical flow estimators."""

from flowbench.methods.classical.dis import DISEstimator
from flowbench.methods.classical.farneback import FarnebackEstimator

__all__ = ["DISEstimator", "FarnebackEstimator"]
