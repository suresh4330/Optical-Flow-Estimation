"""Lazy dataset adapters and geometry-correct transforms."""

from flowbench.data.base import BaseFlowDataset, FlowSample, build_dataset
from flowbench.data.flying_chairs import FlyingChairsDataset
from flowbench.data.kitti import KITTI2015Dataset
from flowbench.data.sintel import SintelDataset
from flowbench.data.transforms import FlowTrainTransform, PairedTransformConfig

__all__ = [
    "BaseFlowDataset",
    "FlowSample",
    "FlowTrainTransform",
    "FlyingChairsDataset",
    "KITTI2015Dataset",
    "PairedTransformConfig",
    "SintelDataset",
    "build_dataset",
]
