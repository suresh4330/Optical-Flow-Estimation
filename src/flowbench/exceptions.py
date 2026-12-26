"""Typed exception hierarchy for flowbench."""

from __future__ import annotations


class FlowBenchError(Exception):
    """Base exception for all flowbench errors."""


class ConfigValidationError(FlowBenchError):
    """Raised when configuration files or resolved paths are invalid."""


class DatasetFormatError(FlowBenchError):
    """Raised when dataset layouts, image files, or flow annotations are malformed."""


class InvalidFlowShapeError(FlowBenchError):
    """Raised when flow arrays, tensors, or masks fail shape/dtype validation."""


class DeviceUnavailableError(FlowBenchError):
    """Raised when a requested compute device (e.g., CUDA) is unavailable."""


class CheckpointMismatchError(FlowBenchError):
    """Raised when model checkpoint keys, shapes, or checksums do not match."""
