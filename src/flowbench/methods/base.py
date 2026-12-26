"""Abstract base contract and registry for all optical flow estimators."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from flowbench.config import PathsConfig, load_method_config
from flowbench.exceptions import ConfigValidationError


@dataclass(frozen=True)
class EstimatorMetadata:
    """Provenance and complexity metadata logged into every benchmark manifest."""

    name: str
    family: str                       # "classical" | "deep" | "hybrid"
    variant: str | None = None
    device: str = "cpu"
    precision: str = "fp32"
    total_params: int = 0
    trainable_params: int = 0
    padding_multiple: int = 1
    checkpoint_path: str | None = None
    checkpoint_sha256: str | None = None
    trained_on: str | None = None
    notes: str | None = None

    def is_zero_shot_for(self, dataset_name: str) -> bool | None:
        """Heuristically classify whether `trained_on` overlaps `dataset_name`."""
        if self.family == "classical":
            return None
        if not self.trained_on:
            return None
        ds = dataset_name.lower()
        # Strip parenthetical notes so remarks like "(zero-shot on Sintel)" never trigger false overlap.
        tr = re.sub(r"\([^)]*\)", "", self.trained_on).lower()
        if "sintel" in ds and "sintel" in tr:
            return False
        if "kitti" in ds and "kitti" in tr:
            return False
        if "chairs" in ds and "chairs" in tr:
            return False
        return True


@dataclass
class FlowPrediction:
    """Canonical prediction output returned by every estimator."""

    flow: np.ndarray                         # float32 (H, W, 2)
    core_time_ms: float                      # Algorithm compute time (CUDA Event or perf_counter)
    end_to_end_ms: float                     # Wall-clock incl. preproc, transfers, DIS prepass
    confidence: np.ndarray | None = None     # Optional float32 (H, W) gate/uncertainty map
    uncertainty: np.ndarray | None = None    # Optional float32 (H, W) predicted sigma map
    aux: dict[str, Any] = field(default_factory=dict)


class BaseFlowEstimator(ABC):
    """Unified interface implemented by classical, deep, and hybrid estimators."""

    metadata: EstimatorMetadata

    @abstractmethod
    def prepare(self) -> None:
        """Lazily load weights or allocate algorithm state before timing."""

    @abstractmethod
    def predict(self, img1_rgb: np.ndarray, img2_rgb: np.ndarray) -> FlowPrediction:
        """Estimate forward optical flow from `img1_rgb` to `img2_rgb` (uint8 RGB)."""

    def predict_bidirectional(
        self, img1_rgb: np.ndarray, img2_rgb: np.ndarray
    ) -> tuple[FlowPrediction, FlowPrediction]:
        """Estimate both forward (`I1->I2`) and backward (`I2->I1`) flows."""
        return self.predict(img1_rgb, img2_rgb), self.predict(img2_rgb, img1_rgb)

    def warmup(self, height: int = 256, width: int = 256, n_warmup: int = 3) -> None:
        """Run discarded warm-up passes prior to latency benchmarking."""
        self.prepare()
        dummy1 = np.zeros((height, width, 3), dtype=np.uint8)
        dummy2 = np.zeros((height, width, 3), dtype=np.uint8)
        for _ in range(max(0, n_warmup)):
            self.predict(dummy1, dummy2)

    def to_metadata_dict(self, dataset_name: str | None = None) -> dict[str, Any]:
        """Serialize metadata and optional zero-shot flag for logs/manifests."""
        meta: dict[str, Any] = {
            "name": self.metadata.name,
            "family": self.metadata.family,
            "variant": self.metadata.variant,
            "device": self.metadata.device,
            "precision": self.metadata.precision,
            "total_params": self.metadata.total_params,
            "trainable_params": self.metadata.trainable_params,
            "padding_multiple": self.metadata.padding_multiple,
            "checkpoint_path": self.metadata.checkpoint_path,
            "checkpoint_sha256": self.metadata.checkpoint_sha256,
            "trained_on": self.metadata.trained_on,
            "notes": self.metadata.notes,
        }
        if dataset_name is not None:
            meta["is_zero_shot"] = self.metadata.is_zero_shot_for(dataset_name)
        return meta


def create_estimator(
    config_path: str | Path,
    *,
    variant: str | None = None,
    device: str = "auto",
    precision: str = "fp32",
    paths: PathsConfig | None = None,
    allow_cpu_fallback: bool = True,
    param_overrides: dict[str, Any] | None = None,
) -> BaseFlowEstimator:
    """Factory instantiating an estimator from a YAML method specification."""
    from flowbench.config import deep_merge
    from flowbench.device import resolve_device
    from flowbench.methods.classical.dis import DISEstimator
    from flowbench.methods.classical.farneback import FarnebackEstimator
    from flowbench.methods.deep.pwc_net import PWCNetEstimator
    from flowbench.methods.deep.raft import RAFTEstimator
    from flowbench.methods.hybrid.estimator import HybridDISCNNEstimator

    cfg = load_method_config(config_path, variant=variant)
    params = deep_merge(cfg["params"], param_overrides or {})
    name = str(cfg["name"]).lower()
    resolved_dev: torch.device = resolve_device(device, allow_cpu_fallback=allow_cpu_fallback)

    if name == "farneback":
        return FarnebackEstimator(params=params, variant=variant)
    if name == "dis":
        return DISEstimator(params=params, variant=variant)
    if name == "raft":
        return RAFTEstimator(
            params=params,
            device=resolved_dev,
            precision=precision,
            variant=variant,
            weights_root=paths.weights_root if paths else None,
        )
    if name == "pwc_net":
        return PWCNetEstimator(
            params=params,
            device=resolved_dev,
            precision=precision,
            variant=variant,
            weights_root=paths.weights_root if paths else None,
        )
    if name == "hybrid_dis_cnn":
        return HybridDISCNNEstimator(
            params=params,
            device=resolved_dev,
            precision=precision,
            variant=variant,
            weights_root=paths.weights_root if paths else None,
        )
    raise ConfigValidationError(f"Unsupported estimator name '{name}' in '{config_path}'.")
