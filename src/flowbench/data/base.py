"""Base dataset protocol and sample dataclass."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class FlowSample:
    """Canonical lazy-loaded optical flow sample."""

    sample_id: str
    dataset: str
    sequence: str
    img1: np.ndarray              # uint8 RGB (H, W, 3)
    img2: np.ndarray              # uint8 RGB (H, W, 3)
    flow_gt: np.ndarray           # float32 (H, W, 2), native pixels
    valid_mask: np.ndarray        # bool (H, W), True = valid GT
    occ_mask: np.ndarray | None = None    # bool (H, W), True = occluded (Sintel)
    valid_noc: np.ndarray | None = None   # bool (H, W), True = valid non-occluded (KITTI)
    fg_mask: np.ndarray | None = None     # bool (H, W), True = foreground dynamic obj (KITTI)
    meta: dict[str, Any] = field(default_factory=dict)


class BaseFlowDataset(ABC):
    """Abstract base class for lazy optical flow datasets (low-RAM friendly)."""

    name: str
    split: str

    @abstractmethod
    def __len__(self) -> int:
        """Return total number of frame pairs."""

    @abstractmethod
    def __getitem__(self, index: int) -> FlowSample:
        """Load one sample lazily from disk."""

    @abstractmethod
    def manifest_summary(self) -> dict[str, Any]:
        """Return lightweight metadata (count, split, sequences, root) for run manifests."""


def build_dataset(
    name: str,
    data_root: str | Path,
    datasets_cfg: dict[str, Any],
    *,
    split: str = "all",
    max_samples: int | None = None,
    start_index: int = 0,
    exclude_sample_ids: set[str] | list[str] | tuple[str, ...] | None = None,
) -> BaseFlowDataset:
    """Instantiate a dataset adapter from `configs/datasets.yaml`."""
    from flowbench.data.flying_chairs import FlyingChairsDataset
    from flowbench.data.kitti import KITTI2015Dataset
    from flowbench.data.sintel import SintelDataset
    from flowbench.exceptions import ConfigValidationError

    registry = datasets_cfg.get("datasets", datasets_cfg)
    if name not in registry:
        known = ", ".join(sorted(registry.keys()))
        raise ConfigValidationError(f"Unknown dataset '{name}'. Known datasets: {known}.")

    cfg = registry[name]
    root = Path(data_root) / cfg["subdir"]

    if name in ("sintel_clean", "sintel_final"):
        return SintelDataset(
            root=root,
            pass_name=cfg.get("pass_name", "clean" if "clean" in name else "final"),
            split=split,
            val_sequences=cfg.get("val_sequences"),
            max_samples=max_samples,
        )
    if name == "kitti_2015":
        return KITTI2015Dataset(
            root=root,
            split=split,
            max_samples=max_samples,
        )
    if name == "flying_chairs":
        split_file = Path(data_root) / cfg["split_file"]
        return FlyingChairsDataset(
            root=root,
            split_file=split_file,
            split=split,
            train_label=int(cfg.get("train_label", 1)),
            val_label=int(cfg.get("val_label", 2)),
            start_index=start_index,
            max_samples=max_samples,
            exclude_sample_ids=exclude_sample_ids,
        )
    raise ConfigValidationError(f"No dataset adapter implemented for '{name}'.")
