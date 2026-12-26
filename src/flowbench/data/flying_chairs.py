"""FlyingChairs dataset adapter using the official train/val split file."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flowbench.data.base import BaseFlowDataset, FlowSample
from flowbench.exceptions import DatasetFormatError
from flowbench.io.flow_io import read_flo
from flowbench.io.images import load_image_rgb, validate_image_pair


@dataclass(frozen=True)
class _ChairsEntry:
    sample_id: str
    img1_path: Path
    img2_path: Path
    flo_path: Path


class FlyingChairsDataset(BaseFlowDataset):
    """Lazy FlyingChairs loader supporting official `1=train, 2=val` split file."""

    name = "flying_chairs"

    def __init__(
        self,
        root: str | Path,
        *,
        split_file: str | Path | None = None,
        split: str = "train",
        train_label: int = 1,
        val_label: int = 2,
        max_samples: int | None = None,
    ) -> None:
        if split not in ("train", "val", "all"):
            raise DatasetFormatError(
                f"FlyingChairs split must be 'train', 'val', or 'all', got '{split}'."
            )
        self.root = Path(root)
        self.split = split
        self.split_file = Path(split_file) if split_file is not None else None

        if not self.root.is_dir():
            raise DatasetFormatError(f"FlyingChairs data directory not found: {self.root}")

        flo_files = sorted(self.root.glob("*_flow.flo"))
        if not flo_files:
            raise DatasetFormatError(f"No '*_flow.flo' files found under {self.root}")

        split_labels: list[int] | None = None
        if split in ("train", "val"):
            if self.split_file is None or not self.split_file.is_file():
                raise DatasetFormatError(
                    f"FlyingChairs split file required for split='{split}': {self.split_file}"
                )
            with self.split_file.open("r", encoding="utf-8") as handle:
                split_labels = [int(line.strip()) for line in handle if line.strip()]
            if len(split_labels) != len(flo_files):
                raise DatasetFormatError(
                    f"Split file length ({len(split_labels)}) does not match "
                    f"number of flow files ({len(flo_files)})."
                )

        target_label = train_label if split == "train" else val_label
        entries: list[_ChairsEntry] = []
        for idx, flo_path in enumerate(flo_files):
            if split_labels is not None and split_labels[idx] != target_label:
                continue
            sample_id = flo_path.name.replace("_flow.flo", "")
            img1_path = self.root / f"{sample_id}_img1.ppm"
            img2_path = self.root / f"{sample_id}_img2.ppm"
            if not img1_path.is_file() or not img2_path.is_file():
                raise DatasetFormatError(
                    f"Missing FlyingChairs images for {sample_id}: {img1_path}, {img2_path}"
                )
            entries.append(
                _ChairsEntry(
                    sample_id=sample_id,
                    img1_path=img1_path,
                    img2_path=img2_path,
                    flo_path=flo_path,
                )
            )

        if not entries:
            raise DatasetFormatError(
                f"No FlyingChairs entries matched split='{split}' under {self.root}."
            )
        if max_samples is not None:
            entries = entries[:max_samples]
        self._entries = entries

    def __len__(self) -> int:
        return len(self._entries)

    def __getitem__(self, index: int) -> FlowSample:
        entry = self._entries[index]
        img1 = load_image_rgb(entry.img1_path)
        img2 = load_image_rgb(entry.img2_path)
        validate_image_pair(img1, img2)
        flow_gt, valid_mask = read_flo(entry.flo_path)
        return FlowSample(
            sample_id=entry.sample_id,
            dataset=self.name,
            sequence=entry.sample_id,
            img1=img1,
            img2=img2,
            flow_gt=flow_gt,
            valid_mask=valid_mask,
            meta={"split": self.split, "flo_path": str(entry.flo_path)},
        )

    def manifest_summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "split": self.split,
            "root": str(self.root),
            "split_file": str(self.split_file) if self.split_file else None,
            "num_samples": len(self._entries),
        }
