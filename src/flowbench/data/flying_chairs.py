"""FlyingChairs dataset adapter using the official train/val split file."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flowbench.data.base import BaseFlowDataset, FlowSample
from flowbench.exceptions import DatasetFormatError
from flowbench.io.flow_io import read_flo
from flowbench.io.images import load_image_rgb, validate_image_pair

OFFICIAL_SPLIT_URL = (
    "https://lmb.informatik.uni-freiburg.de/resources/datasets/"
    "FlyingChairs/FlyingChairs_train_val.txt"
)


@dataclass(frozen=True)
class _ChairsEntry:
    sample_id: str
    img1_path: Path
    img2_path: Path
    flo_path: Path


def load_sample_ids_file(path: str | Path) -> list[str]:
    """Read newline-delimited sample IDs (ignoring blank lines and `#` comments)."""
    id_path = Path(path)
    if not id_path.is_file():
        raise DatasetFormatError(f"Sample ID exclusion file not found: {id_path}")
    ids: list[str] = []
    with id_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line and not line.startswith("#"):
                ids.append(line)
    return ids


class FlyingChairsDataset(BaseFlowDataset):
    """Lazy FlyingChairs loader supporting official `1=train, 2=val` split and deterministic slicing."""

    name = "flying_chairs"

    def __init__(
        self,
        root: str | Path,
        *,
        split_file: str | Path | None = None,
        split: str = "train",
        train_label: int = 1,
        val_label: int = 2,
        start_index: int = 0,
        max_samples: int | None = None,
        exclude_sample_ids: set[str] | list[str] | tuple[str, ...] | None = None,
    ) -> None:
        if split not in ("train", "val", "all"):
            raise DatasetFormatError(
                f"FlyingChairs split must be 'train', 'val', or 'all', got '{split}'."
            )
        if start_index < 0:
            raise DatasetFormatError(f"start_index must be >= 0, got {start_index}.")
        if max_samples is not None and max_samples < 0:
            raise DatasetFormatError(f"max_samples must be >= 0, got {max_samples}.")

        self.root = Path(root)
        self.split = split
        self.start_index = int(start_index)
        if split_file is not None:
            self.split_file: Path | None = Path(split_file)
        else:
            candidate = self.root.parent / "FlyingChairs_train_val.txt"
            self.split_file = candidate if candidate.is_file() else None

        if not self.root.is_dir():
            raise DatasetFormatError(f"FlyingChairs data directory not found: {self.root}")

        flo_files = sorted(self.root.glob("*_flow.flo"))
        if not flo_files:
            raise DatasetFormatError(f"No '*_flow.flo' files found under {self.root}")

        self._total_available = len(flo_files)
        self._train_split_count: int | None = None
        self._val_split_count: int | None = None

        split_labels: list[int] | None = None
        if split in ("train", "val") or (self.split_file is not None and self.split_file.is_file()):
            if split in ("train", "val") and (
                self.split_file is None or not self.split_file.is_file()
            ):
                raise DatasetFormatError(
                    f"FlyingChairs split file required for split='{split}': {self.split_file}. "
                    f"Download from {OFFICIAL_SPLIT_URL} or run "
                    "`python scripts/prepare_flying_chairs.py --download-split-file`."
                )
            if self.split_file is not None and self.split_file.is_file():
                with self.split_file.open("r", encoding="utf-8") as handle:
                    raw_lines = [line.strip() for line in handle if line.strip()]
                try:
                    split_labels = [int(line) for line in raw_lines]
                except ValueError as exc:
                    raise DatasetFormatError(
                        f"Non-integer entry in FlyingChairs split file '{self.split_file}': {exc}"
                    ) from exc

                invalid_vals = sorted(set(split_labels) - {train_label, val_label})
                if invalid_vals:
                    raise DatasetFormatError(
                        f"Unexpected split labels {invalid_vals} in '{self.split_file}'; "
                        f"expected only {train_label} (train) and {val_label} (val)."
                    )
                if len(split_labels) != len(flo_files):
                    raise DatasetFormatError(
                        f"Split file length ({len(split_labels)}) does not match "
                        f"number of flow files ({len(flo_files)})."
                    )
                self._train_split_count = sum(1 for v in split_labels if v == train_label)
                self._val_split_count = sum(1 for v in split_labels if v == val_label)

        target_label = train_label if split == "train" else val_label
        entries: list[_ChairsEntry] = []
        for idx, flo_path in enumerate(flo_files):
            if split in ("train", "val") and split_labels is not None:
                if split_labels[idx] != target_label:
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

        self._excluded_count = 0
        if exclude_sample_ids:
            excl = set(exclude_sample_ids)
            before = len(entries)
            entries = [e for e in entries if e.sample_id not in excl]
            self._excluded_count = before - len(entries)

        if self.start_index > 0:
            entries = entries[self.start_index :]
        if max_samples is not None:
            entries = entries[:max_samples]

        if not entries:
            raise DatasetFormatError(
                f"No FlyingChairs entries matched split='{split}' "
                f"(start_index={self.start_index}, excluded={self._excluded_count}) under {self.root}."
            )
        self._entries = entries

    def sample_ids(self) -> list[str]:
        """Return exact ordered list of sample IDs in this dataset view."""
        return [entry.sample_id for entry in self._entries]

    def sample_ids_sha256(self) -> str:
        """Return deterministic SHA-256 digest of the ordered sample ID list."""
        payload = "\n".join(self.sample_ids()).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def __len__(self) -> int:
        return len(self._entries)

    def __getitem__(self, index: int) -> FlowSample:
        entry = self._entries[index]
        img1 = load_image_rgb(entry.img1_path)
        img2 = load_image_rgb(entry.img2_path)
        validate_image_pair(img1, img2)
        flow_gt, valid_mask = read_flo(entry.flo_path)
        if flow_gt.shape[:2] != img1.shape[:2]:
            raise DatasetFormatError(
                f"FlyingChairs shape mismatch for {entry.sample_id}: "
                f"img={img1.shape[:2]} vs flow={flow_gt.shape[:2]}"
            )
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
            "start_index": self.start_index,
            "excluded_count": self._excluded_count,
            "num_samples": len(self._entries),
            "first_sample_id": self._entries[0].sample_id,
            "last_sample_id": self._entries[-1].sample_id,
            "sample_ids_sha256": self.sample_ids_sha256(),
            "total_available_pairs": self._total_available,
            "train_split_count": self._train_split_count,
            "val_split_count": self._val_split_count,
        }
