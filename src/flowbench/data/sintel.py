"""MPI-Sintel dataset adapter with strict sequence-level splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flowbench.data.base import BaseFlowDataset, FlowSample
from flowbench.exceptions import DatasetFormatError
from flowbench.io.flow_io import read_flo, read_mask_png
from flowbench.io.images import load_image_rgb, validate_image_pair

DEFAULT_SINTEL_VAL_SEQUENCES: tuple[str, ...] = (
    "alley_1",
    "ambush_5",
    "bamboo_2",
    "market_6",
    "temple_2",
)


@dataclass(frozen=True)
class _SintelEntry:
    sample_id: str
    sequence: str
    img1_path: Path
    img2_path: Path
    flo_path: Path
    occ_path: Path | None
    invalid_path: Path | None


class SintelDataset(BaseFlowDataset):
    """Lazy MPI-Sintel adapter supporting `clean`/`final` passes and sequence splits.

    Mask convention verified for MPI-Sintel training data:
      - `occlusions/*.png`: nonzero (`255`) denotes occluded pixels.
      - `invalid/*.png`: nonzero (`255`) denotes invalid GT pixels.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        pass_name: str = "clean",
        split: str = "all",
        val_sequences: list[str] | tuple[str, ...] | None = None,
        max_samples: int | None = None,
    ) -> None:
        if pass_name not in ("clean", "final"):
            raise DatasetFormatError(f"Sintel pass must be 'clean' or 'final', got '{pass_name}'.")
        if split not in ("train", "val", "all"):
            raise DatasetFormatError(f"Sintel split must be 'train', 'val', or 'all', got '{split}'.")

        self.root = Path(root)
        self.pass_name = pass_name
        self.name = f"sintel_{pass_name}"
        self.split = split
        self.val_sequences = set(val_sequences or DEFAULT_SINTEL_VAL_SEQUENCES)

        img_root = self.root / pass_name
        flow_root = self.root / "flow"
        occ_root = self.root / "occlusions"
        inv_root = self.root / "invalid"

        if not img_root.is_dir() or not flow_root.is_dir():
            raise DatasetFormatError(
                f"MPI-Sintel directories missing under {self.root}. Expected '{pass_name}/' and 'flow/'."
            )

        entries: list[_SintelEntry] = []
        for seq_dir in sorted(p for p in flow_root.iterdir() if p.is_dir()):
            seq_name = seq_dir.name
            if split == "train" and seq_name in self.val_sequences:
                continue
            if split == "val" and seq_name not in self.val_sequences:
                continue

            flo_files = sorted(seq_dir.glob("*.flo"))
            for flo_path in flo_files:
                stem = flo_path.stem  # e.g., frame_0001
                parts = stem.split("_")
                if len(parts) < 2 or not parts[-1].isdigit():
                    raise DatasetFormatError(f"Unexpected Sintel filename format: {flo_path.name}")
                frame_idx = int(parts[-1])
                prefix = "_".join(parts[:-1])
                width = len(parts[-1])
                img1_path = img_root / seq_name / f"{prefix}_{frame_idx:0{width}d}.png"
                img2_path = img_root / seq_name / f"{prefix}_{frame_idx + 1:0{width}d}.png"
                if not img1_path.is_file() or not img2_path.is_file():
                    raise DatasetFormatError(
                        f"Missing paired Sintel images for {flo_path}: {img1_path}, {img2_path}"
                    )
                occ_cand = occ_root / seq_name / f"{stem}.png"
                inv_cand = inv_root / seq_name / f"{stem}.png"
                entries.append(
                    _SintelEntry(
                        sample_id=f"{seq_name}__{stem}",
                        sequence=seq_name,
                        img1_path=img1_path,
                        img2_path=img2_path,
                        flo_path=flo_path,
                        occ_path=occ_cand if occ_cand.is_file() else None,
                        invalid_path=inv_cand if inv_cand.is_file() else None,
                    )
                )

        if not entries:
            raise DatasetFormatError(
                f"No MPI-Sintel entries found under {self.root} (pass={pass_name}, split={split})."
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
        if flow_gt.shape[:2] != img1.shape[:2]:
            raise DatasetFormatError(
                f"Sintel shape mismatch for {entry.sample_id}: "
                f"img={img1.shape[:2]} vs flow={flow_gt.shape[:2]}"
            )

        if entry.invalid_path is not None:
            is_invalid = read_mask_png(entry.invalid_path, nonzero_is_true=True)
            valid_mask = valid_mask & (~is_invalid)

        occ_mask = (
            read_mask_png(entry.occ_path, nonzero_is_true=True)
            if entry.occ_path is not None
            else None
        )
        return FlowSample(
            sample_id=entry.sample_id,
            dataset=self.name,
            sequence=entry.sequence,
            img1=img1,
            img2=img2,
            flow_gt=flow_gt,
            valid_mask=valid_mask,
            occ_mask=occ_mask,
            meta={
                "pass": self.pass_name,
                "split": self.split,
                "flo_path": str(entry.flo_path),
            },
        )

    def manifest_summary(self) -> dict[str, Any]:
        sequences = sorted({e.sequence for e in self._entries})
        return {
            "name": self.name,
            "split": self.split,
            "root": str(self.root),
            "num_samples": len(self._entries),
            "num_sequences": len(sequences),
            "sequences": sequences,
            "val_sequences_configured": sorted(self.val_sequences),
        }
