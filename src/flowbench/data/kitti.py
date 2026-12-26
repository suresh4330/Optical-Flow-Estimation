"""KITTI Flow 2015 dataset adapter (sparse 16-bit PNG GT + noc/occ/obj_map)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flowbench.data.base import BaseFlowDataset, FlowSample
from flowbench.exceptions import DatasetFormatError
from flowbench.io.flow_io import read_kitti_flow_png, read_mask_png
from flowbench.io.images import load_image_rgb, validate_image_pair


@dataclass(frozen=True)
class _KITTIEntry:
    sample_id: str
    img1_path: Path
    img2_path: Path
    flow_occ_path: Path
    flow_noc_path: Path | None
    obj_map_path: Path | None


class KITTI2015Dataset(BaseFlowDataset):
    """Lazy KITTI Flow 2015 training-set adapter for native-resolution evaluation."""

    name = "kitti_2015"

    def __init__(
        self,
        root: str | Path,
        *,
        split: str = "all",
        max_samples: int | None = None,
    ) -> None:
        if split not in ("all", "eval"):
            raise DatasetFormatError(
                f"KITTI 2015 is reserved for evaluation only; got split='{split}'."
            )
        self.root = Path(root)
        self.split = split

        img_dir = self.root / "image_2"
        occ_dir = self.root / "flow_occ"
        noc_dir = self.root / "flow_noc"
        obj_dir = self.root / "obj_map"

        if not img_dir.is_dir() or not occ_dir.is_dir():
            raise DatasetFormatError(
                f"KITTI 2015 directories missing under {self.root}. "
                "Expected 'image_2/' and 'flow_occ/'."
            )

        entries: list[_KITTIEntry] = []
        for flow_path in sorted(occ_dir.glob("*_10.png")):
            sample_id = flow_path.stem.replace("_10", "")
            img1_path = img_dir / f"{sample_id}_10.png"
            img2_path = img_dir / f"{sample_id}_11.png"
            if not img1_path.is_file() or not img2_path.is_file():
                raise DatasetFormatError(
                    f"Missing KITTI image pair for {flow_path.name}: {img1_path}, {img2_path}"
                )
            noc_cand = noc_dir / flow_path.name
            obj_cand = obj_dir / flow_path.name
            entries.append(
                _KITTIEntry(
                    sample_id=sample_id,
                    img1_path=img1_path,
                    img2_path=img2_path,
                    flow_occ_path=flow_path,
                    flow_noc_path=noc_cand if noc_cand.is_file() else None,
                    obj_map_path=obj_cand if obj_cand.is_file() else None,
                )
            )

        if not entries:
            raise DatasetFormatError(f"No KITTI 2015 flow pairs found under {occ_dir}.")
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

        flow_occ, valid_occ = read_kitti_flow_png(entry.flow_occ_path)
        if flow_occ.shape[:2] != img1.shape[:2]:
            raise DatasetFormatError(
                f"KITTI shape mismatch for {entry.sample_id}: "
                f"img={img1.shape[:2]} vs flow={flow_occ.shape[:2]}"
            )

        valid_noc = None
        if entry.flow_noc_path is not None:
            _, valid_noc = read_kitti_flow_png(entry.flow_noc_path)

        fg_mask = None
        if entry.obj_map_path is not None:
            # KITTI obj_map.png: 0 = background, >0 = foreground dynamic object ID.
            fg_mask = read_mask_png(entry.obj_map_path, nonzero_is_true=True)

        return FlowSample(
            sample_id=entry.sample_id,
            dataset=self.name,
            sequence=entry.sample_id,
            img1=img1,
            img2=img2,
            flow_gt=flow_occ,
            valid_mask=valid_occ,
            valid_noc=valid_noc,
            fg_mask=fg_mask,
            meta={"split": self.split, "flow_occ_path": str(entry.flow_occ_path)},
        )

    def manifest_summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "split": self.split,
            "root": str(self.root),
            "num_samples": len(self._entries),
            "has_noc_masks": any(e.flow_noc_path is not None for e in self._entries),
            "has_obj_maps": any(e.obj_map_path is not None for e in self._entries),
        }
