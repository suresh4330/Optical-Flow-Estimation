"""Safe FlyingChairs archive extraction & official split validation utilities.

Designed for Google Colab local SSD (`/content/FlyingChairs.zip` -> `/content/datasets/FlyingChairs_release`).
Never downloads the ~30.63 GB archive itself.
"""

from __future__ import annotations

import logging
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from flowbench.data.flying_chairs import OFFICIAL_SPLIT_URL
from flowbench.exceptions import DatasetFormatError

logger = logging.getLogger(__name__)


def _classify_zip_member(member_name: str) -> tuple[str, str] | None:
    """Map archive member path to `('data', filename)` or `('split', filename)`."""
    normalized = member_name.replace("\\", "/")
    if normalized.endswith("/") or "__MACOSX" in normalized:
        return None
    filename = Path(normalized).name
    if filename == "FlyingChairs_train_val.txt":
        return "split", filename
    if filename.endswith(("_img1.ppm", "_img2.ppm", "_flow.flo")):
        return "data", filename
    return None


def inspect_flying_chairs_zip(zip_path: str | Path) -> dict[str, Any]:
    """Inspect a FlyingChairs ZIP archive without extracting it."""
    archive = Path(zip_path)
    if not archive.is_file():
        raise DatasetFormatError(f"FlyingChairs archive not found: {archive}")

    with zipfile.ZipFile(archive, "r") as zf:
        infos = zf.infolist()
        n_img1 = n_img2 = n_flo = 0
        has_split = False
        total_uncompressed = 0
        sample_prefixes: set[str] = set()
        for info in infos:
            classified = _classify_zip_member(info.filename)
            if classified is None:
                continue
            kind, fname = classified
            total_uncompressed += info.file_size
            if kind == "split":
                has_split = True
            elif fname.endswith("_img1.ppm"):
                n_img1 += 1
            elif fname.endswith("_img2.ppm"):
                n_img2 += 1
            elif fname.endswith("_flow.flo"):
                n_flo += 1
            if len(sample_prefixes) < 3:
                parent = str(Path(info.filename.replace("\\", "/")).parent)
                sample_prefixes.add(parent)

    return {
        "zip_path": str(archive),
        "zip_size_gb": round(archive.stat().st_size / 1e9, 2),
        "uncompressed_size_gb": round(total_uncompressed / 1e9, 2),
        "img1_count": n_img1,
        "img2_count": n_img2,
        "flow_count": n_flo,
        "has_split_file": has_split,
        "sample_prefixes": sorted(sample_prefixes),
    }


def prepare_flying_chairs_from_zip(
    zip_path: str | Path,
    output_dir: str | Path,
    *,
    split_file_path: str | Path | None = None,
    download_split_file: bool = False,
    overwrite: bool = False,
    check_free_space: bool = True,
    remove_zip_after_verify: bool = False,
) -> dict[str, Any]:
    """Extract FlyingChairs ZIP into `<output_dir>/{data/, FlyingChairs_train_val.txt}` and verify."""
    archive = Path(zip_path)
    out_root = Path(output_dir)
    data_dir = out_root / "data"
    split_dst = out_root / "FlyingChairs_train_val.txt"

    report = inspect_flying_chairs_zip(archive)
    if report["flow_count"] == 0:
        raise DatasetFormatError(
            f"No '*_flow.flo' entries found inside FlyingChairs archive '{archive}'."
        )

    out_root.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    if check_free_space:
        free_bytes = shutil.disk_usage(out_root).free
        needed_bytes = int(report["uncompressed_size_gb"] * 1e9 * 1.05)
        if free_bytes < needed_bytes:
            raise DatasetFormatError(
                f"Insufficient disk space at '{out_root}': "
                f"free={free_bytes / 1e9:.2f} GB, estimated needed={needed_bytes / 1e9:.2f} GB. "
                "Free disk space or extract to a larger local SSD volume (never 15 GB free Google Drive)."
            )

    extracted = 0
    skipped = 0
    with zipfile.ZipFile(archive, "r") as zf:
        for info in zf.infolist():
            classified = _classify_zip_member(info.filename)
            if classified is None:
                continue
            kind, fname = classified
            target = (split_dst if kind == "split" else data_dir / fname)
            if target.is_file() and not overwrite and target.stat().st_size == info.file_size:
                skipped += 1
                continue
            with zf.open(info, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            extracted += 1

    # Optionally copy or download ONLY the tiny (~45 KB) official split file if absent.
    if split_file_path is not None:
        src_split = Path(split_file_path)
        if not src_split.is_file():
            raise DatasetFormatError(f"Provided split file does not exist: {src_split}")
        shutil.copy2(src_split, split_dst)
    elif not split_dst.is_file() and download_split_file:
        logger.info("Downloading official FlyingChairs split file (~45 KB) from %s", OFFICIAL_SPLIT_URL)
        urllib.request.urlretrieve(OFFICIAL_SPLIT_URL, str(split_dst))

    img1_count = sum(1 for _ in data_dir.glob("*_img1.ppm"))
    img2_count = sum(1 for _ in data_dir.glob("*_img2.ppm"))
    flow_count = sum(1 for _ in data_dir.glob("*_flow.flo"))
    if not (img1_count == img2_count == flow_count) or flow_count == 0:
        raise DatasetFormatError(
            f"FlyingChairs extraction count mismatch under '{data_dir}': "
            f"img1={img1_count}, img2={img2_count}, flow={flow_count}."
        )

    split_report: dict[str, Any] = {"split_file_present": split_dst.is_file()}
    if split_dst.is_file():
        labels = [int(line.strip()) for line in split_dst.read_text(encoding="utf-8").splitlines() if line.strip()]
        invalid = sorted(set(labels) - {1, 2})
        if invalid:
            raise DatasetFormatError(f"Invalid labels {invalid} in '{split_dst}'.")
        if len(labels) != flow_count:
            raise DatasetFormatError(
                f"Split file length ({len(labels)}) != extracted flow count ({flow_count})."
            )
        split_report.update(
            {
                "split_file": str(split_dst),
                "train_count": sum(1 for v in labels if v == 1),
                "val_count": sum(1 for v in labels if v == 2),
                "total_labels": len(labels),
            }
        )
    else:
        logger.warning(
            "FlyingChairs_train_val.txt not found inside archive or at '%s'. "
            "Pass --download-split-file or download manually from %s",
            split_dst,
            OFFICIAL_SPLIT_URL,
        )

    removed_zip = False
    if remove_zip_after_verify and split_dst.is_file():
        archive.unlink()
        removed_zip = True
        logger.info("Removed archive %s after full verification.", archive)

    return {
        "output_dir": str(out_root),
        "data_dir": str(data_dir),
        "extracted_files": extracted,
        "skipped_existing_files": skipped,
        "img1_count": img1_count,
        "img2_count": img2_count,
        "flow_count": flow_count,
        "split": split_report,
        "removed_zip": removed_zip,
    }
