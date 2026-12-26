"""Safe FlyingChairs download-resume, integrity check, extraction & split validation.

Designed for Google Colab local SSD (`/content/FlyingChairs.zip` -> `/content/datasets/FlyingChairs_release`).
Never downloads the ~30.63 GB archive automatically unless explicitly invoked with `--resume-download`.
"""

from __future__ import annotations

import logging
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

from flowbench.data.flying_chairs import OFFICIAL_SPLIT_URL
from flowbench.exceptions import DatasetFormatError
from flowbench.io.download import download_with_resume

logger = logging.getLogger(__name__)

OFFICIAL_FLYING_CHAIRS_ZIP_URL = (
    "https://lmb.informatik.uni-freiburg.de/data/FlyingChairs/FlyingChairs.zip"
)
EXPECTED_FLYING_CHAIRS_PAIRS = 22872
EXPECTED_FLYING_CHAIRS_TRAIN = 22232
EXPECTED_FLYING_CHAIRS_VAL = 640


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


def is_flying_chairs_extracted(
    output_dir: str | Path,
    *,
    expected_pairs: int = EXPECTED_FLYING_CHAIRS_PAIRS,
) -> dict[str, Any]:
    """Fast idempotency check confirming whether FlyingChairs is already extracted and valid."""
    out_root = Path(output_dir)
    data_dir = out_root / "data"
    split_file = out_root / "FlyingChairs_train_val.txt"
    if not data_dir.is_dir():
        return {"ready": False, "reason": f"Missing directory: {data_dir}", "flow_count": 0}

    n_img1 = sum(1 for _ in data_dir.glob("*_img1.ppm"))
    n_img2 = sum(1 for _ in data_dir.glob("*_img2.ppm"))
    n_flo = sum(1 for _ in data_dir.glob("*_flow.flo"))
    split_ok = False
    train_count = val_count = None
    if split_file.is_file():
        try:
            labels = [int(x.strip()) for x in split_file.read_text(encoding="utf-8").splitlines() if x.strip()]
            if len(labels) == n_flo and set(labels).issubset({1, 2}):
                train_count = sum(1 for v in labels if v == 1)
                val_count = sum(1 for v in labels if v == 2)
                split_ok = True
        except ValueError:
            split_ok = False

    counts_ok = (n_img1 == n_img2 == n_flo == expected_pairs)
    ready = counts_ok and split_ok
    return {
        "ready": ready,
        "output_dir": str(out_root),
        "img1_count": n_img1,
        "img2_count": n_img2,
        "flow_count": n_flo,
        "split_file_ok": split_ok,
        "train_count": train_count,
        "val_count": val_count,
        "expected_pairs": expected_pairs,
    }


def verify_zip_integrity(
    zip_path: str | Path,
    *,
    check_crc: bool = True,
) -> dict[str, Any]:
    """Verify ZIP central directory readability and (optionally) full member CRC checksums."""
    archive = Path(zip_path)
    if not archive.is_file():
        raise DatasetFormatError(f"ZIP archive not found: {archive}")
    size_bytes = archive.stat().st_size
    if size_bytes == 0:
        raise DatasetFormatError(f"ZIP archive is empty (0 bytes): {archive}")

    try:
        with zipfile.ZipFile(archive, "r") as zf:
            infos = zf.infolist()
            bad_member = zf.testzip() if check_crc else None
    except (zipfile.BadZipFile, OSError, EOFError) as exc:
        raise DatasetFormatError(
            f"ZIP archive '{archive}' ({size_bytes / 1e9:.2f} GB) is incomplete or corrupted: {exc}. "
            "Resume download via HTTP Range before attempting extraction."
        ) from exc

    if bad_member is not None:
        raise DatasetFormatError(
            f"ZIP CRC integrity check failed on member '{bad_member}' in '{archive}'. "
            "Do not extract; resume or re-download the archive."
        )
    return {
        "zip_path": str(archive),
        "zip_size_gb": round(size_bytes / 1e9, 2),
        "member_count": len(infos),
        "crc_verified": check_crc,
        "ok": True,
    }


def inspect_flying_chairs_zip(zip_path: str | Path) -> dict[str, Any]:
    """Inspect a FlyingChairs ZIP archive without extracting it."""
    archive = Path(zip_path)
    if not archive.is_file():
        raise DatasetFormatError(f"FlyingChairs archive not found: {archive}")

    try:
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
    except (zipfile.BadZipFile, EOFError, OSError) as exc:
        raise DatasetFormatError(
            f"FlyingChairs ZIP '{archive}' ({archive.stat().st_size / 1e9:.2f} GB) is incomplete or invalid: {exc}"
        ) from exc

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
    verify_crc: bool = True,
    expected_pairs: int | None = None,
    remove_zip_after_verify: bool = False,
) -> dict[str, Any]:
    """Verify ZIP integrity, extract FlyingChairs into `<output_dir>/{data/, split}`, and check counts."""
    archive = Path(zip_path)
    out_root = Path(output_dir)
    data_dir = out_root / "data"
    split_dst = out_root / "FlyingChairs_train_val.txt"

    # 1. Verify archive integrity BEFORE inspecting/extracting a single file.
    integrity = verify_zip_integrity(archive, check_crc=verify_crc)

    report = inspect_flying_chairs_zip(archive)
    if report["flow_count"] == 0:
        raise DatasetFormatError(
            f"No '*_flow.flo' entries found inside FlyingChairs archive '{archive}'."
        )
    if expected_pairs is not None and report["flow_count"] != expected_pairs:
        raise DatasetFormatError(
            f"Expected {expected_pairs} flow files in '{archive}', found {report['flow_count']}."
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
        members: list[tuple[zipfile.ZipInfo, str, str]] = []
        for info in zf.infolist():
            classified = _classify_zip_member(info.filename)
            if classified is None:
                continue
            kind, fname = classified
            members.append((info, kind, fname))
        total_members = len(members)
        t_last_log = time.monotonic()
        for idx, (info, kind, fname) in enumerate(members, start=1):
            target = (split_dst if kind == "split" else data_dir / fname)
            if target.is_file() and not overwrite and target.stat().st_size == info.file_size:
                skipped += 1
            else:
                with zf.open(info, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                extracted += 1
            now = time.monotonic()
            if idx == total_members or idx % 2000 == 0 or (now - t_last_log) >= 15.0:
                logger.info(
                    "Extracting FlyingChairs: %d/%d files (%.1f%%; extracted=%d, skipped=%d)",
                    idx,
                    total_members,
                    100.0 * idx / max(total_members, 1),
                    extracted,
                    skipped,
                )
                t_last_log = now

    # Optionally copy or download ONLY the tiny (~45 KB) official split file if absent.
    if split_file_path is not None:
        src_split = Path(split_file_path)
        if not src_split.is_file():
            raise DatasetFormatError(f"Provided split file does not exist: {src_split}")
        shutil.copy2(src_split, split_dst)
    elif not split_dst.is_file() and download_split_file:
        logger.info("Downloading official FlyingChairs split file (~45 KB) from %s", OFFICIAL_SPLIT_URL)
        download_with_resume(OFFICIAL_SPLIT_URL, split_dst, use_part_suffix=True, check_free_space=False)

    img1_count = sum(1 for _ in data_dir.glob("*_img1.ppm"))
    img2_count = sum(1 for _ in data_dir.glob("*_img2.ppm"))
    flow_count = sum(1 for _ in data_dir.glob("*_flow.flo"))
    if not (img1_count == img2_count == flow_count) or flow_count == 0:
        raise DatasetFormatError(
            f"FlyingChairs extraction count mismatch under '{data_dir}': "
            f"img1={img1_count}, img2={img2_count}, flow={flow_count}."
        )
    if expected_pairs is not None and flow_count != expected_pairs:
        raise DatasetFormatError(
            f"Extracted pair count ({flow_count}) != expected ({expected_pairs})."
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
        "integrity": integrity,
        "extracted_files": extracted,
        "skipped_existing_files": skipped,
        "img1_count": img1_count,
        "img2_count": img2_count,
        "flow_count": flow_count,
        "split": split_report,
        "removed_zip": removed_zip,
    }
