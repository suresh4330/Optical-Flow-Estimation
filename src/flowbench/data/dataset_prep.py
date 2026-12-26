"""Idempotent, CRC-verified preparation helpers for MPI-Sintel and KITTI Flow 2015.

Designed for ephemeral Colab local SSD (`/content/datasets/`). Never deletes partial archives
and never overwrites already-extracted valid datasets.
"""

from __future__ import annotations

import logging
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

from flowbench.data.flying_chairs_prep import verify_zip_integrity
from flowbench.exceptions import DatasetFormatError
from flowbench.io.download import download_with_resume, probe_remote_size

logger = logging.getLogger(__name__)

OFFICIAL_SINTEL_URLS: tuple[str, ...] = (
    "http://files.is.tue.mpg.de/sintel/MPI-Sintel-complete.zip",
    "http://sintel.cs.washington.edu/MPI-Sintel-complete.zip",
)
OFFICIAL_KITTI_2015_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_scene_flow.zip"

EXPECTED_SINTEL_PAIRS = 1041
EXPECTED_KITTI_2015_PAIRS = 200


def _safe_extract_member(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    target_root: Path,
    rel_parts: tuple[str, ...],
    *,
    overwrite: bool = False,
) -> bool:
    """Safely extract one ZIP member without allowing path traversal (`..`)."""
    if not rel_parts or any(part in ("..", "") for part in rel_parts):
        raise DatasetFormatError(f"Unsafe ZIP member path rejected: {info.filename!r}")
    root_resolved = target_root.resolve()
    target = (target_root / Path(*rel_parts)).resolve()
    if root_resolved != target and root_resolved not in target.parents:
        raise DatasetFormatError(f"ZIP member escapes target directory: {info.filename!r}")
    if target.is_file() and not overwrite and target.stat().st_size == info.file_size:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    with zf.open(info, "r") as src, target.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
    return True


def _strip_to_training_parts(member_name: str) -> tuple[str, ...] | None:
    """Keep only members inside `training/...` (skips unlabeled `test/` split to save SSD)."""
    normalized = member_name.replace("\\", "/")
    if normalized.endswith("/") or "__MACOSX" in normalized:
        return None
    parts = [p for p in normalized.split("/") if p]
    if "training" not in parts:
        return None
    idx = parts.index("training")
    rel = tuple(parts[idx:])
    return rel if len(rel) >= 2 else None


def is_sintel_extracted(
    output_dir: str | Path,
    *,
    min_pairs: int = EXPECTED_SINTEL_PAIRS,
) -> dict[str, Any]:
    """Check whether MPI-Sintel training clean, final, and flow data exist on disk."""
    train_root = Path(output_dir) / "training"
    clean_dir = train_root / "clean"
    final_dir = train_root / "final"
    flow_dir = train_root / "flow"
    occ_dir = train_root / "occlusions"
    inv_dir = train_root / "invalid"
    if not (clean_dir.is_dir() and final_dir.is_dir() and flow_dir.is_dir()):
        return {
            "ready": False,
            "output_dir": str(output_dir),
            "clean_present": clean_dir.is_dir(),
            "final_present": final_dir.is_dir(),
            "flow_present": flow_dir.is_dir(),
            "flow_count": 0,
        }
    flow_count = sum(1 for _ in flow_dir.rglob("*.flo"))
    clean_count = sum(1 for _ in clean_dir.rglob("*.png"))
    final_count = sum(1 for _ in final_dir.rglob("*.png"))
    ready = flow_count >= min_pairs and clean_count >= flow_count and final_count >= flow_count
    return {
        "ready": ready,
        "output_dir": str(output_dir),
        "flow_count": flow_count,
        "clean_png_count": clean_count,
        "final_png_count": final_count,
        "has_occlusions": occ_dir.is_dir(),
        "has_invalid": inv_dir.is_dir(),
        "expected_min_pairs": min_pairs,
    }


def is_kitti_extracted(
    output_dir: str | Path,
    *,
    min_pairs: int = EXPECTED_KITTI_2015_PAIRS,
) -> dict[str, Any]:
    """Check whether KITTI Flow 2015 training images and sparse flow GT exist on disk."""
    train_root = Path(output_dir) / "training"
    img_dir = train_root / "image_2"
    occ_dir = train_root / "flow_occ"
    noc_dir = train_root / "flow_noc"
    obj_dir = train_root / "obj_map"
    if not (img_dir.is_dir() and occ_dir.is_dir()):
        return {
            "ready": False,
            "output_dir": str(output_dir),
            "image_2_present": img_dir.is_dir(),
            "flow_occ_present": occ_dir.is_dir(),
            "flow_occ_count": 0,
        }
    occ_count = sum(1 for _ in occ_dir.glob("*_10.png"))
    img_count = sum(1 for _ in img_dir.glob("*.png"))
    ready = occ_count >= min_pairs and img_count >= occ_count * 2
    return {
        "ready": ready,
        "output_dir": str(output_dir),
        "flow_occ_count": occ_count,
        "image_2_png_count": img_count,
        "has_flow_noc": noc_dir.is_dir(),
        "has_obj_map": obj_dir.is_dir(),
        "expected_min_pairs": min_pairs,
    }


def _extract_training_subset_from_zip(
    zip_path: str | Path,
    output_dir: str | Path,
    *,
    allowed_subdirs: frozenset[str],
    verify_crc: bool = True,
    check_free_space: bool = True,
    overwrite: bool = False,
    log_interval_s: float = 15.0,
) -> dict[str, Any]:
    archive = Path(zip_path)
    out_root = Path(output_dir)
    integrity = verify_zip_integrity(archive, check_crc=verify_crc)

    with zipfile.ZipFile(archive, "r") as zf:
        selected: list[tuple[zipfile.ZipInfo, tuple[str, ...]]] = []
        total_bytes = 0
        for info in zf.infolist():
            rel = _strip_to_training_parts(info.filename)
            if rel is None or len(rel) < 2:
                continue
            if rel[1] not in allowed_subdirs:
                continue
            selected.append((info, rel))
            total_bytes += info.file_size

        if not selected:
            raise DatasetFormatError(
                f"No matching training entries ({sorted(allowed_subdirs)}) found in '{archive}'."
            )

        out_root.mkdir(parents=True, exist_ok=True)
        if check_free_space:
            free_bytes = shutil.disk_usage(out_root).free
            needed_bytes = int(total_bytes * 1.08)
            if free_bytes < needed_bytes:
                raise DatasetFormatError(
                    f"Insufficient disk space at '{out_root}': "
                    f"free={free_bytes / 1e9:.2f} GB, estimated needed={needed_bytes / 1e9:.2f} GB."
                )

        extracted = 0
        skipped = 0
        t_last = time.monotonic()
        total = len(selected)
        for idx, (info, rel) in enumerate(selected, start=1):
            did_write = _safe_extract_member(zf, info, out_root, rel, overwrite=overwrite)
            if did_write:
                extracted += 1
            else:
                skipped += 1
            now = time.monotonic()
            if idx == total or idx % 500 == 0 or (now - t_last) >= log_interval_s:
                logger.info(
                    "Extracting %s: %d/%d files (%.1f%%; extracted=%d, skipped=%d)",
                    archive.name,
                    idx,
                    total,
                    100.0 * idx / total,
                    extracted,
                    skipped,
                )
                t_last = now

    return {
        "zip_path": str(archive),
        "output_dir": str(out_root),
        "integrity": integrity,
        "extracted_files": extracted,
        "skipped_existing_files": skipped,
    }


def prepare_sintel_from_zip(
    zip_path: str | Path,
    output_dir: str | Path,
    *,
    verify_crc: bool = True,
    check_free_space: bool = True,
    overwrite: bool = False,
    min_pairs: int = EXPECTED_SINTEL_PAIRS,
    remove_zip_after_verify: bool = False,
) -> dict[str, Any]:
    """CRC-verify and extract MPI-Sintel training passes (`clean`, `final`, `flow`, masks)."""
    rep = _extract_training_subset_from_zip(
        zip_path,
        output_dir,
        allowed_subdirs=frozenset({"clean", "final", "flow", "occlusions", "invalid"}),
        verify_crc=verify_crc,
        check_free_space=check_free_space,
        overwrite=overwrite,
    )
    status = is_sintel_extracted(output_dir, min_pairs=min_pairs)
    if not status["ready"]:
        raise DatasetFormatError(f"MPI-Sintel extraction verification failed: {status}")
    rep["verification"] = status
    rep["removed_zip"] = False
    if remove_zip_after_verify:
        Path(zip_path).unlink()
        rep["removed_zip"] = True
    return rep


def prepare_kitti_from_zip(
    zip_path: str | Path,
    output_dir: str | Path,
    *,
    verify_crc: bool = True,
    check_free_space: bool = True,
    overwrite: bool = False,
    min_pairs: int = EXPECTED_KITTI_2015_PAIRS,
    remove_zip_after_verify: bool = False,
) -> dict[str, Any]:
    """CRC-verify and extract KITTI Flow 2015 training subset (`image_2`, `flow_*`, `obj_map`)."""
    rep = _extract_training_subset_from_zip(
        zip_path,
        output_dir,
        allowed_subdirs=frozenset({"image_2", "flow_occ", "flow_noc", "obj_map"}),
        verify_crc=verify_crc,
        check_free_space=check_free_space,
        overwrite=overwrite,
    )
    status = is_kitti_extracted(output_dir, min_pairs=min_pairs)
    if not status["ready"]:
        raise DatasetFormatError(f"KITTI 2015 extraction verification failed: {status}")
    rep["verification"] = status
    rep["removed_zip"] = False
    if remove_zip_after_verify:
        Path(zip_path).unlink()
        rep["removed_zip"] = True
    return rep


def _download_with_mirrors(
    urls: tuple[str, ...],
    zip_path: Path,
    *,
    max_retries: int = 15,
    backoff_s: float = 2.0,
    max_backoff_s: float = 60.0,
    timeout_s: int = 120,
    check_free_space: bool = True,
) -> dict[str, Any]:
    last_err: Exception | None = None
    for url in urls:
        probe = probe_remote_size(url, timeout_s=min(timeout_s, 30))
        remote_bytes = probe.get("total_bytes")
        local_bytes = zip_path.stat().st_size if zip_path.is_file() else 0
        if zip_path.is_file() and remote_bytes is not None and local_bytes == remote_bytes:
            return {
                "url": url,
                "status": "size_matches_remote",
                "bytes_on_disk": local_bytes,
                "total_bytes": remote_bytes,
            }
        try:
            res = download_with_resume(
                url,
                zip_path,
                use_part_suffix=False,
                timeout_s=timeout_s,
                max_retries=max_retries,
                backoff_s=backoff_s,
                max_backoff_s=max_backoff_s,
                allow_restart_on_200=False,
                check_free_space=check_free_space,
            )
            res["url"] = url
            return res
        except Exception as exc:
            last_err = exc
            logger.warning("Mirror '%s' failed for '%s': %s", url, zip_path.name, exc)
    assert last_err is not None
    raise last_err


def ensure_sintel_ready(
    data_root: str | Path,
    *,
    zip_path: str | Path | None = None,
    allow_download: bool = False,
    remove_zip_after_verify: bool = False,
    max_retries: int = 15,
) -> dict[str, Any]:
    """Ensure MPI-Sintel is extracted and verified, optionally resuming official mirrors."""
    out_dir = Path(data_root) / "MPI-Sintel-complete"
    status = is_sintel_extracted(out_dir)
    if status["ready"]:
        return {"ready": True, "action": "already_extracted", "verification": status}

    archive = Path(zip_path) if zip_path is not None else (Path(data_root).parent / "MPI-Sintel-complete.zip")
    if not archive.is_file() and not allow_download:
        return {
            "ready": False,
            "action": "skipped_missing",
            "reason": f"MPI-Sintel not extracted at '{out_dir}' and archive absent at '{archive}'.",
        }
    dl_info: dict[str, Any] | None = None
    if allow_download:
        dl_info = _download_with_mirrors(OFFICIAL_SINTEL_URLS, archive, max_retries=max_retries)
    rep = prepare_sintel_from_zip(
        archive,
        out_dir,
        verify_crc=True,
        remove_zip_after_verify=remove_zip_after_verify,
    )
    return {"ready": True, "action": "prepared", "download": dl_info, "preparation": rep}


def ensure_kitti_ready(
    data_root: str | Path,
    *,
    zip_path: str | Path | None = None,
    allow_download: bool = False,
    remove_zip_after_verify: bool = False,
    max_retries: int = 15,
) -> dict[str, Any]:
    """Ensure KITTI Flow 2015 is extracted and verified, optionally resuming official S3 ZIP."""
    out_dir = Path(data_root) / "KITTI_2015"
    status = is_kitti_extracted(out_dir)
    if status["ready"]:
        return {"ready": True, "action": "already_extracted", "verification": status}

    archive = Path(zip_path) if zip_path is not None else (Path(data_root).parent / "data_scene_flow.zip")
    if not archive.is_file() and not allow_download:
        return {
            "ready": False,
            "action": "skipped_missing",
            "reason": f"KITTI 2015 not extracted at '{out_dir}' and archive absent at '{archive}'.",
        }
    dl_info: dict[str, Any] | None = None
    if allow_download:
        dl_info = _download_with_mirrors((OFFICIAL_KITTI_2015_URL,), archive, max_retries=max_retries)
    rep = prepare_kitti_from_zip(
        archive,
        out_dir,
        verify_crc=True,
        remove_zip_after_verify=remove_zip_after_verify,
    )
    return {"ready": True, "action": "prepared", "download": dl_info, "preparation": rep}
