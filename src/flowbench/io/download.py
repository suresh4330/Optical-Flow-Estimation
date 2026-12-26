"""Resumable HTTP Range downloader with free-space checks and retry logic."""

from __future__ import annotations

import logging
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from tqdm import tqdm

from flowbench.exceptions import DatasetFormatError

logger = logging.getLogger(__name__)


def probe_remote_size(url: str, *, timeout_s: int = 30) -> dict[str, Any]:
    """Send a lightweight HEAD request to inspect total size and Range support."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "flowbench/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            headers = resp.headers
            length_raw = headers.get("Content-Length")
            total = int(length_raw) if length_raw and length_raw.isdigit() else None
            accept_ranges = str(headers.get("Accept-Ranges", "")).lower()
            return {
                "url": url,
                "total_bytes": total,
                "accept_ranges": "bytes" in accept_ranges,
                "status": int(getattr(resp, "status", 200)),
            }
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        logger.warning("HEAD probe failed for %s: %s", url, exc)
        return {"url": url, "total_bytes": None, "accept_ranges": False, "error": str(exc)}


def _parse_content_range_total(header_val: str | None) -> int | None:
    if not header_val or "/" not in header_val:
        return None
    total_str = header_val.rsplit("/", 1)[-1].strip()
    return int(total_str) if total_str.isdigit() else None


def download_with_resume(
    url: str,
    dest_path: str | Path,
    *,
    use_part_suffix: bool = False,
    chunk_bytes: int = 4 * 1024 * 1024,
    timeout_s: int = 60,
    max_retries: int = 5,
    backoff_s: float = 2.0,
    check_free_space: bool = True,
    safety_margin_bytes: int = 512 * 1024 * 1024,
) -> dict[str, Any]:
    """Download a file with HTTP Range resume support and free-disk-space protection.

    Args:
        url: Remote HTTP/HTTPS URL.
        dest_path: Final destination path.
        use_part_suffix: When True, stages to `<dest>.part` and atomically renames on completion
            (recommended for checkpoints/weights). Set False to resume an existing partial archive
            directly in-place (e.g. an interrupted `/content/FlyingChairs.zip` download).
    """
    final_path = Path(dest_path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    work_path = (
        final_path.with_name(final_path.name + ".part") if use_part_suffix else final_path
    )

    if use_part_suffix and final_path.is_file() and final_path.stat().st_size > 0:
        return {
            "path": str(final_path),
            "bytes_on_disk": final_path.stat().st_size,
            "total_bytes": final_path.stat().st_size,
            "status": "already_exists",
            "resumed_from_bytes": 0,
        }

    probe = probe_remote_size(url, timeout_s=timeout_s)
    expected_total: int | None = probe.get("total_bytes")
    existing_before = work_path.stat().st_size if work_path.is_file() else 0

    if expected_total is not None and existing_before == expected_total and existing_before > 0:
        if use_part_suffix and work_path != final_path:
            work_path.replace(final_path)
        return {
            "path": str(final_path),
            "bytes_on_disk": expected_total,
            "total_bytes": expected_total,
            "status": "already_complete",
            "resumed_from_bytes": existing_before,
        }

    if check_free_space and expected_total is not None:
        remaining = max(0, expected_total - existing_before)
        free_bytes = shutil.disk_usage(work_path.parent).free
        needed = remaining + (0 if remaining < safety_margin_bytes else safety_margin_bytes)
        if free_bytes < needed:
            raise DatasetFormatError(
                f"Insufficient disk space for '{final_path.name}' at '{work_path.parent}': "
                f"free={free_bytes / 1e9:.2f} GB, remaining={remaining / 1e9:.2f} GB "
                f"(need >= {needed / 1e9:.2f} GB incl. margin)."
            )

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        curr_pos = work_path.stat().st_size if work_path.is_file() else 0
        headers = {"User-Agent": "flowbench/0.1"}
        if curr_pos > 0:
            headers["Range"] = f"bytes={curr_pos}-"
        req = urllib.request.Request(url, headers=headers)

        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                status_code = int(getattr(resp, "status", 200))
                if curr_pos > 0 and status_code == 206:
                    mode = "ab"
                    cr_total = _parse_content_range_total(resp.headers.get("Content-Range"))
                    total_bytes = cr_total or expected_total
                    logger.info(
                        "Resuming '%s' from %.2f GB (HTTP 206).",
                        final_path.name,
                        curr_pos / 1e9,
                    )
                else:
                    if curr_pos > 0 and status_code == 200:
                        logger.warning(
                            "Server returned HTTP 200 instead of 206 for '%s'; restarting download cleanly.",
                            final_path.name,
                        )
                        curr_pos = 0
                    mode = "wb"
                    cl = resp.headers.get("Content-Length")
                    total_bytes = int(cl) if cl and cl.isdigit() else expected_total

                with (
                    work_path.open(mode) as handle,
                    tqdm(
                        total=total_bytes,
                        initial=curr_pos,
                        unit="B",
                        unit_scale=True,
                        unit_divisor=1024,
                        desc=f"Downloading {final_path.name}",
                    ) as pbar,
                ):
                    while True:
                        chunk = resp.read(chunk_bytes)
                        if not chunk:
                            break
                        handle.write(chunk)
                        pbar.update(len(chunk))

            final_size = work_path.stat().st_size
            if total_bytes is not None and final_size != total_bytes:
                raise DatasetFormatError(
                    f"Download ended early for '{final_path.name}': "
                    f"got {final_size} bytes, expected {total_bytes} bytes."
                )
            if use_part_suffix and work_path != final_path:
                work_path.replace(final_path)
            return {
                "path": str(final_path),
                "bytes_on_disk": final_size,
                "total_bytes": total_bytes,
                "status": "resumed_complete" if existing_before > 0 else "downloaded",
                "resumed_from_bytes": existing_before,
            }
        except urllib.error.HTTPError as exc:
            if exc.code == 416:
                # Requested byte range starts at EOF -> file already complete on disk.
                final_size = work_path.stat().st_size if work_path.is_file() else 0
                if use_part_suffix and work_path != final_path and work_path.is_file():
                    work_path.replace(final_path)
                return {
                    "path": str(final_path),
                    "bytes_on_disk": final_size,
                    "total_bytes": expected_total or final_size,
                    "status": "already_complete_416",
                    "resumed_from_bytes": existing_before,
                }
            last_error = exc
        except (urllib.error.URLError, TimeoutError, OSError, DatasetFormatError) as exc:
            last_error = exc

        if attempt < max_retries:
            wait = backoff_s * (2 ** (attempt - 1))
            logger.warning(
                "Download attempt %d/%d failed for '%s': %s — retrying in %.1fs.",
                attempt,
                max_retries,
                final_path.name,
                last_error,
                wait,
            )
            time.sleep(wait)

    raise DatasetFormatError(
        f"Failed to download '{url}' after {max_retries} attempts: {last_error}"
    ) from last_error
