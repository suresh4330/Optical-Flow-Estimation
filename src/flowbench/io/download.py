"""Resumable HTTP Range downloader with free-space checks, Range validation, and retry logic."""

from __future__ import annotations

import http.client
import logging
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from tqdm import tqdm

from flowbench.exceptions import DatasetFormatError

logger = logging.getLogger(__name__)

_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)


def probe_remote_size(url: str, *, timeout_s: int = 30) -> dict[str, Any]:
    """Send a lightweight HEAD request to inspect total size and Range support."""
    req = urllib.request.Request(
        url,
        method="HEAD",
        headers={"User-Agent": "flowbench/0.1", "Accept-Encoding": "identity"},
    )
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
    except (http.client.HTTPException, urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        logger.warning("HEAD probe failed for %s: %s", url, exc)
        return {"url": url, "total_bytes": None, "accept_ranges": False, "error": str(exc)}


def _parse_content_range(header_val: str | None) -> tuple[int, int, int | None] | None:
    """Parse `Content-Range: bytes START-END/TOTAL` into `(start, end, total_or_none)`."""
    if not header_val:
        return None
    match = _CONTENT_RANGE_RE.match(header_val.strip())
    if not match:
        return None
    start = int(match.group(1))
    end = int(match.group(2))
    total_raw = match.group(3)
    total = int(total_raw) if total_raw.isdigit() else None
    return start, end, total


def download_with_resume(
    url: str,
    dest_path: str | Path,
    *,
    use_part_suffix: bool = False,
    chunk_bytes: int = 4 * 1024 * 1024,
    timeout_s: int = 120,
    max_retries: int = 5,
    backoff_s: float = 2.0,
    check_free_space: bool = True,
    safety_margin_bytes: int = 512 * 1024 * 1024,
    log_interval_s: float = 15.0,
) -> dict[str, Any]:
    """Download a file with HTTP Range resume support, Range offset validation, and retries.

    Handles:
      - Starting from a missing or 0-byte local file (`200 OK`, `"wb"`).
      - Resuming a partial file in-place (`206 Partial Content`, `"ab"`, verified start offset).
      - Server ignoring `Range` header (`200 OK`, cleanly restarts with `"wb"`).
      - Server returning `416 Range Not Satisfiable` (verifies size matches `expected_total`).
      - Mid-stream drops including `http.client.IncompleteRead` / `HTTPException`, `URLError`,
        `TimeoutError`, and `OSError` with exponential backoff.
      - Free disk space check prior to downloading.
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

    probe = probe_remote_size(url, timeout_s=min(timeout_s, 30))
    expected_total: int | None = probe.get("total_bytes")
    existing_before = work_path.stat().st_size if work_path.is_file() else 0

    if expected_total is not None and existing_before > expected_total:
        raise DatasetFormatError(
            f"Local file '{work_path}' ({existing_before} bytes) is larger than remote size "
            f"({expected_total} bytes). Remove or rename it before retrying download."
        )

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

    use_tqdm = sys.stderr.isatty()
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        curr_pos = work_path.stat().st_size if work_path.is_file() else 0
        if expected_total is not None and curr_pos > expected_total:
            raise DatasetFormatError(
                f"Local file '{work_path}' ({curr_pos} bytes) exceeded remote size ({expected_total} bytes)."
            )
        if expected_total is not None and curr_pos == expected_total and curr_pos > 0:
            if use_part_suffix and work_path != final_path:
                work_path.replace(final_path)
            return {
                "path": str(final_path),
                "bytes_on_disk": expected_total,
                "total_bytes": expected_total,
                "status": "resumed_complete" if existing_before > 0 else "downloaded",
                "resumed_from_bytes": existing_before,
            }

        headers = {"User-Agent": "flowbench/0.1", "Accept-Encoding": "identity"}
        if curr_pos > 0:
            headers["Range"] = f"bytes={curr_pos}-"
        req = urllib.request.Request(url, headers=headers)

        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                status_code = int(getattr(resp, "status", 200))
                if curr_pos > 0 and status_code == 206:
                    cr_parsed = _parse_content_range(resp.headers.get("Content-Range"))
                    if cr_parsed is not None:
                        cr_start, _, cr_total = cr_parsed
                        if cr_start != curr_pos:
                            raise DatasetFormatError(
                                f"Server returned unexpected Content-Range start {cr_start} "
                                f"(requested {curr_pos}) for '{final_path.name}'; refusing corrupt append."
                            )
                        total_bytes = cr_total or expected_total
                    else:
                        total_bytes = expected_total
                    mode = "ab"
                    logger.info(
                        "Resuming '%s' from %.2f GB (HTTP 206).",
                        final_path.name,
                        curr_pos / 1e9,
                    )
                else:
                    if curr_pos > 0 and status_code == 200:
                        logger.warning(
                            "Server returned HTTP 200 instead of 206 for '%s'; restarting cleanly from 0 bytes.",
                            final_path.name,
                        )
                        curr_pos = 0
                    mode = "wb"
                    cl = resp.headers.get("Content-Length")
                    total_bytes = int(cl) if cl and cl.isdigit() else expected_total
                    logger.info(
                        "Starting '%s' download (HTTP %d, total=%s).",
                        final_path.name,
                        status_code,
                        f"{total_bytes / 1e9:.2f} GB" if total_bytes else "unknown",
                    )

                bytes_written = curr_pos
                t_start = time.monotonic()
                t_last_log = t_start
                with work_path.open(mode) as handle:
                    pbar = (
                        tqdm(
                            total=total_bytes,
                            initial=curr_pos,
                            unit="B",
                            unit_scale=True,
                            unit_divisor=1024,
                            mininterval=2.0,
                            desc=f"Downloading {final_path.name}",
                        )
                        if use_tqdm
                        else None
                    )
                    try:
                        while True:
                            chunk = resp.read(chunk_bytes)
                            if not chunk:
                                break
                            handle.write(chunk)
                            bytes_written += len(chunk)
                            if pbar is not None:
                                pbar.update(len(chunk))
                            else:
                                now = time.monotonic()
                                if now - t_last_log >= log_interval_s:
                                    elapsed = max(now - t_start, 1e-6)
                                    speed_mb_s = ((bytes_written - curr_pos) / 1e6) / elapsed
                                    total_str = f"{total_bytes / 1e9:.2f} GB" if total_bytes else "?"
                                    pct_str = (
                                        f" ({100.0 * bytes_written / total_bytes:.1f}%)"
                                        if total_bytes
                                        else ""
                                    )
                                    logger.info(
                                        "Progress %s: %.2f / %s%s at %.1f MB/s",
                                        final_path.name,
                                        bytes_written / 1e9,
                                        total_str,
                                        pct_str,
                                        speed_mb_s,
                                    )
                                    t_last_log = now
                    finally:
                        handle.flush()
                        if pbar is not None:
                            pbar.close()

            final_size = work_path.stat().st_size
            if total_bytes is not None and final_size != total_bytes:
                raise DatasetFormatError(
                    f"Download ended early for '{final_path.name}': "
                    f"got {final_size} bytes, expected {total_bytes} bytes."
                )
            if use_part_suffix and work_path != final_path:
                work_path.replace(final_path)
            logger.info("Download complete: '%s' (%.2f GB).", final_path.name, final_size / 1e9)
            return {
                "path": str(final_path),
                "bytes_on_disk": final_size,
                "total_bytes": total_bytes,
                "status": "resumed_complete" if existing_before > 0 else "downloaded",
                "resumed_from_bytes": existing_before,
            }
        except urllib.error.HTTPError as exc:
            if exc.code == 416:
                final_size = work_path.stat().st_size if work_path.is_file() else 0
                if expected_total is not None and final_size != expected_total:
                    raise DatasetFormatError(
                        f"HTTP 416 mismatch for '{final_path.name}': "
                        f"local={final_size} bytes != remote={expected_total} bytes."
                    ) from exc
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
        except (
            http.client.HTTPException,
            urllib.error.URLError,
            TimeoutError,
            OSError,
            DatasetFormatError,
        ) as exc:
            last_error = exc

        if attempt < max_retries:
            wait = backoff_s * (2 ** (attempt - 1))
            logger.warning(
                "Download attempt %d/%d failed for '%s': %s: %s — retrying in %.1fs.",
                attempt,
                max_retries,
                final_path.name,
                type(last_error).__name__,
                last_error,
                wait,
            )
            time.sleep(wait)

    raise DatasetFormatError(
        f"Failed to download '{url}' after {max_retries} attempts: "
        f"{type(last_error).__name__}: {last_error}"
    ) from last_error
