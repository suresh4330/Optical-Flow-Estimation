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
_TERMINAL_HTTP_CODES = frozenset({401, 403, 404, 405, 410})


class _TerminalDownloadError(DatasetFormatError):
    """Non-retryable download failure (preserves any existing partial file on disk)."""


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
    max_retries: int = 30,
    backoff_s: float = 2.0,
    max_backoff_s: float = 60.0,
    allow_restart_on_200: bool | None = None,
    max_subrange_requests: int = 4096,
    check_free_space: bool = True,
    safety_margin_bytes: int = 512 * 1024 * 1024,
    log_interval_s: float = 15.0,
) -> dict[str, Any]:
    """Download a file with HTTP Range resume support, strict Range verification, and retries.

    Handles:
      - Starting from a missing or 0-byte local file (`200 OK`, `"wb"`).
      - Resuming a partial file in-place (`206 Partial Content`, `"ab"`, verified `Content-Range`).
      - Valid bounded HTTP `206` sub-range chunks (`cr_end < total - 1`) without consuming retries.
      - Protecting existing partial files from accidental truncation on HTTP `200` when Range is
        advertised, when `HEAD` failed, or when `allow_restart_on_200=False`.
      - Server returning `416 Range Not Satisfiable` (verifies size matches `expected_total`).
      - Repeated mid-stream drops (`IncompleteRead` / `HTTPException`, `URLError`, `TimeoutError`,
        `OSError`, early EOF) up to `max_retries` with progress-aware exponential backoff capped
        at `max_backoff_s`.
      - Failing immediately on deterministic terminal errors (HTTP 401/403/404/405/410, invalid
        `Content-Range`, remote size mismatch, oversized local file) while preserving partial bytes.
    """
    if max_retries < 1:
        raise ValueError(f"max_retries must be >= 1, got {max_retries}.")
    if backoff_s < 0:
        raise ValueError(f"backoff_s must be >= 0, got {backoff_s}.")
    if max_backoff_s < 0:
        raise ValueError(f"max_backoff_s must be >= 0, got {max_backoff_s}.")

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
            "failed_attempts": 0,
            "subrange_requests": 0,
        }

    probe = probe_remote_size(url, timeout_s=min(timeout_s, 30))
    expected_total: int | None = probe.get("total_bytes")
    if allow_restart_on_200 is None:
        can_restart_on_200 = (probe.get("error") is None) and (not bool(probe.get("accept_ranges")))
    else:
        can_restart_on_200 = bool(allow_restart_on_200)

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
            "failed_attempts": 0,
            "subrange_requests": 0,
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
    failed_attempts = 0
    consecutive_no_progress = 0
    subrange_requests = 0
    last_error: Exception | None = None

    while True:
        curr_pos = work_path.stat().st_size if work_path.is_file() else 0
        if expected_total is not None and curr_pos > expected_total:
            raise DatasetFormatError(
                f"Local file '{work_path}' ({curr_pos} bytes) exceeded remote size "
                f"({expected_total} bytes). Preserved on disk for inspection."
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
                "failed_attempts": failed_attempts,
                "subrange_requests": subrange_requests,
            }

        headers = {"User-Agent": "flowbench/0.1", "Accept-Encoding": "identity"}
        if curr_pos > 0:
            headers["Range"] = f"bytes={curr_pos}-"
        req = urllib.request.Request(url, headers=headers)

        bytes_before_attempt = curr_pos
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                status_code = int(getattr(resp, "status", 200))
                is_subrange = False
                stream_end_limit: int | None = None

                if curr_pos > 0 and status_code == 206:
                    raw_cr = resp.headers.get("Content-Range")
                    cr_parsed = _parse_content_range(raw_cr)
                    if cr_parsed is None:
                        raise _TerminalDownloadError(
                            f"Server returned HTTP 206 with missing or malformed Content-Range "
                            f"({raw_cr!r}) for '{final_path.name}' at offset {curr_pos}; "
                            f"refusing unverified append. Partial file preserved ({curr_pos} bytes)."
                        )
                    cr_start, cr_end, cr_total = cr_parsed
                    if cr_start != curr_pos:
                        raise _TerminalDownloadError(
                            f"Server returned unexpected Content-Range start {cr_start} "
                            f"(requested {curr_pos}) for '{final_path.name}'; "
                            f"refusing corrupt append. Partial file preserved ({curr_pos} bytes)."
                        )
                    if cr_end < cr_start:
                        raise _TerminalDownloadError(
                            f"Server returned invalid Content-Range {raw_cr!r} for '{final_path.name}'; "
                            f"partial file preserved ({curr_pos} bytes)."
                        )
                    if cr_total is not None:
                        if expected_total is not None and cr_total != expected_total:
                            raise _TerminalDownloadError(
                                f"Remote file size changed for '{final_path.name}': "
                                f"HEAD={expected_total} bytes, Content-Range total={cr_total} bytes. "
                                f"Partial file preserved ({curr_pos} bytes)."
                            )
                        expected_total = cr_total
                    total_bytes = cr_total or expected_total
                    stream_end_limit = cr_end + 1
                    is_subrange = total_bytes is not None and cr_end < total_bytes - 1
                    mode = "ab"
                    if total_bytes is not None:
                        pct = 100.0 * curr_pos / total_bytes
                        logger.info(
                            "Resuming '%s' from byte %d (%.2f / %.2f GB, %.1f%%; HTTP 206 range %d-%d).",
                            final_path.name,
                            curr_pos,
                            curr_pos / 1e9,
                            total_bytes / 1e9,
                            pct,
                            cr_start,
                            cr_end,
                        )
                    else:
                        logger.info(
                            "Resuming '%s' from byte %d (%.2f GB; HTTP 206 range %d-%d).",
                            final_path.name,
                            curr_pos,
                            curr_pos / 1e9,
                            cr_start,
                            cr_end,
                        )
                elif curr_pos > 0 and status_code == 200:
                    if not can_restart_on_200:
                        raise _TerminalDownloadError(
                            f"Server returned HTTP 200 instead of HTTP 206 for '{final_path.name}' "
                            f"at offset {curr_pos} bytes ({curr_pos / 1e9:.2f} GB); refusing to "
                            f"overwrite or restart existing partial file at '{work_path}'."
                        )
                    logger.warning(
                        "Server returned HTTP 200 instead of 206 for '%s' (no Range advertised); "
                        "restarting cleanly from 0 bytes.",
                        final_path.name,
                    )
                    curr_pos = 0
                    mode = "wb"
                    cl = resp.headers.get("Content-Length")
                    total_bytes = int(cl) if cl and cl.isdigit() else expected_total
                    stream_end_limit = total_bytes
                else:
                    if status_code == 206:
                        raw_cr = resp.headers.get("Content-Range")
                        cr_parsed = _parse_content_range(raw_cr)
                        if cr_parsed is None or cr_parsed[0] != 0 or cr_parsed[1] < cr_parsed[0]:
                            raise _TerminalDownloadError(
                                f"Server returned unexpected HTTP 206 Content-Range ({raw_cr!r}) "
                                f"for fresh download of '{final_path.name}'."
                            )
                        cr_start, cr_end, cr_total = cr_parsed
                        total_bytes = cr_total or expected_total
                        expected_total = total_bytes
                        stream_end_limit = cr_end + 1
                        is_subrange = total_bytes is not None and cr_end < total_bytes - 1
                    else:
                        cl = resp.headers.get("Content-Length")
                        total_bytes = int(cl) if cl and cl.isdigit() else expected_total
                        if expected_total is None and total_bytes is not None:
                            expected_total = total_bytes
                        stream_end_limit = total_bytes
                    mode = "wb"
                    logger.info(
                        "Starting '%s' download (HTTP %d, total=%s).",
                        final_path.name,
                        status_code,
                        f"{total_bytes / 1e9:.2f} GB ({total_bytes} bytes)" if total_bytes else "unknown",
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
                            if stream_end_limit is not None and bytes_written + len(chunk) > stream_end_limit:
                                raise _TerminalDownloadError(
                                    f"Server sent more bytes than declared limit for '{final_path.name}': "
                                    f"{bytes_written + len(chunk)} > {stream_end_limit}. "
                                    f"Refusing to append excess data; partial file has {bytes_written} bytes."
                                )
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
                                        "Progress %s: %d bytes (%.2f / %s%s) at %.1f MB/s",
                                        final_path.name,
                                        bytes_written,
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
            if is_subrange and stream_end_limit is not None:
                if final_size == stream_end_limit:
                    subrange_requests += 1
                    consecutive_no_progress = 0
                    if subrange_requests > max_subrange_requests:
                        raise _TerminalDownloadError(
                            f"Exceeded max_subrange_requests ({max_subrange_requests}) for "
                            f"'{final_path.name}'. Partial file preserved ({final_size} bytes)."
                        )
                    pct = (100.0 * final_size / total_bytes) if total_bytes else 0.0
                    logger.info(
                        "Completed HTTP 206 sub-range #%d for '%s': %d / %s bytes (%.1f%%); continuing.",
                        subrange_requests,
                        final_path.name,
                        final_size,
                        total_bytes if total_bytes is not None else "?",
                        pct,
                    )
                    continue
                raise DatasetFormatError(
                    f"HTTP 206 sub-range ended early for '{final_path.name}': "
                    f"got {final_size} bytes, expected chunk end {stream_end_limit} bytes "
                    f"(full total {total_bytes} bytes)."
                )

            if total_bytes is not None and final_size != total_bytes:
                raise DatasetFormatError(
                    f"Download ended early for '{final_path.name}': "
                    f"got {final_size} bytes, expected {total_bytes} bytes."
                )
            if use_part_suffix and work_path != final_path:
                work_path.replace(final_path)
            logger.info(
                "Download complete: '%s' (%d bytes, %.2f GB; failed_attempts=%d, subrange_requests=%d).",
                final_path.name,
                final_size,
                final_size / 1e9,
                failed_attempts,
                subrange_requests,
            )
            return {
                "path": str(final_path),
                "bytes_on_disk": final_size,
                "total_bytes": total_bytes,
                "status": "resumed_complete" if existing_before > 0 else "downloaded",
                "resumed_from_bytes": existing_before,
                "failed_attempts": failed_attempts,
                "subrange_requests": subrange_requests,
            }
        except _TerminalDownloadError:
            raise
        except urllib.error.HTTPError as exc:
            if exc.code == 416:
                final_size = work_path.stat().st_size if work_path.is_file() else 0
                if expected_total is not None and final_size != expected_total:
                    raise _TerminalDownloadError(
                        f"HTTP 416 mismatch for '{final_path.name}': "
                        f"local={final_size} bytes != remote={expected_total} bytes. "
                        f"Partial file preserved at '{work_path}'."
                    ) from exc
                if use_part_suffix and work_path != final_path and work_path.is_file():
                    work_path.replace(final_path)
                return {
                    "path": str(final_path),
                    "bytes_on_disk": final_size,
                    "total_bytes": expected_total or final_size,
                    "status": "already_complete_416",
                    "resumed_from_bytes": existing_before,
                    "failed_attempts": failed_attempts,
                    "subrange_requests": subrange_requests,
                }
            if exc.code in _TERMINAL_HTTP_CODES:
                bytes_now = work_path.stat().st_size if work_path.is_file() else 0
                raise _TerminalDownloadError(
                    f"Terminal HTTP {exc.code} ({exc.reason}) while downloading '{url}'. "
                    f"Partial file preserved ({bytes_now} bytes at '{work_path}')."
                ) from exc
            last_error = exc
        except (
            http.client.HTTPException,
            urllib.error.URLError,
            TimeoutError,
            OSError,
            DatasetFormatError,
        ) as exc:
            last_error = exc

        failed_attempts += 1
        bytes_now = work_path.stat().st_size if work_path.is_file() else 0
        bytes_gained = max(0, bytes_now - bytes_before_attempt)
        if bytes_gained > 0:
            consecutive_no_progress = 0
            wait = min(backoff_s, max_backoff_s)
        else:
            consecutive_no_progress += 1
            wait = min(backoff_s * (2 ** (consecutive_no_progress - 1)), max_backoff_s)

        pct_str = f", {100.0 * bytes_now / expected_total:.1f}%" if expected_total else ""
        rem_str = (
            f", remaining={max(0, expected_total - bytes_now)} bytes"
            if expected_total is not None
            else ""
        )
        if failed_attempts >= max_retries:
            total_gained = max(0, bytes_now - existing_before)
            raise DatasetFormatError(
                f"Failed to complete download of '{url}' after {failed_attempts} retry attempts. "
                f"Partial file preserved at '{work_path}': {bytes_now} bytes "
                f"({bytes_now / 1e9:.2f} GB{pct_str}) of "
                f"{f'{expected_total} bytes ({expected_total / 1e9:.2f} GB)' if expected_total is not None else 'unknown total'}"
                f"{rem_str}; gained +{total_gained} bytes in this invocation. "
                f"Re-run the same command to resume from byte {bytes_now}. "
                f"Last error: {type(last_error).__name__}: {last_error}"
            ) from last_error

        logger.warning(
            "Retry %d/%d for '%s': downloaded=%d bytes (%.2f GB%s), gained=+%d bytes%s, "
            "error=%s: %s — sleeping %.1fs before resuming from byte %d.",
            failed_attempts,
            max_retries,
            final_path.name,
            bytes_now,
            bytes_now / 1e9,
            pct_str,
            bytes_gained,
            rem_str,
            type(last_error).__name__,
            last_error,
            wait,
            bytes_now,
        )
        if wait > 0:
            time.sleep(wait)
