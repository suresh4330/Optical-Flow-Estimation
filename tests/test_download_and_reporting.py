"""QA tests for HTTP Range resume, ZIP CRC verification, LaTeX tables, and failure-case export."""

from __future__ import annotations

import functools
import http.server
import socketserver
import threading
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flowbench.data.flying_chairs_prep import (
    is_flying_chairs_extracted,
    prepare_flying_chairs_from_zip,
    verify_zip_integrity,
)
from flowbench.exceptions import DatasetFormatError
from flowbench.io.download import download_with_resume, probe_remote_size
from flowbench.io.flow_io import write_flo
from flowbench.io.images import save_image_rgb
from flowbench.visualization.failure_cases import export_failure_cases_tables
from flowbench.visualization.tables import generate_latex_table


class _RangeHandler(http.server.SimpleHTTPRequestHandler):
    """Minimal local HTTP server supporting `HEAD` and `Range: bytes=start-` (`206`/`416`)."""

    def log_message(self, format: str, *args: object) -> None:
        pass

    def _serve_file_info(self) -> Path | None:
        path = Path(self.translate_path(self.path))
        return path if path.is_file() else None

    def do_HEAD(self) -> None:
        fp = self._serve_file_info()
        if fp is None:
            self.send_error(404)
            return
        size = fp.stat().st_size
        self.send_response(200)
        self.send_header("Content-Length", str(size))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()

    def do_GET(self) -> None:
        fp = self._serve_file_info()
        if fp is None:
            self.send_error(404)
            return
        data = fp.read_bytes()
        total = len(data)
        range_hdr = self.headers.get("Range")
        if range_hdr and range_hdr.startswith("bytes="):
            start_str = range_hdr.replace("bytes=", "").split("-", 1)[0]
            start = int(start_str) if start_str else 0
            if start >= total:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{total}")
                self.end_headers()
                return
            payload = data[start:]
            self.send_response(206)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{total - 1}/{total}")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_response(200)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(total))
        self.end_headers()
        self.wfile.write(data)


def test_download_with_resume_completes_partial_file(tmp_path: Path) -> None:
    srv_dir = tmp_path / "srv"
    srv_dir.mkdir()
    full_bytes = bytes(range(256)) * 200  # 51,200 bytes
    (srv_dir / "payload.bin").write_bytes(full_bytes)

    handler = functools.partial(_RangeHandler, directory=str(srv_dir))
    with socketserver.TCPServer(("127.0.0.1", 0), handler) as httpd:
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{port}/payload.bin"
            probe = probe_remote_size(url)
            assert probe["total_bytes"] == len(full_bytes)
            assert probe["accept_ranges"] is True

            # Simulate interrupted 65% download in-place
            dest = tmp_path / "payload.bin"
            cut = int(len(full_bytes) * 0.65)
            dest.write_bytes(full_bytes[:cut])
            res = download_with_resume(url, dest, use_part_suffix=False, chunk_bytes=4096)
            assert res["status"] == "resumed_complete"
            assert res["resumed_from_bytes"] == cut
            assert dest.read_bytes() == full_bytes

            # Re-running must detect file is already complete without rewriting
            res2 = download_with_resume(url, dest, use_part_suffix=False)
            assert res2["status"] == "already_complete"

            # Empty (0-byte) local file must download cleanly from byte 0
            empty_dest = tmp_path / "empty_start.bin"
            empty_dest.write_bytes(b"")
            res_empty = download_with_resume(url, empty_dest, use_part_suffix=False, chunk_bytes=4096)
            assert res_empty["status"] == "downloaded"
            assert empty_dest.read_bytes() == full_bytes
        finally:
            httpd.shutdown()


def test_download_http_200_fallback_restarts_cleanly(tmp_path: Path) -> None:
    full_bytes = b"0123456789ABCDEF" * 100

    class _IgnoreRangeHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_HEAD(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(full_bytes)))
            self.end_headers()

        def do_GET(self) -> None:
            # Always ignores Range and replies HTTP 200 with full body.
            self.send_response(200)
            self.send_header("Content-Length", str(len(full_bytes)))
            self.end_headers()
            self.wfile.write(full_bytes)

    with socketserver.TCPServer(("127.0.0.1", 0), _IgnoreRangeHandler) as httpd:
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            dest = tmp_path / "fallback.bin"
            dest.write_bytes(b"STALE_PARTIAL_DATA")
            res = download_with_resume(f"http://127.0.0.1:{port}/fallback.bin", dest, use_part_suffix=False)
            assert res["bytes_on_disk"] == len(full_bytes)
            assert dest.read_bytes() == full_bytes
        finally:
            httpd.shutdown()


def test_download_retries_midstream_drop_and_rejects_bad_range(tmp_path: Path) -> None:
    full_bytes = bytes(range(256)) * 64  # 16,384 bytes
    calls = {"get": 0}

    class _FlakyRangeHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_HEAD(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(full_bytes)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self) -> None:
            calls["get"] += 1
            rng = self.headers.get("Range")
            if calls["get"] == 1:
                # Truncate response mid-stream -> triggers IncompleteRead / short body -> retry!
                self.send_response(200)
                self.send_header("Content-Length", str(len(full_bytes)))
                self.end_headers()
                self.wfile.write(full_bytes[:4096])
                return
            assert rng is not None
            start = int(rng.replace("bytes=", "").split("-", 1)[0])
            payload = full_bytes[start:]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(full_bytes) - 1}/{len(full_bytes)}")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with socketserver.TCPServer(("127.0.0.1", 0), _FlakyRangeHandler) as httpd:
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            dest = tmp_path / "flaky.bin"
            res = download_with_resume(
                f"http://127.0.0.1:{port}/flaky.bin",
                dest,
                use_part_suffix=False,
                chunk_bytes=2048,
                backoff_s=0.05,
                max_retries=3,
            )
            assert calls["get"] == 2
            assert res["bytes_on_disk"] == len(full_bytes)
            assert dest.read_bytes() == full_bytes
        finally:
            httpd.shutdown()

    class _WrongOffsetHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_HEAD(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(full_bytes)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self) -> None:
            self.send_response(206)
            self.send_header("Content-Range", f"bytes 0-{len(full_bytes) - 1}/{len(full_bytes)}")
            self.send_header("Content-Length", str(len(full_bytes)))
            self.end_headers()
            self.wfile.write(full_bytes)

    with socketserver.TCPServer(("127.0.0.1", 0), _WrongOffsetHandler) as httpd:
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            dest = tmp_path / "bad_offset.bin"
            dest.write_bytes(full_bytes[:1024])
            with pytest.raises(DatasetFormatError, match="Content-Range start"):
                download_with_resume(
                    f"http://127.0.0.1:{port}/bad_offset.bin",
                    dest,
                    use_part_suffix=False,
                    max_retries=1,
                )
        finally:
            httpd.shutdown()


def test_download_repeated_drops_resumes_with_progress_and_preserves_partial(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    full_bytes = bytes(range(256)) * 80  # 20,480 bytes
    initial = full_bytes[:2048]
    requested_offsets: list[int] = []
    sleeps: list[float] = []
    monkeypatch.setattr("flowbench.io.download.time.sleep", sleeps.append)

    class _RepeatedDropHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_HEAD(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(full_bytes)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self) -> None:
            rng = self.headers.get("Range")
            assert rng is not None
            start = int(rng.replace("bytes=", "").split("-", 1)[0])
            requested_offsets.append(start)
            # Send at most 2,048 bytes per connection while claiming the full remaining range.
            # Requires 9 connections (> old 5-retry limit) to finish from 2,048 -> 20,480 bytes.
            remaining = len(full_bytes) - start
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(full_bytes) - 1}/{len(full_bytes)}")
            self.send_header("Content-Length", str(remaining))
            self.end_headers()
            self.wfile.write(full_bytes[start : start + min(2048, remaining)])

    with socketserver.TCPServer(("127.0.0.1", 0), _RepeatedDropHandler) as httpd:
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            dest = tmp_path / "repeated_drops.zip"
            dest.write_bytes(initial)
            with caplog.at_level("WARNING", logger="flowbench.io.download"):
                res = download_with_resume(
                    f"http://127.0.0.1:{port}/repeated_drops.zip",
                    dest,
                    use_part_suffix=False,
                    chunk_bytes=1024,
                    backoff_s=2.0,
                    max_backoff_s=60.0,
                )
            assert res["status"] == "resumed_complete"
            assert res["resumed_from_bytes"] == 2048
            assert res["bytes_on_disk"] == len(full_bytes)
            assert res["failed_attempts"] == 8
            assert requested_offsets == [2048 * i for i in range(1, 10)]
            assert dest.read_bytes() == full_bytes
            # Forward progress resets backoff to base delay (2.0s) instead of growing exponentially.
            assert sleeps == [2.0] * 8
            assert any("Retry 8/30" in rec.message and "18432 bytes" in rec.message for rec in caplog.records)
        finally:
            httpd.shutdown()


def test_download_exhausts_retries_caps_backoff_and_preserves_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    full_bytes = bytes(range(256)) * 40  # 10,240 bytes
    initial = full_bytes[:1024]
    sleeps: list[float] = []
    monkeypatch.setattr("flowbench.io.download.time.sleep", sleeps.append)
    calls = {"get": 0}

    class _StallingHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_HEAD(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(full_bytes)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self) -> None:
            calls["get"] += 1
            start = int(self.headers["Range"].replace("bytes=", "").split("-", 1)[0])
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(full_bytes) - 1}/{len(full_bytes)}")
            self.send_header("Content-Length", str(len(full_bytes) - start))
            self.end_headers()
            if calls["get"] == 1:
                self.wfile.write(full_bytes[start : start + 512])
            # Subsequent attempts send 0 bytes before closing cleanly.

    with socketserver.TCPServer(("127.0.0.1", 0), _StallingHandler) as httpd:
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            dest = tmp_path / "stalled.zip"
            dest.write_bytes(initial)
            with pytest.raises(DatasetFormatError) as exc_info:
                download_with_resume(
                    f"http://127.0.0.1:{port}/stalled.zip",
                    dest,
                    use_part_suffix=False,
                    max_retries=6,
                    backoff_s=2.0,
                    max_backoff_s=10.0,
                )
            msg = str(exc_info.value)
            assert "6 retry attempts" in msg
            assert "1536 bytes" in msg
            assert "10240 bytes" in msg
            assert "preserved" in msg.lower()
            assert calls["get"] == 6
            # Attempt 1 made progress (+512 -> 2s), then 4 stalled retries -> 2, 4, 8, 10 (capped!).
            assert sleeps == [2.0, 2.0, 4.0, 8.0, 10.0]
            assert dest.is_file()
            assert dest.read_bytes() == full_bytes[:1536]
        finally:
            httpd.shutdown()


def test_download_terminal_errors_preserve_partial_file(tmp_path: Path) -> None:
    full_bytes = bytes(range(256)) * 20  # 5,120 bytes
    partial = full_bytes[:1024]

    def _run_server(handler_cls: type[http.server.BaseHTTPRequestHandler], dest: Path, **kwargs: object) -> None:
        with socketserver.TCPServer(("127.0.0.1", 0), handler_cls) as httpd:
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                download_with_resume(
                    f"http://127.0.0.1:{port}/file.zip",
                    dest,
                    use_part_suffix=False,
                    **kwargs,  # type: ignore[arg-type]
                )
            finally:
                httpd.shutdown()

    # 1. Server advertising Accept-Ranges returning HTTP 200 must NEVER overwrite partial bytes.
    hits = {"200": 0, "no_cr": 0, "404": 0}

    class _RangeServerReturning200(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_HEAD(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(full_bytes)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self) -> None:
            hits["200"] += 1
            self.send_response(200)
            self.send_header("Content-Length", str(len(full_bytes)))
            self.end_headers()
            self.wfile.write(full_bytes)

    d1 = tmp_path / "protect_200.zip"
    d1.write_bytes(partial)
    with pytest.raises(DatasetFormatError, match="refusing to overwrite"):
        _run_server(_RangeServerReturning200, d1, max_retries=5)
    assert hits["200"] == 1
    assert d1.read_bytes() == partial

    # 2. HTTP 206 without Content-Range must refuse unverified append immediately.
    class _MissingContentRangeHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_HEAD(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(full_bytes)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self) -> None:
            hits["no_cr"] += 1
            self.send_response(206)
            self.send_header("Content-Length", str(len(full_bytes) - 1024))
            self.end_headers()
            self.wfile.write(full_bytes[1024:])

    d2 = tmp_path / "missing_cr.zip"
    d2.write_bytes(partial)
    with pytest.raises(DatasetFormatError, match="missing or malformed Content-Range"):
        _run_server(_MissingContentRangeHandler, d2, max_retries=5)
    assert hits["no_cr"] == 1
    assert d2.read_bytes() == partial

    # 3. HTTP 404 is terminal immediately and preserves partial bytes.
    class _NotFoundHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_HEAD(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(full_bytes)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self) -> None:
            hits["404"] += 1
            self.send_response(404)
            self.end_headers()

    d3 = tmp_path / "not_found.zip"
    d3.write_bytes(partial)
    with pytest.raises(DatasetFormatError, match="Terminal HTTP 404"):
        _run_server(_NotFoundHandler, d3, max_retries=5)
    assert hits["404"] == 1
    assert d3.read_bytes() == partial


def test_download_valid_bounded_206_subranges(tmp_path: Path) -> None:
    full_bytes = bytes(range(256)) * 64  # 16,384 bytes
    chunk_cap = 4096

    class _BoundedRangeHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_HEAD(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(full_bytes)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self) -> None:
            start = int(self.headers["Range"].replace("bytes=", "").split("-", 1)[0])
            end = min(start + chunk_cap - 1, len(full_bytes) - 1)
            payload = full_bytes[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(full_bytes)}")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with socketserver.TCPServer(("127.0.0.1", 0), _BoundedRangeHandler) as httpd:
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            dest = tmp_path / "bounded.zip"
            dest.write_bytes(full_bytes[:2048])
            res = download_with_resume(
                f"http://127.0.0.1:{port}/bounded.zip",
                dest,
                use_part_suffix=False,
                max_retries=1,
            )
            assert res["status"] == "resumed_complete"
            assert res["failed_attempts"] == 0
            assert res["subrange_requests"] == 3
            assert dest.read_bytes() == full_bytes
        finally:
            httpd.shutdown()


def test_zip_crc_corruption_rejected_before_extraction(tmp_path: Path) -> None:
    staging = tmp_path / "crc_stage"
    img = np.zeros((8, 12, 3), dtype=np.uint8)
    zp = tmp_path / "bad_crc.zip"
    p1 = save_image_rgb(staging / "00001_img1.ppm", img)
    with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(p1, "data/00001_img1.ppm")
        header_end = zf.infolist()[0].header_offset + 30 + len("data/00001_img1.ppm")
    # Flip one byte inside the stored file payload (central directory remains valid, CRC fails).
    raw = bytearray(zp.read_bytes())
    raw[header_end] ^= 0xFF
    zp.write_bytes(bytes(raw))

    out_dir = tmp_path / "crc_out"
    with pytest.raises(DatasetFormatError, match="CRC integrity check failed"):
        prepare_flying_chairs_from_zip(zp, out_dir, verify_crc=True)
    assert not (out_dir / "data").exists()


def test_zip_integrity_rejects_truncated_archive_before_extraction(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    img = np.zeros((8, 12, 3), dtype=np.uint8)
    flow = np.ones((8, 12, 2), dtype=np.float32)
    zp = tmp_path / "complete.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        p1 = save_image_rgb(staging / "00001_img1.ppm", img)
        p2 = save_image_rgb(staging / "00001_img2.ppm", img)
        pf = write_flo(staging / "00001_flow.flo", flow)
        for p in (p1, p2, pf):
            zf.write(p, f"data/{p.name}")

    # Complete archive passes CRC integrity check
    ok = verify_zip_integrity(zp, check_crc=True)
    assert ok["ok"] is True and ok["crc_verified"] is True

    # Truncated archive (~65%) MUST raise DatasetFormatError without creating extracted files
    trunc = tmp_path / "partial.zip"
    raw = zp.read_bytes()
    trunc.write_bytes(raw[: int(len(raw) * 0.65)])
    out_dir = tmp_path / "extracted"
    with pytest.raises(DatasetFormatError, match="incomplete or corrupted"):
        prepare_flying_chairs_from_zip(trunc, out_dir, verify_crc=True)
    assert not (out_dir / "data").exists()


def test_is_flying_chairs_extracted_check(tmp_path: Path) -> None:
    out = tmp_path / "FlyingChairs_release"
    assert is_flying_chairs_extracted(out, expected_pairs=2)["ready"] is False

    img = np.zeros((8, 12, 3), dtype=np.uint8)
    flow = np.ones((8, 12, 2), dtype=np.float32)
    for sid in ("00001", "00002"):
        save_image_rgb(out / "data" / f"{sid}_img1.ppm", img)
        save_image_rgb(out / "data" / f"{sid}_img2.ppm", img)
        write_flo(out / "data" / f"{sid}_flow.flo", flow)
    (out / "FlyingChairs_train_val.txt").write_text("1\n2\n", encoding="utf-8")

    st = is_flying_chairs_extracted(out, expected_pairs=2)
    assert st["ready"] is True
    assert st["train_count"] == 1 and st["val_count"] == 1


def test_latex_table_and_failure_case_export(tmp_path: Path) -> None:
    summaries = [
        {
            "method_label": "dis_medium",
            "dataset": "flying_chairs",
            "fps_core_median": 35.0,
            "fps_e2e_median": 30.0,
            "peak_vram_mb": None,
            "metadata": {
                "name": "dis",
                "family": "classical",
                "device": "cpu",
                "total_params": 0,
                "is_zero_shot": None,
            },
            "metrics": {
                "aepe": {"mean": 4.1, "std": 1.2},
                "aae_deg": {"mean": 11.0, "std": 3.0},
                "fl_all": {"mean": 17.3, "std": 4.0},
                "acc_1px_pct": {"mean": 45.0, "std": 5.0},
            },
        },
        {
            "method_label": "hybrid_pilot_2048",
            "dataset": "flying_chairs",
            "fps_core_median": 28.0,
            "fps_e2e_median": 20.0,
            "peak_vram_mb": 512.0,
            "metadata": {
                "name": "hybrid_dis_cnn",
                "family": "hybrid",
                "device": "cuda:0",
                "total_params": 2_100_000,
                "is_zero_shot": False,
            },
            "metrics": {
                "aepe": {"mean": 3.5, "std": 1.0},
                "aae_deg": {"mean": 9.5, "std": 2.5},
                "fl_all": {"mean": 15.0, "std": 3.5},
                "acc_1px_pct": {"mean": 52.0, "std": 4.5},
            },
        },
    ]
    tex = generate_latex_table(
        summaries,
        "flying_chairs",
        caption="Preliminary",
        label="tab:fc",
        skipped=[{"method": "pwc_net", "dataset": "flying_chairs", "reason": "missing weights"}],
        run_status="completed_with_skips",
        evaluation_note="Held-out 512 pairs",
    )
    assert "% Run status: completed_with_skips" in tex
    assert "% Skipped (not executed): pwc_net" in tex
    assert "2.10M" in tex and "512" in tex and "Acc$<$1px" in tex

    df = pd.DataFrame(
        [
            {"dataset": "flying_chairs", "method": "dis_medium", "sample_id": f"0000{i}", "sequence": f"0000{i}", "aepe": 2.0 + i, "aae_deg": 5.0, "fl_all": 10.0, "acc_1px_pct": 50.0}
            for i in range(1, 5)
        ]
        + [
            {"dataset": "flying_chairs", "method": "hybrid_pilot_2048", "sample_id": f"0000{i}", "sequence": f"0000{i}", "aepe": 1.5 + i * 1.2, "aae_deg": 4.5, "fl_all": 9.0, "acc_1px_pct": 55.0}
            for i in range(1, 5)
        ]
    )
    md_p, csv_p = export_failure_cases_tables(df, dataset_name="flying_chairs", output_dir=tmp_path, top_k=2)
    assert md_p is not None and md_p.is_file()
    assert csv_p is not None and csv_p.is_file()
    md_txt = md_p.read_text(encoding="utf-8")
    assert "Worst Regressions" in md_txt and "Best Improvements" in md_txt
    csv_df = pd.read_csv(csv_p)
    assert set(csv_df["category"].unique()) == {"worst_aepe", "worst_regressions", "best_improvements"}
