"""Unit tests for Middlebury `.flo`, KITTI 16-bit PNG, cache, and path resolution."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from flowbench.config import resolve_paths
from flowbench.exceptions import DatasetFormatError
from flowbench.io.cache import load_cached_flow, save_cached_flow
from flowbench.io.flow_io import read_flo, read_kitti_flow_png, write_flo, write_kitti_flow_png


def test_flo_roundtrip_and_sentinel_masking(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    flow = rng.uniform(-15.0, 15.0, size=(24, 32, 2)).astype(np.float32)
    valid = np.ones((24, 32), dtype=bool)
    valid[0:3, 0:4] = False

    path = write_flo(tmp_path / "sample.flo", flow, valid_mask=valid)
    loaded_flow, loaded_valid = read_flo(path)

    assert loaded_flow.dtype == np.float32
    assert loaded_valid.dtype == bool
    assert np.array_equal(loaded_valid, valid)
    np.testing.assert_allclose(loaded_flow[valid], flow[valid], atol=1e-6)
    assert np.all(loaded_flow[~valid] == 0.0)


def test_flo_rejects_bad_magic(tmp_path: Path) -> None:
    bad = tmp_path / "bad.flo"
    bad.write_bytes(b"\x00\x00\x00\x00\x02\x00\x00\x00\x02\x00\x00\x00")
    with pytest.raises(DatasetFormatError, match="magic"):
        read_flo(bad)


def test_kitti_png_bgr_decoding_and_sparse_validity(tmp_path: Path) -> None:
    h, w = 12, 16
    flow = np.zeros((h, w, 2), dtype=np.float32)
    flow[..., 0] = 12.25   # u (+right)
    flow[..., 1] = -7.50   # v (+down)
    valid = np.zeros((h, w), dtype=bool)
    valid[2:10, 4:12] = True

    path = write_kitti_flow_png(tmp_path / "000000_10.png", flow, valid_mask=valid)
    # Verify OpenCV BGR order explicitly: ch0=valid, ch1=v, ch2=u
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert raw.dtype == np.uint16
    assert np.array_equal(raw[..., 0] > 0, valid)

    loaded_flow, loaded_valid = read_kitti_flow_png(path)
    assert np.array_equal(loaded_valid, valid)
    np.testing.assert_allclose(loaded_flow[valid, 0], 12.25, atol=1.0 / 64.0)
    np.testing.assert_allclose(loaded_flow[valid, 1], -7.50, atol=1.0 / 64.0)


def test_cache_roundtrip(tmp_path: Path) -> None:
    fwd = np.full((8, 10, 2), 2.5, dtype=np.float32)
    bwd = np.full((8, 10, 2), -2.5, dtype=np.float32)
    target = save_cached_flow(tmp_path / "00001.npz", fwd, bwd, dtype="float32")
    got_fwd, got_bwd = load_cached_flow(target)
    assert got_bwd is not None
    np.testing.assert_allclose(got_fwd, fwd)
    np.testing.assert_allclose(got_bwd, bwd)


def test_resolve_paths_env_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ext = tmp_path / "ext_data"
    cli = tmp_path / "cli_data"
    monkeypatch.setenv("FLOW_DATA_DIR", str(ext))
    p_env = resolve_paths(tmp_path, warn_onedrive=False)
    assert p_env.data_root == ext.resolve()

    p_cli = resolve_paths(tmp_path, data_root=cli, warn_onedrive=False)
    assert p_cli.data_root == cli.resolve()
