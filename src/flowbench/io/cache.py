"""Compressed disk cache for precomputed classical (DIS) flows."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from flowbench.exceptions import DatasetFormatError
from flowbench.io.flow_io import validate_flow_np


def save_cached_flow(
    path: str | Path,
    flow_fwd: np.ndarray,
    flow_bwd: np.ndarray | None = None,
    *,
    dtype: str = "float16",
) -> Path:
    """Persist forward (and optional backward) flow arrays as compressed `.npz`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np_dtype = np.float16 if dtype == "float16" else np.float32
    payload: dict[str, np.ndarray] = {
        "flow_fwd": validate_flow_np(flow_fwd, "flow_fwd").astype(np_dtype)
    }
    if flow_bwd is not None:
        payload["flow_bwd"] = validate_flow_np(flow_bwd, "flow_bwd").astype(np_dtype)
    np.savez_compressed(target, **payload)
    return target


def load_cached_flow(path: str | Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Load cached forward (and optional backward) flow arrays as `float32` `(H, W, 2)`."""
    cache_path = Path(path)
    if not cache_path.is_file():
        raise DatasetFormatError(f"Cached flow file not found: {cache_path}")
    with np.load(cache_path) as data:
        if "flow_fwd" not in data:
            raise DatasetFormatError(f"Cache file missing 'flow_fwd' key: {cache_path}")
        flow_fwd = validate_flow_np(data["flow_fwd"].astype(np.float32), "flow_fwd")
        flow_bwd = (
            validate_flow_np(data["flow_bwd"].astype(np.float32), "flow_bwd")
            if "flow_bwd" in data
            else None
        )
    return flow_fwd, flow_bwd
