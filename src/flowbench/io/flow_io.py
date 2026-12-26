"""Strict optical flow I/O for Middlebury `.flo`, KITTI 16-bit PNG, and masks."""

from __future__ import annotations

import struct
from pathlib import Path

import cv2
import numpy as np
import torch

from flowbench.exceptions import DatasetFormatError, InvalidFlowShapeError

FLO_MAGIC: float = 202021.25
FLOW_UNKNOWN_THRESH: float = 1e9


def validate_flow_np(flow: np.ndarray, name: str = "flow") -> np.ndarray:
    """Validate canonical NumPy flow array `(H, W, 2)` float32."""
    if not isinstance(flow, np.ndarray):
        raise InvalidFlowShapeError(f"{name} must be numpy.ndarray, got {type(flow).__name__}.")
    if flow.ndim != 3 or flow.shape[2] != 2:
        raise InvalidFlowShapeError(f"{name} must have shape (H, W, 2), got {flow.shape}.")
    if flow.dtype != np.float32:
        return flow.astype(np.float32, copy=False)
    return flow


def validate_flow_torch(flow: torch.Tensor, name: str = "flow") -> torch.Tensor:
    """Validate canonical PyTorch flow tensor `(B, 2, H, W)`."""
    if not isinstance(flow, torch.Tensor):
        raise InvalidFlowShapeError(f"{name} must be torch.Tensor, got {type(flow).__name__}.")
    if flow.ndim != 4 or flow.shape[1] != 2:
        raise InvalidFlowShapeError(f"{name} must have shape (B, 2, H, W), got {tuple(flow.shape)}.")
    return flow


def flow_np_to_torch(
    flow: np.ndarray,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Convert `(H, W, 2)` NumPy flow to `(1, 2, H, W)` float32 PyTorch tensor."""
    checked = validate_flow_np(flow)
    tensor = torch.from_numpy(np.ascontiguousarray(checked.transpose(2, 0, 1))).unsqueeze(0)
    if device is not None:
        tensor = tensor.to(device=device)
    return tensor


def flow_torch_to_np(flow: torch.Tensor) -> np.ndarray:
    """Convert `(1, 2, H, W)` or `(2, H, W)` PyTorch flow to `(H, W, 2)` float32 NumPy."""
    if flow.ndim == 4:
        if flow.shape[0] != 1:
            raise InvalidFlowShapeError(
                f"Expected batch size 1 when converting to single flow array, got {flow.shape[0]}."
            )
        flow = flow[0]
    if flow.ndim != 3 or flow.shape[0] != 2:
        raise InvalidFlowShapeError(
            f"Expected shape (2, H, W) or (1, 2, H, W), got {tuple(flow.shape)}."
        )
    arr = flow.detach().to(device="cpu", dtype=torch.float32).numpy()
    return np.ascontiguousarray(arr.transpose(1, 2, 0))


def _sanitize_flow_and_mask(flow: np.ndarray, base_valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Compute validity mask excluding NaN/Inf/sentinel flow values."""
    finite_mask = np.isfinite(flow[..., 0]) & np.isfinite(flow[..., 1])
    sentinel_mask = (np.abs(flow[..., 0]) <= FLOW_UNKNOWN_THRESH) & (
        np.abs(flow[..., 1]) <= FLOW_UNKNOWN_THRESH
    )
    valid = finite_mask & sentinel_mask
    if base_valid is not None:
        valid = valid & base_valid.astype(bool)
    clean_flow = np.where(valid[..., None], flow, 0.0).astype(np.float32, copy=False)
    return clean_flow, valid


def read_flo(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a Middlebury `.flo` file returning `(flow_hw2, valid_hw)`."""
    flo_path = Path(path)
    if not flo_path.is_file():
        raise DatasetFormatError(f"Flow file not found: {flo_path}")

    with flo_path.open("rb") as handle:
        header = handle.read(12)
        if len(header) != 12:
            raise DatasetFormatError(f"Truncated .flo header in: {flo_path}")
        magic, width, height = struct.unpack("<fii", header)
        if not np.isclose(magic, FLO_MAGIC, atol=1e-3):
            raise DatasetFormatError(
                f"Invalid .flo magic number {magic} (expected {FLO_MAGIC}) in: {flo_path}"
            )
        if width <= 0 or height <= 0:
            raise DatasetFormatError(f"Invalid .flo dimensions ({width}x{height}) in: {flo_path}")
        expected_count = width * height * 2
        data = np.fromfile(handle, dtype="<f4", count=expected_count)
        if data.size != expected_count:
            raise DatasetFormatError(
                f"Truncated .flo payload in {flo_path}: expected {expected_count} floats, "
                f"got {data.size}."
            )

    flow = data.reshape((height, width, 2)).astype(np.float32, copy=False)
    return _sanitize_flow_and_mask(flow)


def write_flo(path: str | Path, flow: np.ndarray, valid_mask: np.ndarray | None = None) -> Path:
    """Write a `(H, W, 2)` float32 flow field to Middlebury `.flo` format."""
    checked = validate_flow_np(flow)
    height, width, _ = checked.shape
    to_write = np.array(checked, dtype="<f4", copy=True)
    if valid_mask is not None:
        if valid_mask.shape != (height, width):
            raise InvalidFlowShapeError(
                f"valid_mask shape {valid_mask.shape} does not match flow {(height, width)}."
            )
        to_write[~valid_mask.astype(bool)] = np.float32(1e10)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        handle.write(struct.pack("<fii", FLO_MAGIC, width, height))
        handle.write(to_write.tobytes())
    return target


def read_kitti_flow_png(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read KITTI 2015 16-bit PNG optical flow returning `(flow_hw2, valid_hw)`.

    OpenCV loads PNG in BGR channel order:
      - `ch[..., 2]` (R): horizontal flow `u`, encoded as `u * 64 + 32768`
      - `ch[..., 1]` (G): vertical flow `v`, encoded as `v * 64 + 32768`
      - `ch[..., 0]` (B): validity flag (`> 0` means valid)
    """
    png_path = Path(path)
    if not png_path.is_file():
        raise DatasetFormatError(f"KITTI flow PNG not found: {png_path}")

    raw = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise DatasetFormatError(f"Failed to decode KITTI flow PNG: {png_path}")
    if raw.ndim != 3 or raw.shape[2] != 3 or raw.dtype != np.uint16:
        raise DatasetFormatError(
            f"Expected uint16 (H, W, 3) KITTI flow PNG at {png_path}, "
            f"got shape={raw.shape}, dtype={raw.dtype}."
        )

    valid_raw = raw[..., 0] > 0
    u = (raw[..., 2].astype(np.float32) - 32768.0) / 64.0
    v = (raw[..., 1].astype(np.float32) - 32768.0) / 64.0
    flow = np.stack([u, v], axis=-1)
    return _sanitize_flow_and_mask(flow, base_valid=valid_raw)


def write_kitti_flow_png(
    path: str | Path,
    flow: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> Path:
    """Write a `(H, W, 2)` flow field in KITTI 16-bit PNG encoding."""
    checked = validate_flow_np(flow)
    height, width, _ = checked.shape
    if valid_mask is None:
        valid = np.isfinite(checked[..., 0]) & np.isfinite(checked[..., 1])
    else:
        if valid_mask.shape != (height, width):
            raise InvalidFlowShapeError(
                f"valid_mask shape {valid_mask.shape} does not match flow {(height, width)}."
            )
        valid = valid_mask.astype(bool)

    u_enc = np.clip(np.rint(checked[..., 0] * 64.0 + 32768.0), 0, 65535).astype(np.uint16)
    v_enc = np.clip(np.rint(checked[..., 1] * 64.0 + 32768.0), 0, 65535).astype(np.uint16)
    valid_enc = valid.astype(np.uint16)

    bgr = np.zeros((height, width, 3), dtype=np.uint16)
    bgr[..., 0] = valid_enc
    bgr[..., 1] = np.where(valid, v_enc, 0)
    bgr[..., 2] = np.where(valid, u_enc, 0)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target), bgr):
        raise DatasetFormatError(f"Failed to write KITTI flow PNG: {target}")
    return target


def read_flow(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Dispatch flow reading based on file extension (`.flo` or KITTI `.png`)."""
    suffix = Path(path).suffix.lower()
    if suffix == ".flo":
        return read_flo(path)
    if suffix == ".png":
        return read_kitti_flow_png(path)
    raise DatasetFormatError(f"Unsupported optical flow format '{suffix}' for file: {path}")


def read_mask_png(
    path: str | Path,
    *,
    nonzero_is_true: bool = True,
) -> np.ndarray:
    """Read a single-channel PNG binary mask as `bool` array `(H, W)`."""
    mask_path = Path(path)
    if not mask_path.is_file():
        raise DatasetFormatError(f"Mask file not found: {mask_path}")
    raw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise DatasetFormatError(f"Failed to read mask file: {mask_path}")
    if raw.ndim == 3:
        raw = raw[..., 0]
    return (raw > 0) if nonzero_is_true else (raw == 0)
