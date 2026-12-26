"""Canonical RGB uint8 image loading and validation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from flowbench.exceptions import DatasetFormatError


def load_image_rgb(path: str | Path) -> np.ndarray:
    """Load an image from disk as canonical RGB `uint8` array of shape `(H, W, 3)`."""
    img_path = Path(path)
    if not img_path.is_file():
        raise DatasetFormatError(f"Image file not found: {img_path}")
    img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise DatasetFormatError(f"Failed to decode image file: {img_path}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def save_image_rgb(path: str | Path, image_rgb: np.ndarray) -> Path:
    """Write an RGB `uint8` image array to disk."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise DatasetFormatError(f"Expected RGB image (H, W, 3), got {image_rgb.shape}.")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    img_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(target), img_bgr):
        raise DatasetFormatError(f"Failed to write image to: {target}")
    return target


def validate_image_pair(img1: np.ndarray, img2: np.ndarray) -> tuple[int, int]:
    """Validate two canonical RGB uint8 frames and return `(H, W)`."""
    for idx, img in ((1, img1), (2, img2)):
        if not isinstance(img, np.ndarray):
            raise DatasetFormatError(f"img{idx} must be a numpy.ndarray, got {type(img).__name__}.")
        if img.ndim != 3 or img.shape[2] != 3:
            raise DatasetFormatError(
                f"img{idx} must have shape (H, W, 3) in RGB order, got {img.shape}."
            )
        if img.dtype != np.uint8:
            raise DatasetFormatError(f"img{idx} must have dtype uint8, got {img.dtype}.")
    if img1.shape != img2.shape:
        raise DatasetFormatError(
            f"Frame shape mismatch: img1={img1.shape} vs img2={img2.shape}."
        )
    return int(img1.shape[0]), int(img1.shape[1])
