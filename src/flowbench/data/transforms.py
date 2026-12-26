"""Geometry-correct synchronized augmentations for flow training."""

from __future__ import annotations

import random
from dataclasses import dataclass

import cv2
import numpy as np

from flowbench.ops.geometry import resize_flow_np


@dataclass
class PairedTransformConfig:
    """Configuration for synchronized image/flow training augmentations."""

    crop_size: tuple[int, int] = (368, 496)
    hflip_prob: float = 0.5
    vflip_prob: float = 0.1
    scale_range: tuple[float, float] = (0.85, 1.15)
    scale_prob: float = 0.5
    color_jitter_prob: float = 0.5
    brightness: float = 0.15
    contrast: float = 0.15
    saturation: float = 0.1


def _color_jitter_rgb(
    img: np.ndarray,
    *,
    rng: random.Random,
    brightness: float,
    contrast: float,
    saturation: float,
) -> np.ndarray:
    """Apply mild photometric jitter to an RGB uint8 image."""
    out = img.astype(np.float32) / 255.0
    if brightness > 0:
        factor = 1.0 + rng.uniform(-brightness, brightness)
        out *= factor
    if contrast > 0:
        mean = out.mean(axis=(0, 1), keepdims=True)
        factor = 1.0 + rng.uniform(-contrast, contrast)
        out = (out - mean) * factor + mean
    if saturation > 0:
        gray = (0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2])[..., None]
        factor = 1.0 + rng.uniform(-saturation, saturation)
        out = (out - gray) * factor + gray
    return np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)


class FlowTrainTransform:
    """Apply synchronized spatial & photometric augmentations while preserving flow geometry.

    Correctly handles:
      - Horizontal flip: flips spatially AND negates horizontal flow `u`.
      - Vertical flip: flips spatially AND negates vertical flow `v`.
      - Scaling: scales `(u, v)` by `(sx, sy)` and resizes masks with nearest-neighbor.
      - Optional cached `dis_fwd` and `dis_bwd` flow maps transformed identically to GT.
    """

    def __init__(self, config: PairedTransformConfig, *, seed: int | None = None) -> None:
        self.cfg = config
        self._explicit_seed = seed

    def __call__(
        self,
        img1: np.ndarray,
        img2: np.ndarray,
        flow_gt: np.ndarray,
        valid_mask: np.ndarray,
        *,
        dis_fwd: np.ndarray | None = None,
        dis_bwd: np.ndarray | None = None,
        rng: random.Random | None = None,
    ) -> dict[str, np.ndarray | None]:
        # Use module-level `random` when `rng` is omitted so PyTorch DataLoader workers
        # seeded via `worker_init_fn` receive distinct augmentation streams.
        gen: random.Random = rng if rng is not None else random  # type: ignore[assignment]

        i1, i2 = img1, img2
        gt = flow_gt.astype(np.float32, copy=True)
        mask = valid_mask.astype(bool, copy=True)
        f_fwd = dis_fwd.astype(np.float32, copy=True) if dis_fwd is not None else None
        f_bwd = dis_bwd.astype(np.float32, copy=True) if dis_bwd is not None else None

        # 1. Optional spatial scaling (scales flow magnitudes proportionally)
        if self.cfg.scale_prob > 0.0 and gen.random() < self.cfg.scale_prob:
            lo, hi = self.cfg.scale_range
            scale = gen.uniform(lo, hi)
            h, w = i1.shape[:2]
            new_h = max(self.cfg.crop_size[0], int(round(h * scale)))
            new_w = max(self.cfg.crop_size[1], int(round(w * scale)))
            if (new_h, new_w) != (h, w):
                i1 = cv2.resize(i1, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                i2 = cv2.resize(i2, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                gt = resize_flow_np(gt, (new_h, new_w))
                mask = cv2.resize(
                    mask.astype(np.uint8), (new_w, new_h), interpolation=cv2.INTER_NEAREST
                ).astype(bool)
                if f_fwd is not None:
                    f_fwd = resize_flow_np(f_fwd, (new_h, new_w))
                if f_bwd is not None:
                    f_bwd = resize_flow_np(f_bwd, (new_h, new_w))

        # 2. Random crop (if larger than crop_size)
        crop_h, crop_w = self.cfg.crop_size
        h, w = i1.shape[:2]
        if h > crop_h or w > crop_w:
            eff_h = min(h, crop_h)
            eff_w = min(w, crop_w)
            top = gen.randint(0, h - eff_h) if h > eff_h else 0
            left = gen.randint(0, w - eff_w) if w > eff_w else 0
            i1 = i1[top : top + eff_h, left : left + eff_w]
            i2 = i2[top : top + eff_h, left : left + eff_w]
            gt = gt[top : top + eff_h, left : left + eff_w]
            mask = mask[top : top + eff_h, left : left + eff_w]
            if f_fwd is not None:
                f_fwd = f_fwd[top : top + eff_h, left : left + eff_w]
            if f_bwd is not None:
                f_bwd = f_bwd[top : top + eff_h, left : left + eff_w]

        # 3. Horizontal flip (negate u component)
        if gen.random() < self.cfg.hflip_prob:
            i1 = np.ascontiguousarray(i1[:, ::-1])
            i2 = np.ascontiguousarray(i2[:, ::-1])
            gt = np.ascontiguousarray(gt[:, ::-1])
            gt[..., 0] = -gt[..., 0]
            mask = np.ascontiguousarray(mask[:, ::-1])
            if f_fwd is not None:
                f_fwd = np.ascontiguousarray(f_fwd[:, ::-1])
                f_fwd[..., 0] = -f_fwd[..., 0]
            if f_bwd is not None:
                f_bwd = np.ascontiguousarray(f_bwd[:, ::-1])
                f_bwd[..., 0] = -f_bwd[..., 0]

        # 4. Vertical flip (negate v component)
        if gen.random() < self.cfg.vflip_prob:
            i1 = np.ascontiguousarray(i1[::-1, :])
            i2 = np.ascontiguousarray(i2[::-1, :])
            gt = np.ascontiguousarray(gt[::-1, :])
            gt[..., 1] = -gt[..., 1]
            mask = np.ascontiguousarray(mask[::-1, :])
            if f_fwd is not None:
                f_fwd = np.ascontiguousarray(f_fwd[::-1, :])
                f_fwd[..., 1] = -f_fwd[..., 1]
            if f_bwd is not None:
                f_bwd = np.ascontiguousarray(f_bwd[::-1, :])
                f_bwd[..., 1] = -f_bwd[..., 1]

        # 5. Asymmetric color jitter on I2 (and subtle global jitter on I1)
        if gen.random() < self.cfg.color_jitter_prob:
            i1 = _color_jitter_rgb(
                i1,
                rng=gen,
                brightness=self.cfg.brightness * 0.5,
                contrast=self.cfg.contrast * 0.5,
                saturation=self.cfg.saturation * 0.5,
            )
            i2 = _color_jitter_rgb(
                i2,
                rng=gen,
                brightness=self.cfg.brightness,
                contrast=self.cfg.contrast,
                saturation=self.cfg.saturation,
            )

        return {
            "img1": np.ascontiguousarray(i1),
            "img2": np.ascontiguousarray(i2),
            "flow_gt": np.ascontiguousarray(gt),
            "valid_mask": np.ascontiguousarray(mask),
            "dis_fwd": np.ascontiguousarray(f_fwd) if f_fwd is not None else None,
            "dis_bwd": np.ascontiguousarray(f_bwd) if f_bwd is not None else None,
        }
