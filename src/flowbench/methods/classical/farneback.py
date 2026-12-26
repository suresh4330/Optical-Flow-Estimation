"""Farneback dense polynomial-expansion optical flow (OpenCV, CPU)."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from flowbench.io.images import validate_image_pair
from flowbench.methods.base import BaseFlowEstimator, EstimatorMetadata, FlowPrediction


class FarnebackEstimator(BaseFlowEstimator):
    """Wrapper around `cv2.calcOpticalFlowFarneback` with standardized timing & contracts."""

    def __init__(self, params: dict[str, Any] | None = None, *, variant: str | None = None) -> None:
        cfg = params or {}
        self.pyr_scale = float(cfg.get("pyr_scale", 0.5))
        self.levels = int(cfg.get("levels", 3))
        self.winsize = int(cfg.get("winsize", 15))
        self.iterations = int(cfg.get("iterations", 3))
        self.poly_n = int(cfg.get("poly_n", 5))
        self.poly_sigma = float(cfg.get("poly_sigma", 1.2))
        self.flags = int(cfg.get("flags", 0))
        self.metadata = EstimatorMetadata(
            name="farneback",
            family="classical",
            variant=variant,
            device="cpu",
            precision="fp32",
            total_params=0,
            trainable_params=0,
            padding_multiple=1,
            notes=f"levels={self.levels}, winsize={self.winsize}, iter={self.iterations}",
        )

    def prepare(self) -> None:
        """OpenCV Farneback is stateless; nothing to initialize."""

    def predict(self, img1_rgb: np.ndarray, img2_rgb: np.ndarray) -> FlowPrediction:
        validate_image_pair(img1_rgb, img2_rgb)
        t_e2e_start = time.perf_counter()
        gray1 = cv2.cvtColor(img1_rgb, cv2.COLOR_RGB2GRAY)
        gray2 = cv2.cvtColor(img2_rgb, cv2.COLOR_RGB2GRAY)

        t_core_start = time.perf_counter()
        flow = cv2.calcOpticalFlowFarneback(
            gray1,
            gray2,
            None,
            pyr_scale=self.pyr_scale,
            levels=self.levels,
            winsize=self.winsize,
            iterations=self.iterations,
            poly_n=self.poly_n,
            poly_sigma=self.poly_sigma,
            flags=self.flags,
        )
        core_ms = (time.perf_counter() - t_core_start) * 1000.0
        flow_f32 = np.ascontiguousarray(flow, dtype=np.float32)
        e2e_ms = (time.perf_counter() - t_e2e_start) * 1000.0
        return FlowPrediction(flow=flow_f32, core_time_ms=core_ms, end_to_end_ms=e2e_ms)
