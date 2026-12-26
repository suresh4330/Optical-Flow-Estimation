"""Dense Inverse Search (DIS) optical flow (OpenCV 4.x/5.x compatible, CPU)."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from flowbench.exceptions import ConfigValidationError
from flowbench.io.images import validate_image_pair
from flowbench.methods.base import BaseFlowEstimator, EstimatorMetadata, FlowPrediction

_PRESET_MAP = {
    "ULTRAFAST": cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST,
    "FAST": cv2.DISOPTICAL_FLOW_PRESET_FAST,
    "MEDIUM": cv2.DISOPTICAL_FLOW_PRESET_MEDIUM,
}


class DISEstimator(BaseFlowEstimator):
    """Wrapper around OpenCV `cv2.DISOpticalFlow` with preset and refinement controls."""

    def __init__(self, params: dict[str, Any] | None = None, *, variant: str | None = None) -> None:
        self._cfg = dict(params or {})
        preset_name = str(self._cfg.get("preset", "FAST")).upper()
        if preset_name not in _PRESET_MAP:
            known = ", ".join(sorted(_PRESET_MAP.keys()))
            raise ConfigValidationError(f"Unknown DIS preset '{preset_name}'. Available: {known}.")
        self.preset_name = preset_name
        self._algo: cv2.DISOpticalFlow | None = None
        self.metadata = EstimatorMetadata(
            name="dis",
            family="classical",
            variant=variant or preset_name.lower(),
            device="cpu",
            precision="fp32",
            total_params=0,
            trainable_params=0,
            padding_multiple=1,
            notes=f"preset={preset_name}, var_iter={self._cfg.get('variational_refinement_iterations')}",
        )

    def prepare(self) -> None:
        """Create and configure OpenCV DISOpticalFlow instance (version-safe API)."""
        if self._algo is not None:
            return
        preset = _PRESET_MAP[self.preset_name]
        if hasattr(cv2, "DISOpticalFlow") and hasattr(cv2.DISOpticalFlow, "create"):
            algo = cv2.DISOpticalFlow.create(preset)
        else:
            algo = cv2.DISOpticalFlow_create(preset)

        int_setters = {
            "finest_scale": algo.setFinestScale,
            "patch_size": algo.setPatchSize,
            "patch_stride": algo.setPatchStride,
            "gradient_descent_iterations": algo.setGradientDescentIterations,
            "variational_refinement_iterations": algo.setVariationalRefinementIterations,
        }
        for key, setter in int_setters.items():
            val = self._cfg.get(key)
            if val is not None:
                setter(int(val))

        float_setters = {
            "variational_refinement_alpha": algo.setVariationalRefinementAlpha,
            "variational_refinement_gamma": algo.setVariationalRefinementGamma,
            "variational_refinement_delta": algo.setVariationalRefinementDelta,
        }
        for key, setter in float_setters.items():
            val = self._cfg.get(key)
            if val is not None:
                setter(float(val))

        if self._cfg.get("use_mean_normalization") is not None:
            algo.setUseMeanNormalization(bool(self._cfg["use_mean_normalization"]))
        if self._cfg.get("use_spatial_propagation") is not None:
            algo.setUseSpatialPropagation(bool(self._cfg["use_spatial_propagation"]))
        self._algo = algo

    def predict(self, img1_rgb: np.ndarray, img2_rgb: np.ndarray) -> FlowPrediction:
        validate_image_pair(img1_rgb, img2_rgb)
        self.prepare()
        assert self._algo is not None

        t_e2e_start = time.perf_counter()
        gray1 = cv2.cvtColor(img1_rgb, cv2.COLOR_RGB2GRAY)
        gray2 = cv2.cvtColor(img2_rgb, cv2.COLOR_RGB2GRAY)

        t_core_start = time.perf_counter()
        flow = self._algo.calc(gray1, gray2, None)
        core_ms = (time.perf_counter() - t_core_start) * 1000.0
        flow_f32 = np.ascontiguousarray(flow, dtype=np.float32)
        e2e_ms = (time.perf_counter() - t_e2e_start) * 1000.0
        return FlowPrediction(flow=flow_f32, core_time_ms=core_ms, end_to_end_ms=e2e_ms)
