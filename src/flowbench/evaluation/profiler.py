"""Hardware-aware latency, FPS, and peak memory profiling utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from flowbench.device import get_cuda_peak_memory_mb, get_process_rss_mb, reset_cuda_peak_memory
from flowbench.methods.base import BaseFlowEstimator


@dataclass
class ProfileSummary:
    """Latency and resource profile for one estimator at a given resolution."""

    core_ms_median: float
    core_ms_mean: float
    core_ms_p95: float
    e2e_ms_median: float
    e2e_ms_mean: float
    fps_core: float
    fps_e2e: float
    peak_vram_mb: float | None
    rss_delta_mb: float
    resolution_hw: tuple[int, int]
    n_runs: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "core_ms_median": self.core_ms_median,
            "core_ms_mean": self.core_ms_mean,
            "core_ms_p95": self.core_ms_p95,
            "e2e_ms_median": self.e2e_ms_median,
            "e2e_ms_mean": self.e2e_ms_mean,
            "fps_core": self.fps_core,
            "fps_e2e": self.fps_e2e,
            "peak_vram_mb": self.peak_vram_mb,
            "rss_delta_mb": self.rss_delta_mb,
            "height": self.resolution_hw[0],
            "width": self.resolution_hw[1],
            "n_runs": self.n_runs,
        }


def profile_estimator(
    estimator: BaseFlowEstimator,
    img1_rgb: np.ndarray,
    img2_rgb: np.ndarray,
    *,
    n_warmup: int = 5,
    n_repeats: int = 10,
) -> ProfileSummary:
    """Benchmark warm-started latency, FPS, peak GPU VRAM, and CPU RSS delta."""
    estimator.prepare()
    dev = torch.device(estimator.metadata.device)
    rss_before = get_process_rss_mb()
    reset_cuda_peak_memory(dev)

    for _ in range(max(0, n_warmup)):
        estimator.predict(img1_rgb, img2_rgb)

    core_times: list[float] = []
    e2e_times: list[float] = []
    for _ in range(max(1, n_repeats)):
        pred = estimator.predict(img1_rgb, img2_rgb)
        core_times.append(pred.core_time_ms)
        e2e_times.append(pred.end_to_end_ms)

    peak_vram = get_cuda_peak_memory_mb(dev)
    rss_delta = max(0.0, get_process_rss_mb() - rss_before)
    core_arr = np.asarray(core_times, dtype=np.float64)
    e2e_arr = np.asarray(e2e_times, dtype=np.float64)
    core_med = float(np.median(core_arr))
    e2e_med = float(np.median(e2e_arr))
    return ProfileSummary(
        core_ms_median=core_med,
        core_ms_mean=float(np.mean(core_arr)),
        core_ms_p95=float(np.percentile(core_arr, 95.0)),
        e2e_ms_median=e2e_med,
        e2e_ms_mean=float(np.mean(e2e_arr)),
        fps_core=float(1000.0 / core_med) if core_med > 0.0 else float("nan"),
        fps_e2e=float(1000.0 / e2e_med) if e2e_med > 0.0 else float("nan"),
        peak_vram_mb=peak_vram,
        rss_delta_mb=rss_delta,
        resolution_hw=(int(img1_rgb.shape[0]), int(img1_rgb.shape[1])),
        n_runs=len(core_times),
    )
