"""Non-parametric summary statistics and paired significance testing."""

from __future__ import annotations

import numpy as np
from scipy import stats


def summarize_numeric(values: np.ndarray | list[float]) -> dict[str, float]:
    """Compute mean, std, median, IQR, min, max, and P95 ignoring NaNs."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {k: float("nan") for k in ("n", "mean", "std", "median", "iqr", "p95", "min", "max")}
    q25, q50, q75, p95 = np.percentile(arr, [25.0, 50.0, 75.0, 95.0])
    return {
        "n": float(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(q50),
        "iqr": float(q75 - q25),
        "p95": float(p95),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def paired_bootstrap_ci(
    method_a: np.ndarray | list[float],
    method_b: np.ndarray | list[float],
    *,
    n_bootstrap: int = 5000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap confidence interval for paired mean difference `mean(A - B)`."""
    a = np.asarray(method_a, dtype=np.float64)
    b = np.asarray(method_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Paired arrays must match shape, got {a.shape} vs {b.shape}.")
    valid = np.isfinite(a) & np.isfinite(b)
    diff = a[valid] - b[valid]
    if diff.size == 0:
        return {"mean_diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0.0}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_bootstrap, diff.size))
    boot_means = diff[idx].mean(axis=1)
    alpha = 1.0 - confidence
    ci_low, ci_high = np.percentile(boot_means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "mean_diff": float(np.mean(diff)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n": float(diff.size),
    }


def paired_wilcoxon_test(
    method_a: np.ndarray | list[float],
    method_b: np.ndarray | list[float],
) -> dict[str, float]:
    """Two-sided paired Wilcoxon signed-rank test on `A - B` (robust to skewed errors)."""
    a = np.asarray(method_a, dtype=np.float64)
    b = np.asarray(method_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Paired arrays must match shape, got {a.shape} vs {b.shape}.")
    valid = np.isfinite(a) & np.isfinite(b)
    diff = a[valid] - b[valid]
    if diff.size < 2 or np.allclose(diff, 0.0):
        return {"statistic": float("nan"), "p_value": 1.0 if diff.size >= 2 else float("nan"), "n": float(diff.size)}
    res = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "n": float(diff.size),
    }
