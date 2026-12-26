"""Automated selector for hardest scenes and Hybrid-vs-DIS regressions."""

from __future__ import annotations

import pandas as pd


def select_failure_cases(
    per_pair_df: pd.DataFrame,
    *,
    dataset_name: str,
    primary_method: str,
    baseline_method: str | None = None,
    top_k: int = 5,
) -> dict[str, pd.DataFrame]:
    """Return top worst-EPE scenes and (optionally) worst regressions vs. baseline."""
    sub = per_pair_df[per_pair_df["dataset"] == dataset_name]
    prim = sub[sub["method"] == primary_method].copy()
    result: dict[str, pd.DataFrame] = {
        "worst_aepe": prim.sort_values("aepe", ascending=False).head(top_k).reset_index(drop=True)
    }

    if baseline_method is not None:
        base = sub[sub["method"] == baseline_method][["sample_id", "aepe"]].rename(
            columns={"aepe": "baseline_aepe"}
        )
        merged = prim.merge(base, on="sample_id", how="inner")
        merged["delta_aepe"] = merged["aepe"] - merged["baseline_aepe"]
        result["worst_regressions"] = (
            merged.sort_values("delta_aepe", ascending=False).head(top_k).reset_index(drop=True)
        )
        result["best_improvements"] = (
            merged.sort_values("delta_aepe", ascending=True).head(top_k).reset_index(drop=True)
        )
    return result
