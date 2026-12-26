"""Automated selector and exporter for hardest scenes and Hybrid-vs-DIS regressions."""

from __future__ import annotations

from pathlib import Path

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
        if not merged.empty:
            merged["delta_aepe"] = merged["aepe"] - merged["baseline_aepe"]
            result["worst_regressions"] = (
                merged.sort_values("delta_aepe", ascending=False).head(top_k).reset_index(drop=True)
            )
            result["best_improvements"] = (
                merged.sort_values("delta_aepe", ascending=True).head(top_k).reset_index(drop=True)
            )
    return result


def export_failure_cases_tables(
    per_pair_df: pd.DataFrame,
    *,
    dataset_name: str,
    output_dir: str | Path,
    primary_candidates: tuple[str, ...] = ("hybrid_pilot_2048", "hybrid_dis_cnn"),
    baseline_candidates: tuple[str, ...] = ("dis_medium", "dis_fast"),
    top_k: int = 5,
) -> tuple[Path | None, Path | None]:
    """Write Markdown and CSV failure-case analysis tables from verified per-pair logs."""
    sub = per_pair_df[per_pair_df["dataset"] == dataset_name]
    if sub.empty:
        return None, None

    methods = set(sub["method"].astype(str).unique())
    primary = next((m for m in primary_candidates if m in methods), None)
    if primary is None:
        primary = sorted(methods)[0]
    baseline = next((m for m in baseline_candidates if m in methods and m != primary), None)

    cases = select_failure_cases(
        sub,
        dataset_name=dataset_name,
        primary_method=primary,
        baseline_method=baseline,
        top_k=top_k,
    )
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{dataset_name}_failure_cases.md"
    csv_path = out_dir / f"{dataset_name}_failure_cases.csv"

    cols = [
        c
        for c in ("sample_id", "sequence", "aepe", "baseline_aepe", "delta_aepe", "aae_deg", "fl_all", "acc_1px_pct")
        if c in set().union(*(df.columns for df in cases.values()))
    ]
    combined_rows: list[pd.DataFrame] = []
    md_parts = [f"# Failure-Case Analysis — `{dataset_name}` (`{primary}`" + (f" vs. `{baseline}`" if baseline else "") + ")\n"]

    section_titles = {
        "worst_aepe": f"Top {top_k} Highest-AEPE Cases (`{primary}`)",
        "worst_regressions": f"Top {top_k} Worst Regressions (`{primary} − {baseline}`, ΔAEPE > 0 = worse)",
        "best_improvements": f"Top {top_k} Best Improvements (`{primary} − {baseline}`, ΔAEPE < 0 = better)",
    }
    for key, frame in cases.items():
        if frame.empty:
            continue
        keep = [c for c in cols if c in frame.columns]
        md_parts.append(f"## {section_titles.get(key, key)}\n")
        md_parts.append(frame[keep].to_markdown(index=False) + "\n")
        tagged = frame[keep].copy()
        tagged.insert(0, "category", key)
        combined_rows.append(tagged)

    md_path.write_text("\n".join(md_parts), encoding="utf-8")
    if combined_rows:
        pd.concat(combined_rows, ignore_index=True).to_csv(csv_path, index=False)
    return md_path, csv_path
