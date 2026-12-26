"""Markdown and LaTeX summary table generation strictly from verified run logs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from flowbench.evaluation.stats import paired_bootstrap_ci, paired_wilcoxon_test


def _fmt_stat(stat_dict: dict[str, float] | None, decimals: int = 3) -> str:
    if not stat_dict:
        return "PENDING"
    mean = stat_dict.get("mean", float("nan"))
    std = stat_dict.get("std", float("nan"))
    if not np.isfinite(mean):
        return "N/A"
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}" if np.isfinite(std) else f"{mean:.{decimals}f}"


def build_summary_dataframe(
    summaries: list[dict[str, Any]],
    dataset_name: str,
) -> pd.DataFrame:
    """Build a structured comparison DataFrame (CSV/Markdown single source of truth)."""
    rows = [s for s in summaries if s.get("dataset") == dataset_name]
    table_rows: list[dict[str, Any]] = []
    for s in rows:
        meta = s["metadata"]
        m = s["metrics"]
        zs = meta.get("is_zero_shot")
        domain = "N/A (classical)" if zs is None else ("zero-shot" if zs else "in-domain")
        params_m = f"{meta.get('total_params', 0) / 1e6:.2f}M" if meta.get("total_params", 0) > 0 else "0"
        fps_e2e = s.get("fps_e2e_median", float("nan"))
        fps_core = s.get("fps_core_median", float("nan"))
        rss_delta = s.get("rss_delta_mb")
        table_rows.append(
            {
                "Method": s.get("method_label", meta["name"]),
                "Family": meta["family"],
                "Device": meta["device"],
                "Eval Domain": domain,
                "Params": params_m,
                "Total Params": int(meta.get("total_params", 0)),
                "AEPE (px)": _fmt_stat(m.get("aepe")),
                "AEPE Mean": m.get("aepe", {}).get("mean", float("nan")),
                "AEPE Std": m.get("aepe", {}).get("std", float("nan")),
                "AAE (deg)": _fmt_stat(m.get("aae_deg"), 2),
                "Fl-all (%)": _fmt_stat(m.get("fl_all"), 2),
                "Acc<1px (%)": _fmt_stat(m.get("acc_1px_pct"), 1),
                "Acc<3px (%)": _fmt_stat(m.get("acc_3px_pct"), 1),
                "Acc<5px (%)": _fmt_stat(m.get("acc_5px_pct"), 1),
                "Core FPS (med)": f"{fps_core:.2f}" if np.isfinite(fps_core) else "N/A",
                "E2E FPS (med)": f"{fps_e2e:.2f}" if np.isfinite(fps_e2e) else "N/A",
                "Core ms (med)": m.get("core_time_ms", {}).get("median", float("nan")),
                "E2E ms (med)": m.get("end_to_end_ms", {}).get("median", float("nan")),
                "VRAM (MiB)": f"{s['peak_vram_mb']:.0f}" if s.get("peak_vram_mb") else "—",
                "RSS Δ (MiB)": f"{rss_delta:.1f}" if rss_delta is not None and np.isfinite(rss_delta) else "—",
                "Num Pairs": int(s.get("num_pairs", 0)),
                "Trained On": meta.get("trained_on") or "",
                "Checkpoint SHA256": meta.get("checkpoint_sha256") or "",
            }
        )
    return pd.DataFrame(table_rows)


def generate_markdown_summary_table(
    summaries: list[dict[str, Any]],
    dataset_name: str,
    *,
    skipped: list[dict[str, str]] | None = None,
    run_status: str | None = None,
    evaluation_note: str | None = None,
) -> str:
    """Build a Markdown comparison table with device, domain, disclosure notes, and skipped items."""
    parts: list[str] = []
    if run_status and run_status != "completed":
        parts.append(f"> **Run Status:** `{run_status}` — some requested methods or datasets did not execute.\n")
    if evaluation_note:
        parts.append(f"> **Evaluation Note:** {evaluation_note}\n")

    summary_df = build_summary_dataframe(summaries, dataset_name)
    if summary_df.empty:
        parts.append(f"_No verified results recorded for `{dataset_name}` yet (`PENDING`)._\n")
    else:
        display_cols = [
            "Method",
            "Family",
            "Device",
            "Eval Domain",
            "Params",
            "AEPE (px)",
            "AAE (deg)",
            "Fl-all (%)",
            "Acc<1px (%)",
            "Acc<3px (%)",
            "Acc<5px (%)",
            "Core FPS (med)",
            "E2E FPS (med)",
            "VRAM (MiB)",
            "RSS Δ (MiB)",
        ]
        parts.append(summary_df[display_cols].to_markdown(index=False))

    ds_skipped = [
        item for item in (skipped or []) if item.get("dataset") in (dataset_name, "<all>", None)
    ]
    if ds_skipped:
        skip_df = pd.DataFrame(
            [
                {
                    "Skipped Method": item.get("method", "unknown"),
                    "Dataset": item.get("dataset", dataset_name),
                    "Status": "NOT EXECUTED",
                    "Reason": item.get("reason", ""),
                }
                for item in ds_skipped
            ]
        )
        parts.append("\n### Missing / Skipped Methods & Datasets (Not Executed)\n\n" + skip_df.to_markdown(index=False))

    return "\n".join(parts)


def generate_latex_table(
    summaries: list[dict[str, Any]],
    dataset_name: str,
    *,
    caption: str | None = None,
    label: str | None = None,
    skipped: list[dict[str, str]] | None = None,
    run_status: str | None = None,
    evaluation_note: str | None = None,
) -> str:
    """Build a clean booktabs LaTeX table carrying status, disclosures, and full metrics."""
    rows = [s for s in summaries if s.get("dataset") == dataset_name]
    if not rows:
        return f"% No verified results for {dataset_name} yet (PENDING).\n"

    lines: list[str] = []
    if run_status:
        lines.append(f"% Run status: {run_status}")
    if evaluation_note:
        lines.append(f"% Evaluation note: {evaluation_note}")
    ds_skipped = [
        item for item in (skipped or []) if item.get("dataset") in (dataset_name, "<all>", None)
    ]
    if ds_skipped:
        lines.append(
            "% Skipped (not executed): "
            + ", ".join(str(item.get("method", "unknown")) for item in ds_skipped)
        )

    lines.extend(
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{lllcccccccc}",
            r"\toprule",
            r"Method & Device & Domain & Params & AEPE (px) & AAE (deg) & Fl-all (\%) & Acc$<$1px (\%) & Core FPS & E2E FPS & VRAM (MiB) \\",
            r"\midrule",
        ]
    )
    for s in rows:
        meta = s["metadata"]
        m = s["metrics"]
        zs = meta.get("is_zero_shot")
        domain = "classical" if zs is None else ("zero-shot" if zs else "in-domain")
        params_m = f"{meta.get('total_params', 0) / 1e6:.2f}M" if meta.get("total_params", 0) > 0 else "0"
        fps_core = s.get("fps_core_median", float("nan"))
        fps_e2e = s.get("fps_e2e_median", float("nan"))
        core_str = f"{fps_core:.2f}" if np.isfinite(fps_core) else "--"
        e2e_str = f"{fps_e2e:.2f}" if np.isfinite(fps_e2e) else "--"
        vram_str = f"{s['peak_vram_mb']:.0f}" if s.get("peak_vram_mb") else "--"
        name = str(s.get("method_label", meta["name"])).replace("_", r"\_")
        lines.append(
            f"{name} & {meta['device']} & {domain} & {params_m} & "
            f"{_fmt_stat(m.get('aepe'))} & {_fmt_stat(m.get('aae_deg'), 2)} & "
            f"{_fmt_stat(m.get('fl_all'), 2)} & {_fmt_stat(m.get('acc_1px_pct'), 1)} & "
            f"{core_str} & {e2e_str} & {vram_str} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}"])
    if caption:
        lines.append(rf"\caption{{{caption}}}")
    if label:
        lines.append(rf"\label{{{label}}}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def build_paired_stats_dataframe(
    per_pair_df: pd.DataFrame,
    dataset_name: str,
    pairs: list[tuple[str, str]],
    *,
    metric_col: str = "aepe",
    seed: int = 42,
) -> pd.DataFrame:
    """Compute paired bootstrap 95% CIs and Wilcoxon p-values as a DataFrame."""
    sub = per_pair_df[per_pair_df["dataset"] == dataset_name]
    out_rows: list[dict[str, Any]] = []
    for method_a, method_b in pairs:
        da = sub[sub["method"] == method_a][["sample_id", metric_col]].rename(columns={metric_col: "a"})
        db = sub[sub["method"] == method_b][["sample_id", metric_col]].rename(columns={metric_col: "b"})
        merged = da.merge(db, on="sample_id", how="inner")
        if merged.empty:
            continue
        boot = paired_bootstrap_ci(merged["a"].to_numpy(), merged["b"].to_numpy(), seed=seed)
        wilc = paired_wilcoxon_test(merged["a"].to_numpy(), merged["b"].to_numpy())
        out_rows.append(
            {
                "Comparison (A − B)": f"{method_a} − {method_b}",
                "N Pairs": int(boot["n"]),
                f"Mean Δ{metric_col}": f"{boot['mean_diff']:+.4f}",
                "95% Bootstrap CI": f"[{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}]",
                "Wilcoxon p-value": f"{wilc['p_value']:.3e}" if np.isfinite(wilc["p_value"]) else "N/A",
            }
        )
    return pd.DataFrame(out_rows)


def generate_paired_stats_table(
    per_pair_df: pd.DataFrame,
    dataset_name: str,
    pairs: list[tuple[str, str]],
    *,
    metric_col: str = "aepe",
    seed: int = 42,
) -> str:
    """Compute paired bootstrap 95% CIs and Wilcoxon p-values between method pairs."""
    stats_df = build_paired_stats_dataframe(
        per_pair_df, dataset_name, pairs, metric_col=metric_col, seed=seed
    )
    if stats_df.empty:
        return "_No overlapping paired samples available for significance tests._\n"
    return stats_df.to_markdown(index=False)
