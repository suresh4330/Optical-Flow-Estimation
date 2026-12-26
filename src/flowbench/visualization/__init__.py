"""Publication-quality optical flow visualizations and report table generators."""

from flowbench.visualization.colorwheel import flow_to_color, make_colorwheel, render_colorwheel_legend
from flowbench.visualization.comparisons import plot_delta_epe_map, plot_qualitative_grid
from flowbench.visualization.failure_cases import export_failure_cases_tables, select_failure_cases
from flowbench.visualization.plots import (
    plot_ablation_deltas,
    plot_pareto_accuracy_vs_fps,
    plot_regime_breakdown,
    plot_training_curves,
    plot_uncertainty_calibration,
)
from flowbench.visualization.tables import (
    build_paired_stats_dataframe,
    build_summary_dataframe,
    generate_latex_table,
    generate_markdown_summary_table,
    generate_paired_stats_table,
)

__all__ = [
    "build_paired_stats_dataframe",
    "build_summary_dataframe",
    "export_failure_cases_tables",
    "flow_to_color",
    "generate_latex_table",
    "generate_markdown_summary_table",
    "generate_paired_stats_table",
    "make_colorwheel",
    "plot_ablation_deltas",
    "plot_delta_epe_map",
    "plot_pareto_accuracy_vs_fps",
    "plot_qualitative_grid",
    "plot_regime_breakdown",
    "plot_training_curves",
    "plot_uncertainty_calibration",
    "render_colorwheel_legend",
    "select_failure_cases",
]
