"""Pareto frontier computation, publication plots, and Markdown sizing reports."""

from vllm_pareto.analysis.pareto import (
    ParetoAnalysis,
    analyze_sweep_results,
    compute_pareto_frontier,
)
from vllm_pareto.analysis.plots import generate_all_plots
from vllm_pareto.analysis.report import generate_sizing_report

__all__ = [
    "ParetoAnalysis",
    "analyze_sweep_results",
    "compute_pareto_frontier",
    "generate_all_plots",
    "generate_sizing_report",
]
