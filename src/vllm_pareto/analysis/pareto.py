"""Pareto frontier calculation, baseline delta analysis, and SLA sizing recommendations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def compute_pareto_frontier(
    points: list[dict[str, Any]],
    x_key: str,
    y_key: str,
    maximize_x: bool = True,
    maximize_y: bool = True,
) -> list[dict[str, Any]]:
    """Return non-dominated points sorted by x_key ascending.

    A point A dominates point B iff A is at least as good as B on both axes
    and strictly better on at least one axis.
    """
    if not points:
        return []

    def _better_or_eq(a: float, b: float, maximize: bool) -> bool:
        return a >= b - 1e-9 if maximize else a <= b + 1e-9

    def _strictly_better(a: float, b: float, maximize: bool) -> bool:
        return a > b + 1e-9 if maximize else a < b - 1e-9

    frontier: list[dict[str, Any]] = []
    for idx, p in enumerate(points):
        px, py = float(p[x_key]), float(p[y_key])
        dominated = False
        for jdx, q in enumerate(points):
            if idx == jdx:
                continue
            qx, qy = float(q[x_key]), float(q[y_key])
            if (
                _better_or_eq(qx, px, maximize_x)
                and _better_or_eq(qy, py, maximize_y)
                and (_strictly_better(qx, px, maximize_x) or _strictly_better(qy, py, maximize_y))
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(p)

    frontier.sort(key=lambda r: float(r[x_key]))
    return frontier


@dataclass
class ProfileComparison:
    """Comparison of a quantized profile against the baseline profile at a reference concurrency."""

    profile_name: str
    precision_family: str
    concurrency: int
    output_tokens_per_s: float
    speedup_vs_baseline: float | None
    ttft_p95_ms: float
    itl_p95_ms: float
    composite_accuracy_pct: float
    composite_delta_pp: float | None
    json_schema_delta_pp: float | None
    nested_json_delta_pp: float | None
    tool_call_delta_pp: float | None
    model_weights_gib: float | None
    weight_vram_savings_pct: float | None
    peak_vram_gb: float
    peak_kv_cache_pct: float
    kv_cache_tokens_capacity: int | None
    kv_capacity_multiplier: float | None


@dataclass
class ParetoAnalysis:
    """Structured analysis bundle driving plots and the Markdown sizing report."""

    baseline_profile: str | None
    pareto_throughput_accuracy: list[dict[str, Any]] = field(default_factory=list)
    pareto_throughput_itl: list[dict[str, Any]] = field(default_factory=list)
    pareto_throughput_ttft: list[dict[str, Any]] = field(default_factory=list)
    comparisons_by_concurrency: dict[int, list[ProfileComparison]] = field(default_factory=dict)
    profile_accuracy_summary: dict[str, dict[str, float]] = field(default_factory=dict)
    recommendations: dict[str, dict[str, Any] | None] = field(default_factory=dict)


def _find_baseline_profile(sweep_payload: dict[str, Any]) -> str | None:
    profiles_meta = sweep_payload.get("profiles", {})
    for name, meta in profiles_meta.items():
        if meta.get("is_baseline"):
            return name
    for name, meta in profiles_meta.items():
        if meta.get("precision_family") in {"bf16", "fp16"} or name.lower() in {"bf16", "fp16"}:
            return name
    runs = sweep_payload.get("runs", [])
    return runs[0]["profile_name"] if runs else None


def analyze_sweep_results(sweep_payload: dict[str, Any]) -> ParetoAnalysis:
    """Compute Pareto frontiers, baseline deltas, and workload recommendations."""
    runs: list[dict[str, Any]] = sweep_payload.get("runs", [])
    profiles_meta: dict[str, dict[str, Any]] = sweep_payload.get("profiles", {})
    sla = sweep_payload.get("sla", {})
    max_ttft = float(sla.get("max_ttft_p95_ms", 500.0))
    max_itl = float(sla.get("max_itl_p95_ms", 50.0))
    max_drop = float(sla.get("max_accuracy_drop_pp", 2.0))

    baseline_name = _find_baseline_profile(sweep_payload)
    analysis = ParetoAnalysis(baseline_profile=baseline_name)
    if not runs:
        return analysis

    # 1. Pareto frontiers across all (precision, concurrency) points
    analysis.pareto_throughput_accuracy = compute_pareto_frontier(
        runs,
        x_key="output_tokens_per_s",
        y_key="composite_accuracy_pct",
        maximize_x=True,
        maximize_y=True,
    )
    analysis.pareto_throughput_itl = compute_pareto_frontier(
        runs,
        x_key="output_tokens_per_s",
        y_key="itl_p95_ms",
        maximize_x=True,
        maximize_y=False,
    )
    analysis.pareto_throughput_ttft = compute_pareto_frontier(
        runs,
        x_key="output_tokens_per_s",
        y_key="ttft_p95_ms",
        maximize_x=True,
        maximize_y=False,
    )

    # 2. Mean accuracy per profile across concurrencies (deterministic temp=0 should be stable)
    by_profile: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        by_profile.setdefault(run["profile_name"], []).append(run)

    for pname, pruns in by_profile.items():
        n = len(pruns)
        analysis.profile_accuracy_summary[pname] = {
            "composite_accuracy_pct": round(sum(r["composite_accuracy_pct"] for r in pruns) / n, 2),
            "json_parse_rate_pct": round(sum(r["json_parse_rate_pct"] for r in pruns) / n, 2),
            "json_schema_accuracy_pct": round(sum(r["json_schema_accuracy_pct"] for r in pruns) / n, 2),
            "flat_json_accuracy_pct": round(sum(r["flat_json_accuracy_pct"] for r in pruns) / n, 2),
            "nested_json_accuracy_pct": round(sum(r["nested_json_accuracy_pct"] for r in pruns) / n, 2),
            "tool_name_accuracy_pct": round(sum(r["tool_name_accuracy_pct"] for r in pruns) / n, 2),
            "tool_call_accuracy_pct": round(sum(r["tool_call_accuracy_pct"] for r in pruns) / n, 2),
            "single_tool_accuracy_pct": round(sum(r["single_tool_accuracy_pct"] for r in pruns) / n, 2),
            "multi_tool_accuracy_pct": round(sum(r["multi_tool_accuracy_pct"] for r in pruns) / n, 2),
        }

    # 3. Per-concurrency comparisons vs. baseline
    concurrencies = sorted({int(r["concurrency"]) for r in runs})
    base_weights_gib = (
        profiles_meta.get(baseline_name, {}).get("memory_footprint", {}).get("model_weights_gib")
        if baseline_name
        else None
    )
    base_kv_cap = (
        profiles_meta.get(baseline_name, {}).get("memory_footprint", {}).get("kv_cache_tokens_capacity")
        if baseline_name
        else None
    )

    for conc in concurrencies:
        conc_runs = [r for r in runs if int(r["concurrency"]) == conc]
        base_run = next((r for r in conc_runs if r["profile_name"] == baseline_name), None)
        comparisons: list[ProfileComparison] = []

        for r in conc_runs:
            pname = r["profile_name"]
            pmeta = profiles_meta.get(pname, {})
            fp = pmeta.get("memory_footprint", {})
            w_gib = fp.get("model_weights_gib")
            kv_cap = fp.get("kv_cache_tokens_capacity")

            weight_savings_pct = None
            if base_weights_gib and w_gib is not None and base_weights_gib > 0:
                weight_savings_pct = round((1.0 - w_gib / base_weights_gib) * 100.0, 1)

            kv_mult = None
            if base_kv_cap and kv_cap is not None and base_kv_cap > 0:
                kv_mult = round(kv_cap / base_kv_cap, 2)

            speedup = None
            comp_delta = None
            schema_delta = None
            nested_delta = None
            tool_delta = None
            if base_run is not None:
                if base_run["output_tokens_per_s"] > 0:
                    speedup = round(r["output_tokens_per_s"] / base_run["output_tokens_per_s"], 2)
                comp_delta = round(r["composite_accuracy_pct"] - base_run["composite_accuracy_pct"], 2)
                schema_delta = round(r["json_schema_accuracy_pct"] - base_run["json_schema_accuracy_pct"], 2)
                nested_delta = round(r["nested_json_accuracy_pct"] - base_run["nested_json_accuracy_pct"], 2)
                tool_delta = round(r["tool_call_accuracy_pct"] - base_run["tool_call_accuracy_pct"], 2)

            gpu_tel = r.get("telemetry", {}).get("gpu", {})
            vllm_tel = r.get("telemetry", {}).get("vllm", {})

            comparisons.append(
                ProfileComparison(
                    profile_name=pname,
                    precision_family=r.get("precision_family", "custom"),
                    concurrency=conc,
                    output_tokens_per_s=float(r["output_tokens_per_s"]),
                    speedup_vs_baseline=speedup,
                    ttft_p95_ms=float(r["ttft_p95_ms"]),
                    itl_p95_ms=float(r["itl_p95_ms"]),
                    composite_accuracy_pct=float(r["composite_accuracy_pct"]),
                    composite_delta_pp=comp_delta,
                    json_schema_delta_pp=schema_delta,
                    nested_json_delta_pp=nested_delta,
                    tool_call_delta_pp=tool_delta,
                    model_weights_gib=w_gib,
                    weight_vram_savings_pct=weight_savings_pct,
                    peak_vram_gb=float(gpu_tel.get("peak_vram_gb", 0.0)),
                    peak_kv_cache_pct=float(vllm_tel.get("peak_kv_cache_pct", 0.0)),
                    kv_cache_tokens_capacity=kv_cap,
                    kv_capacity_multiplier=kv_mult,
                )
            )
        analysis.comparisons_by_concurrency[conc] = comparisons

    # 4. Workload sizing recommendations
    baseline_acc = (
        analysis.profile_accuracy_summary[baseline_name]["composite_accuracy_pct"]
        if baseline_name and baseline_name in analysis.profile_accuracy_summary
        else max(r["composite_accuracy_pct"] for r in runs)
    )

    sla_compliant = [
        r
        for r in runs
        if r["ttft_p95_ms"] <= max_ttft
        and r["itl_p95_ms"] <= max_itl
        and (baseline_acc - r["composite_accuracy_pct"]) <= max_drop
        and r.get("error_rate_pct", 0.0) <= 1.0
    ]

    analysis.recommendations["interactive_sla"] = (
        max(sla_compliant, key=lambda r: (r["output_tokens_per_s"], r["composite_accuracy_pct"]))
        if sla_compliant
        else None
    )

    quality_safe = [
        r
        for r in runs
        if (baseline_acc - r["composite_accuracy_pct"]) <= max_drop
        and r.get("error_rate_pct", 0.0) <= 1.0
    ]
    analysis.recommendations["max_throughput_quality_safe"] = (
        max(quality_safe, key=lambda r: r["output_tokens_per_s"])
        if quality_safe
        else max(runs, key=lambda r: r["output_tokens_per_s"])
    )

    analysis.recommendations["highest_accuracy"] = max(
        runs,
        key=lambda r: (r["composite_accuracy_pct"], r["output_tokens_per_s"]),
    )

    return analysis
