"""Automated Markdown sizing report generator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vllm_pareto.analysis.pareto import ParetoAnalysis, ProfileComparison


def _fmt_delta(val: float | None, suffix: str = " pp") -> str:
    if val is None:
        return "—"
    sign = "+" if val > 0 else ""
    return f"{sign}{val:.2f}{suffix}"


def _build_executive_highlights(
    sweep_payload: dict[str, Any],
    analysis: ParetoAnalysis,
) -> list[str]:
    """Generate concrete natural-language sizing callouts at a target high concurrency."""
    concs = sorted(analysis.comparisons_by_concurrency.keys())
    if not concs:
        return ["No completed benchmark runs available."]

    # Prefer concurrency 16 (matching common serving sizing targets), else highest available
    ref_conc = 16 if 16 in analysis.comparisons_by_concurrency else concs[-1]
    comps: list[ProfileComparison] = analysis.comparisons_by_concurrency[ref_conc]
    base_name = analysis.baseline_profile

    highlights: list[str] = []
    for c in comps:
        if c.profile_name == base_name:
            continue
        parts: list[str] = []
        if c.weight_vram_savings_pct is not None and c.model_weights_gib is not None:
            vram_phrase = f"saves **{c.weight_vram_savings_pct:.1f}%** model weight VRAM ({c.model_weights_gib:.2f} GiB)"
            if c.kv_capacity_multiplier is not None and c.kv_capacity_multiplier > 1.01:
                vram_phrase += f" and expands KV-cache capacity **{c.kv_capacity_multiplier:.2f}x**"
            parts.append(vram_phrase)
        if c.speedup_vs_baseline is not None:
            parts.append(
                f"reaches **{c.output_tokens_per_s:.1f} tok/s** ({c.speedup_vs_baseline:.2f}x vs. `{base_name}`)"
            )
        if c.composite_delta_pp is not None:
            drop_desc = (
                f"**{_fmt_delta(c.composite_delta_pp)}** composite accuracy"
                if abs(c.composite_delta_pp) >= 0.05
                else "**<0.1 pp** composite accuracy change"
            )
            parts.append(f"with {drop_desc}")
        if c.nested_json_delta_pp is not None and abs(c.nested_json_delta_pp) >= 0.5:
            verb = "degrades" if c.nested_json_delta_pp < 0 else "improves"
            parts.append(f"and {verb} nested JSON by **{abs(c.nested_json_delta_pp):.2f} pp**")
        if c.tool_call_delta_pp is not None and abs(c.tool_call_delta_pp) >= 0.5:
            verb = "degrades" if c.tool_call_delta_pp < 0 else "improves"
            parts.append(f"while tool-calling {verb} by **{abs(c.tool_call_delta_pp):.2f} pp**")

        if parts:
            highlights.append(
                f"- **At {ref_conc} concurrent users, `{c.profile_name}`** " + ", ".join(parts) + "."
            )

    if not highlights and comps:
        top = max(comps, key=lambda item: item.output_tokens_per_s)
        highlights.append(
            f"- **At {ref_conc} concurrent users, `{top.profile_name}`** achieved "
            f"**{top.output_tokens_per_s:.1f} output tok/s** at **{top.ttft_p95_ms:.1f} ms p95 TTFT**, "
            f"**{top.itl_p95_ms:.1f} ms p95 ITL**, and **{top.composite_accuracy_pct:.1f}%** composite accuracy."
        )

    # Highlight best SLA-compliant config
    sla_cfg = analysis.recommendations.get("interactive_sla")
    sla = sweep_payload.get("sla", {})
    if sla_cfg:
        highlights.append(
            f"- **Recommended Interactive Production Config** (meeting p95 TTFT ≤ {sla.get('max_ttft_p95_ms', 500):.0f} ms, "
            f"p95 ITL ≤ {sla.get('max_itl_p95_ms', 50):.0f} ms, ≤ {sla.get('max_accuracy_drop_pp', 2.0):.1f} pp drop): "
            f"**`{sla_cfg['profile_name']}` @ concurrency {sla_cfg['concurrency']}** "
            f"({sla_cfg['output_tokens_per_s']:.1f} tok/s, {sla_cfg['composite_accuracy_pct']:.1f}% accuracy)."
        )
    else:
        highlights.append(
            f"- **SLA Note:** No configuration met all strict interactive SLA limits simultaneously "
            f"(p95 TTFT ≤ {sla.get('max_ttft_p95_ms', 500):.0f} ms, p95 ITL ≤ {sla.get('max_itl_p95_ms', 50):.0f} ms, "
            f"≤ {sla.get('max_accuracy_drop_pp', 2.0):.1f} pp accuracy drop); consider tightening batch concurrency or upgrading GPU memory bandwidth."
        )

    return highlights


def generate_sizing_report(
    sweep_payload: dict[str, Any],
    analysis: ParetoAnalysis,
    plot_paths: dict[str, Path],
    report_path: Path,
) -> Path:
    """Render a comprehensive Markdown sizing report with embedded Pareto charts."""
    hw = sweep_payload.get("hardware") or {}
    sla = sweep_payload.get("sla") or {}
    runs: list[dict[str, Any]] = sweep_payload.get("runs", [])
    profiles_meta: dict[str, dict[str, Any]] = sweep_payload.get("profiles", {})
    skipped: list[dict[str, Any]] = sweep_payload.get("skipped_profiles", [])

    lines: list[str] = []
    lines.append(f"# vLLM Quantization & Concurrency Sizing Report — `{sweep_payload.get('name', 'sweep')}`")
    lines.append("")
    if sweep_payload.get("description"):
        lines.append(f"> {sweep_payload['description']}")
        lines.append("")

    # Metadata block
    lines.append("## 1. Environment & Benchmark Configuration")
    lines.append("")
    lines.append("| Parameter | Value |")
    lines.append("| :--- | :--- |")
    lines.append(f"| **Timestamp (UTC)** | `{sweep_payload.get('timestamp_utc', 'N/A')}` |")
    if hw:
        lines.append(
            f"| **GPU Hardware** | `{hw.get('name', 'Unknown')}` ({hw.get('total_vram_gb', 0)} GB VRAM, {hw.get('sm', 'N/A')}, Driver `{hw.get('driver_version', 'N/A')}`) |"
        )
    lines.append(f"| **vLLM Version** | `{sweep_payload.get('vllm_version', 'external')}` |")
    lines.append(f"| **Decoding Mode** | `{sweep_payload.get('decoding_mode', 'unconstrained')}` |")
    lines.append(f"| **Eval Dataset** | `{sweep_payload.get('dataset_path', 'N/A')}` ({sweep_payload.get('dataset_size', 0)} tasks: Flat JSON, Nested JSON, Single Tool, Multi/Edge Tool) |")
    lines.append(f"| **Concurrency Sweep** | `{sweep_payload.get('concurrencies', [])}` |")
    lines.append(f"| **Baseline Profile** | `{analysis.baseline_profile or 'N/A'}` |")
    lines.append(
        f"| **Target SLA** | p95 TTFT ≤ `{sla.get('max_ttft_p95_ms', 500):.0f} ms`, "
        f"p95 ITL ≤ `{sla.get('max_itl_p95_ms', 50):.0f} ms`, "
        f"Accuracy Drop ≤ `{sla.get('max_accuracy_drop_pp', 2.0):.1f} pp` |"
    )
    lines.append("")

    if skipped:
        lines.append("### Hardware-Gated / Skipped Profiles")
        lines.append("")
        for s in skipped:
            clean_reason = " ".join(str(s["reason"]).splitlines()[:1]).strip()
            lines.append(f"- **`{s['name']}`** (`{s['model']}`): skipped — {clean_reason}")
        lines.append("")

    # Executive Summary
    lines.append("## 2. Executive Sizing Findings")
    lines.append("")
    lines.extend(_build_executive_highlights(sweep_payload, analysis))
    lines.append("")

    # Workload Recommendations Table
    lines.append("### Workload Sizing Recommendations")
    lines.append("")
    lines.append("| Workload Profile | Selected Config | Output tok/s | p95 TTFT | p95 ITL | Composite Acc | Nested JSON | Tool-Call |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    rec_labels = [
        ("interactive_sla", "Interactive Chat / Agent SLA"),
        ("max_throughput_quality_safe", "Max Throughput (Quality-Safe)"),
        ("highest_accuracy", "Strictest Accuracy"),
    ]
    for key, label in rec_labels:
        rec = analysis.recommendations.get(key)
        if rec:
            lines.append(
                f"| **{label}** | `{rec['profile_name']}` @ `c={rec['concurrency']}` | "
                f"{rec['output_tokens_per_s']:.1f} | {rec['ttft_p95_ms']:.1f} ms | "
                f"{rec['itl_p95_ms']:.1f} ms | {rec['composite_accuracy_pct']:.1f}% | "
                f"{rec['nested_json_accuracy_pct']:.1f}% | {rec['tool_call_accuracy_pct']:.1f}% |"
            )
        else:
            lines.append(f"| **{label}** | *None met strict SLA* | — | — | — | — | — | — |")
    lines.append("")

    # Visual Pareto Plots
    lines.append("## 3. Joint Pareto Frontier & Systems Scaling Plots")
    lines.append("")
    plot_titles = [
        ("pareto_throughput_accuracy", "Throughput vs. Structured-Output & Tool-Call Accuracy Pareto Frontier"),
        ("latency_scaling", "p95 TTFT & p95 ITL Scaling vs. Aggregate Throughput"),
        ("vram_kv_cache", "Model Weight VRAM, KV-Cache Pool Capacity & Peak Utilization"),
        ("accuracy_breakdown", "Task-Category Accuracy & Quantization Degradation vs. Baseline"),
    ]
    for key, title in plot_titles:
        p = plot_paths.get(key)
        if p and p.exists():
            try:
                rel = p.relative_to(report_path.parent)
            except ValueError:
                rel = p
            lines.append(f"### {title}")
            lines.append("")
            lines.append(f"![{title}]({rel.as_posix()})")
            lines.append("")

    # Model Memory Footprint Table
    lines.append("## 4. Precision Memory Footprint & KV-Cache Capacity")
    lines.append("")
    lines.append("| Profile | Model | Quantization | KV Cache Dtype | Model Weights (GiB) | KV-Cache Pool (tokens) | Startup Time |")
    lines.append("| :--- | :--- | :--- | :--- | ---: | ---: | ---: |")
    for pname, pmeta in profiles_meta.items():
        fp = pmeta.get("memory_footprint", {})
        w_str = f"{fp['model_weights_gib']:.2f}" if fp.get("model_weights_gib") is not None else "—"
        kv_str = f"{fp['kv_cache_tokens_capacity']:,}" if fp.get("kv_cache_tokens_capacity") is not None else "—"
        st_str = f"{pmeta['startup_time_s']:.1f}s" if pmeta.get("startup_time_s") is not None else "—"
        pfam = pmeta.get("precision_family", "custom")
        q_str = pmeta.get("quantization") or (
            f"checkpoint ({pfam})" if pfam not in {"bf16", "fp16", "custom"} else "none"
        )
        lines.append(
            f"| `{pname}` | `{pmeta.get('model', 'N/A')}` | `{q_str}` | "
            f"`{pmeta.get('kv_cache_dtype', 'auto')}` | {w_str} | {kv_str} | {st_str} |"
        )
    lines.append("")

    # Accuracy Breakdown Summary by Precision
    lines.append("## 5. Structured-Output & Tool-Calling Accuracy by Precision")
    lines.append("")
    base_summary = analysis.profile_accuracy_summary.get(analysis.baseline_profile or "", {})
    lines.append(
        "| Profile | Composite Acc | Δ vs Base | JSON Parse | JSON Schema | Flat JSON | Nested JSON (Depth 3-4) | Single Tool | Multi/Edge Tool |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for pname, stats in analysis.profile_accuracy_summary.items():
        delta = (
            stats["composite_accuracy_pct"] - base_summary["composite_accuracy_pct"]
            if base_summary and pname != analysis.baseline_profile
            else (0.0 if pname == analysis.baseline_profile else None)
        )
        delta_str = "baseline" if pname == analysis.baseline_profile else _fmt_delta(delta)
        lines.append(
            f"| `{pname}` | **{stats['composite_accuracy_pct']:.1f}%** | {delta_str} | "
            f"{stats['json_parse_rate_pct']:.1f}% | {stats['json_schema_accuracy_pct']:.1f}% | "
            f"{stats['flat_json_accuracy_pct']:.1f}% | {stats['nested_json_accuracy_pct']:.1f}% | "
            f"{stats['single_tool_accuracy_pct']:.1f}% | {stats['multi_tool_accuracy_pct']:.1f}% |"
        )
    lines.append("")

    # Complete Sweep Results Matrix
    lines.append("## 6. Full Precision × Concurrency Telemetry Matrix")
    lines.append("")
    lines.append(
        "| Profile | Conc | Out tok/s | Req/s | TTFT p50/p95 (ms) | ITL p50/p95 (ms) | Peak KV% | Preempts | Peak VRAM | tok/s/W | Comp Acc | Pareto? |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")

    pareto_keys = {
        (r["profile_name"], int(r["concurrency"])) for r in analysis.pareto_throughput_accuracy
    }
    for r in sorted(runs, key=lambda x: (x["profile_name"], int(x["concurrency"]))):
        gpu = r.get("telemetry", {}).get("gpu", {})
        vllm = r.get("telemetry", {}).get("vllm", {})
        is_pareto = "★" if (r["profile_name"], int(r["concurrency"])) in pareto_keys else ""
        tpw = r.get("tokens_per_s_per_watt", 0.0)
        tpw_str = f"{tpw:.2f}" if tpw > 0 else "—"
        lines.append(
            f"| `{r['profile_name']}` | {r['concurrency']} | {r['output_tokens_per_s']:.1f} | "
            f"{r['requests_per_s']:.2f} | {r['ttft_p50_ms']:.0f} / {r['ttft_p95_ms']:.0f} | "
            f"{r['itl_p50_ms']:.1f} / {r['itl_p95_ms']:.1f} | {vllm.get('peak_kv_cache_pct', 0.0):.1f}% | "
            f"{vllm.get('preemptions_delta', 0)} | {gpu.get('peak_vram_gb', 0.0):.2f} GiB | "
            f"{tpw_str} | {r['composite_accuracy_pct']:.1f}% | {is_pareto} |"
        )
    lines.append("")
    lines.append(
        "*`★` denotes a point on the 2D Throughput vs. Composite Accuracy Pareto frontier (non-dominated).*"
    )
    lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
