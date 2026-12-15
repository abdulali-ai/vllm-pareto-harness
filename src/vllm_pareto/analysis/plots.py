"""Publication-quality Pareto frontier, latency scaling, KV-cache, and accuracy plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from vllm_pareto.analysis.pareto import ParetoAnalysis, compute_pareto_frontier


# Colorblind-safe palette keyed by common precision names
_PRECISION_COLORS = {
    "bf16": "#1f77b4",
    "fp16": "#3b82f6",
    "fp8": "#10b981",
    "fp8_dynamic": "#10b981",
    "fp8_kv8": "#059669",
    "awq": "#f59e0b",
    "gptq": "#f97316",
    "nvfp4": "#8b5cf6",
}
_FALLBACK_COLORS = ["#ef4444", "#06b6d4", "#ec4899", "#6366f1", "#84cc16"]
_MARKERS = ["o", "s", "^", "D", "P", "v", "*"]


def _style_axes(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="--", alpha=0.35, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#64748b")
    ax.spines["bottom"].set_color("#64748b")


def _profile_style_map(profile_names: list[str]) -> dict[str, tuple[str, str]]:
    mapping: dict[str, tuple[str, str]] = {}
    fallback_idx = 0
    for idx, name in enumerate(profile_names):
        key = name.lower()
        color = _PRECISION_COLORS.get(key)
        if color is None:
            for prefix, c in _PRECISION_COLORS.items():
                if key.startswith(prefix):
                    color = c
                    break
        if color is None:
            color = _FALLBACK_COLORS[fallback_idx % len(_FALLBACK_COLORS)]
            fallback_idx += 1
        marker = _MARKERS[idx % len(_MARKERS)]
        mapping[name] = (color, marker)
    return mapping


def _group_runs_by_profile(runs: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        grouped.setdefault(run["profile_name"], []).append(run)
    for pruns in grouped.values():
        pruns.sort(key=lambda r: int(r["concurrency"]))
    return grouped


def plot_pareto_throughput_vs_accuracy(
    runs: list[dict[str, Any]],
    analysis: ParetoAnalysis,
    out_path: Path,
) -> Path:
    """Two-panel joint Pareto frontier: Throughput vs Composite & Nested-JSON/Tool Accuracy."""
    grouped = _group_runs_by_profile(runs)
    styles = _profile_style_map(list(grouped.keys()))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=180)
    fig.patch.set_facecolor("white")

    # Left panel: Aggregate Output tok/s vs Composite Accuracy
    y_offsets = [-11, 6, -11, 6, -11]
    for p_idx, (pname, pruns) in enumerate(grouped.items()):
        color, marker = styles[pname]
        xs = [r["output_tokens_per_s"] for r in pruns]
        ys = [r["composite_accuracy_pct"] for r in pruns]
        ax1.plot(xs, ys, color=color, marker=marker, linewidth=2.0, markersize=7.5, label=pname, alpha=0.9)
        dy = y_offsets[p_idx % len(y_offsets)]
        for r in pruns:
            ax1.annotate(
                f"c={r['concurrency']}",
                (r["output_tokens_per_s"], r["composite_accuracy_pct"]),
                textcoords="offset points",
                xytext=(4, dy),
                fontsize=7.5,
                color=color,
            )

    if analysis.pareto_throughput_accuracy:
        px = [r["output_tokens_per_s"] for r in analysis.pareto_throughput_accuracy]
        py = [r["composite_accuracy_pct"] for r in analysis.pareto_throughput_accuracy]
        ax1.plot(
            px,
            py,
            linestyle="--",
            color="#dc2626",
            linewidth=1.8,
            label="Pareto frontier",
            zorder=5,
        )
        ax1.scatter(px, py, s=110, facecolors="none", edgecolors="#dc2626", linewidths=1.8, zorder=6)

    ax1.set_title("Joint Pareto Frontier: Throughput vs. Composite Accuracy", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Aggregate Output Throughput (tokens / sec)", fontsize=10)
    ax1.set_ylabel("Composite Structured & Tool Accuracy (%)", fontsize=10)
    ax1.set_ylim(max(0.0, min(r["composite_accuracy_pct"] for r in runs) - 10.0), 103.0)
    _style_axes(ax1)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.5, loc="lower left")

    # Right panel: Aggregate Output tok/s vs Nested JSON & Tool-Call Accuracy (hardest tasks)
    enriched_hard = []
    for r in runs:
        hard_acc = 0.5 * float(r["nested_json_accuracy_pct"]) + 0.5 * float(r["tool_call_accuracy_pct"])
        enriched_hard.append({**r, "_hard_acc": hard_acc})
    hard_frontier = compute_pareto_frontier(
        enriched_hard, x_key="output_tokens_per_s", y_key="_hard_acc", maximize_x=True, maximize_y=True
    )

    for p_idx, (pname, pruns) in enumerate(grouped.items()):
        color, marker = styles[pname]
        xs = [r["output_tokens_per_s"] for r in pruns]
        ys = [0.5 * float(r["nested_json_accuracy_pct"]) + 0.5 * float(r["tool_call_accuracy_pct"]) for r in pruns]
        ax2.plot(xs, ys, color=color, marker=marker, linewidth=2.0, markersize=7.5, label=pname, alpha=0.9)
        dy = y_offsets[p_idx % len(y_offsets)]
        for r, yv in zip(pruns, ys):
            ax2.annotate(
                f"c={r['concurrency']}",
                (r["output_tokens_per_s"], yv),
                textcoords="offset points",
                xytext=(4, dy),
                fontsize=7.5,
                color=color,
            )

    if hard_frontier:
        hx = [r["output_tokens_per_s"] for r in hard_frontier]
        hy = [r["_hard_acc"] for r in hard_frontier]
        ax2.plot(hx, hy, linestyle="--", color="#dc2626", linewidth=1.8, label="Pareto frontier", zorder=5)
        ax2.scatter(hx, hy, s=110, facecolors="none", edgecolors="#dc2626", linewidths=1.8, zorder=6)

    ax2.set_title("Hard-Task Pareto: Throughput vs. Nested JSON & Tool Accuracy", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Aggregate Output Throughput (tokens / sec)", fontsize=10)
    ax2.set_ylabel("Mean(Nested JSON, Tool-Call) Accuracy (%)", fontsize=10)
    min_hard = min(r["_hard_acc"] for r in enriched_hard)
    ax2.set_ylim(max(0.0, min_hard - 10.0), 103.0)
    _style_axes(ax2)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.5, loc="lower left")

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_latency_scaling_pareto(
    runs: list[dict[str, Any]],
    sla: dict[str, Any],
    out_path: Path,
) -> Path:
    """Two-panel systems scaling: p95 TTFT and p95 ITL vs Aggregate Throughput."""
    grouped = _group_runs_by_profile(runs)
    styles = _profile_style_map(list(grouped.keys()))
    max_ttft = float(sla.get("max_ttft_p95_ms", 500.0))
    max_itl = float(sla.get("max_itl_p95_ms", 50.0))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=180)
    fig.patch.set_facecolor("white")

    for pname, pruns in grouped.items():
        color, marker = styles[pname]
        xs = [r["output_tokens_per_s"] for r in pruns]
        ttfts = [r["ttft_p95_ms"] for r in pruns]
        itls = [r["itl_p95_ms"] for r in pruns]

        ax1.plot(xs, ttfts, color=color, marker=marker, linewidth=2.0, markersize=7.5, label=pname)
        ax2.plot(xs, itls, color=color, marker=marker, linewidth=2.0, markersize=7.5, label=pname)
        for r in pruns:
            ax1.annotate(
                f"c={r['concurrency']}",
                (r["output_tokens_per_s"], r["ttft_p95_ms"]),
                textcoords="offset points",
                xytext=(4, 5),
                fontsize=7.5,
                color="#334155",
            )
            ax2.annotate(
                f"c={r['concurrency']}",
                (r["output_tokens_per_s"], r["itl_p95_ms"]),
                textcoords="offset points",
                xytext=(4, 5),
                fontsize=7.5,
                color="#334155",
            )

    ax1.axhline(max_ttft, color="#dc2626", linestyle=":", linewidth=1.6, label=f"SLA ({max_ttft:.0f} ms)")
    ax1.set_title("p95 TTFT vs. Aggregate Output Throughput", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Aggregate Output Throughput (tokens / sec)", fontsize=10)
    ax1.set_ylabel("p95 Time To First Token (ms)  ↓ lower is better", fontsize=10)
    _style_axes(ax1)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    ax2.axhline(max_itl, color="#dc2626", linestyle=":", linewidth=1.6, label=f"SLA ({max_itl:.0f} ms)")
    ax2.set_title("p95 ITL vs. Aggregate Output Throughput", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Aggregate Output Throughput (tokens / sec)", fontsize=10)
    ax2.set_ylabel("p95 Inter-Token Latency (ms)  ↓ lower is better", fontsize=10)
    _style_axes(ax2)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_vram_and_kv_cache_scaling(
    sweep_payload: dict[str, Any],
    out_path: Path,
) -> Path:
    """Two-panel memory chart: Model Weight VRAM + KV Capacity (left) & Peak KV-Cache % vs Concurrency (right)."""
    runs: list[dict[str, Any]] = sweep_payload.get("runs", [])
    profiles_meta: dict[str, dict[str, Any]] = sweep_payload.get("profiles", {})
    grouped = _group_runs_by_profile(runs)
    profile_names = list(grouped.keys())
    styles = _profile_style_map(profile_names)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=180)
    fig.patch.set_facecolor("white")

    # Left: Model Weights GiB (or Peak VRAM if external endpoint) + KV Capacity annotation
    x_pos = np.arange(len(profile_names))
    weights_vals = []
    kv_caps = []
    used_weights_metric = False
    for pname in profile_names:
        fp = profiles_meta.get(pname, {}).get("memory_footprint", {})
        w = fp.get("model_weights_gib")
        if w is not None:
            used_weights_metric = True
            weights_vals.append(float(w))
        else:
            peak_gb = max(
                (r.get("telemetry", {}).get("gpu", {}).get("peak_vram_gb", 0.0) for r in grouped[pname]),
                default=0.0,
            )
            weights_vals.append(float(peak_gb))
        kv_caps.append(fp.get("kv_cache_tokens_capacity"))

    bar_colors = [styles[p][0] for p in profile_names]
    bars = ax1.bar(x_pos, weights_vals, color=bar_colors, width=0.55, alpha=0.9, edgecolor="#1e293b", linewidth=0.7)
    for bar, val, kv_cap in zip(bars, weights_vals, kv_caps):
        label_txt = f"{val:.2f} GiB"
        if kv_cap:
            label_txt += f"\n({kv_cap/1000:.1f}k KV tok)"
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(weights_vals, default=1.0) * 0.02,
            label_txt,
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1e293b",
        )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(profile_names, fontsize=9.5)
    ax1.set_ylim(0, max(weights_vals, default=1.0) * 1.25 + 0.2)
    ax1.set_title(
        "Model Weight VRAM & Unlocked KV-Cache Pool"
        if used_weights_metric
        else "Peak GPU VRAM Usage by Precision",
        fontsize=11.5,
        fontweight="bold",
    )
    ax1.set_ylabel("VRAM (GiB)  ↓ lower frees more KV cache", fontsize=10)
    _style_axes(ax1)

    # Right: Peak KV-Cache Utilization (%) vs Concurrency
    for pname, pruns in grouped.items():
        color, marker = styles[pname]
        concs = [r["concurrency"] for r in pruns]
        kv_pcts = [r.get("telemetry", {}).get("vllm", {}).get("peak_kv_cache_pct", 0.0) for r in pruns]
        ax2.plot(concs, kv_pcts, color=color, marker=marker, linewidth=2.0, markersize=7.5, label=pname)

    ax2.set_title("Peak vLLM KV-Cache Utilization vs. Concurrency", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Concurrent Requests", fontsize=10)
    ax2.set_ylabel("Peak KV-Cache Usage (%)", fontsize=10)
    all_concs = sorted({int(r["concurrency"]) for r in runs})
    ax2.set_xticks(all_concs)
    ax2.set_ylim(0, max(15.0, max((r.get("telemetry", {}).get("vllm", {}).get("peak_kv_cache_pct", 0.0) for r in runs), default=0.0) * 1.2))
    _style_axes(ax2)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_accuracy_degradation_breakdown(
    analysis: ParetoAnalysis,
    out_path: Path,
) -> Path:
    """Grouped bar chart of task-category accuracy and delta vs baseline per precision."""
    summary = analysis.profile_accuracy_summary
    profile_names = list(summary.keys())
    styles = _profile_style_map(profile_names)
    categories = [
        ("flat_json_accuracy_pct", "Flat JSON"),
        ("nested_json_accuracy_pct", "Nested JSON\n(Depth 3-4)"),
        ("single_tool_accuracy_pct", "Single Tool"),
        ("multi_tool_accuracy_pct", "Multi / Edge\nTool"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=180)
    fig.patch.set_facecolor("white")

    # Left: Grouped bars per category
    n_cats = len(categories)
    n_profs = max(1, len(profile_names))
    bar_w = min(0.75 / n_profs, 0.22)
    x = np.arange(n_cats)

    for idx, pname in enumerate(profile_names):
        color, _ = styles[pname]
        offset = (idx - (n_profs - 1) / 2.0) * bar_w
        vals = [summary[pname].get(k, 0.0) for k, _ in categories]
        bars = ax1.bar(x + offset, vals, width=bar_w, label=pname, color=color, alpha=0.9, edgecolor="#1e293b", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax1.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + 1.2,
                f"{v:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#1e293b",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([label for _, label in categories], fontsize=9.5)
    ax1.set_ylim(0, 112)
    ax1.set_title("Structured-Output & Tool Accuracy by Category", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("Accuracy (%)", fontsize=10)
    _style_axes(ax1)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.5, loc="lower right")

    # Right: Accuracy Delta vs Baseline (percentage points)
    baseline_name = analysis.baseline_profile
    if baseline_name and baseline_name in summary and len(profile_names) > 1:
        base_stats = summary[baseline_name]
        other_profs = [p for p in profile_names if p != baseline_name]
        x2 = np.arange(n_cats)
        w2 = min(0.75 / max(1, len(other_profs)), 0.25)
        for idx, pname in enumerate(other_profs):
            color, _ = styles[pname]
            offset = (idx - (len(other_profs) - 1) / 2.0) * w2
            deltas = [summary[pname].get(k, 0.0) - base_stats.get(k, 0.0) for k, _ in categories]
            ax2.bar(x2 + offset, deltas, width=w2, label=f"{pname} vs {baseline_name}", color=color, alpha=0.9, edgecolor="#1e293b", linewidth=0.5)
        ax2.axhline(0.0, color="#0f172a", linewidth=1.0)
        ax2.set_xticks(x2)
        ax2.set_xticklabels([label for _, label in categories], fontsize=9.5)
        ax2.set_title(f"Quantization Accuracy Delta vs. {baseline_name} (pp)", fontsize=11.5, fontweight="bold")
        ax2.set_ylabel("Accuracy Change (percentage points)", fontsize=10)
        _style_axes(ax2)
        ax2.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)
    else:
        ax2.text(
            0.5,
            0.5,
            "Run >= 2 precision profiles\nto plot quantization deltas vs. baseline",
            ha="center",
            va="center",
            fontsize=10.5,
            color="#475569",
        )
        ax2.axis("off")

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_plots(
    sweep_payload: dict[str, Any],
    analysis: ParetoAnalysis,
    plots_dir: Path,
) -> dict[str, Path]:
    """Generate the full suite of Pareto and systems scaling plots."""
    runs: list[dict[str, Any]] = sweep_payload.get("runs", [])
    if not runs:
        return {}

    plots_dir.mkdir(parents=True, exist_ok=True)
    sla = sweep_payload.get("sla", {})
    return {
        "pareto_throughput_accuracy": plot_pareto_throughput_vs_accuracy(
            runs, analysis, plots_dir / "pareto_throughput_vs_accuracy.png"
        ),
        "latency_scaling": plot_latency_scaling_pareto(
            runs, sla, plots_dir / "latency_scaling_pareto.png"
        ),
        "vram_kv_cache": plot_vram_and_kv_cache_scaling(
            sweep_payload, plots_dir / "vram_and_kv_cache_scaling.png"
        ),
        "accuracy_breakdown": plot_accuracy_degradation_breakdown(
            analysis, plots_dir / "accuracy_degradation_breakdown.png"
        ),
    }
