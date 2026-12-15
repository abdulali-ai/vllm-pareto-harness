"""Tests for Pareto frontier engine, plot generation, and Markdown sizing report."""

from __future__ import annotations

from pathlib import Path

from vllm_pareto.analysis import (
    analyze_sweep_results,
    compute_pareto_frontier,
    generate_all_plots,
    generate_sizing_report,
)


def _make_mock_sweep_payload() -> dict:
    def _run(prof: str, fam: str, conc: int, tps: float, ttft: float, itl: float, acc: float, nested: float, tool: float, kv: float) -> dict:
        return {
            "profile_name": prof,
            "precision_family": fam,
            "model": f"mock/{prof}",
            "concurrency": conc,
            "decoding_mode": "unconstrained",
            "total_requests": 32,
            "successful_requests": 32,
            "failed_requests": 0,
            "error_rate_pct": 0.0,
            "wall_time_s": 10.0,
            "total_prompt_tokens": 6000,
            "total_completion_tokens": int(tps * 10),
            "output_tokens_per_s": tps,
            "total_tokens_per_s": tps + 600,
            "requests_per_s": 3.2,
            "ttft_p50_ms": ttft * 0.7,
            "ttft_p95_ms": ttft,
            "ttft_p99_ms": ttft * 1.1,
            "ttft_mean_ms": ttft * 0.75,
            "itl_p50_ms": itl * 0.75,
            "itl_p95_ms": itl,
            "itl_p99_ms": itl * 1.15,
            "itl_mean_ms": itl * 0.8,
            "tpot_p50_ms": itl * 0.8,
            "tpot_p95_ms": itl,
            "e2e_p50_ms": 1200.0,
            "e2e_p95_ms": 1800.0,
            "composite_accuracy_pct": acc,
            "task_pass_rate_pct": acc - 3.0,
            "json_parse_rate_pct": min(100.0, acc + 4.0),
            "json_schema_accuracy_pct": acc,
            "flat_json_accuracy_pct": min(100.0, acc + 3.0),
            "nested_json_accuracy_pct": nested,
            "tool_name_accuracy_pct": min(100.0, tool + 2.0),
            "tool_call_accuracy_pct": tool,
            "single_tool_accuracy_pct": min(100.0, tool + 4.0),
            "multi_tool_accuracy_pct": max(0.0, tool - 4.0),
            "telemetry": {
                "gpu": {"peak_vram_gb": 6.8, "mean_power_watts": 85.0},
                "vllm": {"peak_kv_cache_pct": kv, "preemptions_delta": 0},
            },
            "tokens_per_s_per_gb_vram": round(tps / 6.8, 2),
            "tokens_per_s_per_watt": round(tps / 85.0, 2),
        }

    return {
        "name": "test-sweep",
        "description": "Synthetic verification sweep",
        "timestamp_utc": "2026-12-15T12:00:00Z",
        "hardware": {
            "name": "NVIDIA GeForce RTX 4060",
            "total_vram_gb": 8.0,
            "sm": "SM 8.9",
            "driver_version": "620.73",
        },
        "vllm_version": "0.8.0",
        "dataset_path": "evals/structured_tool_eval.jsonl",
        "dataset_size": 32,
        "decoding_mode": "unconstrained",
        "concurrencies": [1, 16],
        "sla": {"max_ttft_p95_ms": 500.0, "max_itl_p95_ms": 40.0, "max_accuracy_drop_pp": 2.0},
        "profiles": {
            "bf16": {
                "model": "Qwen/Qwen2.5-1.5B-Instruct",
                "precision_family": "bf16",
                "quantization": None,
                "kv_cache_dtype": "auto",
                "is_baseline": True,
                "startup_time_s": 18.0,
                "memory_footprint": {"model_weights_gib": 3.10, "kv_cache_tokens_capacity": 40000},
            },
            "fp8": {
                "model": "RedHatAI/Qwen2.5-1.5B-Instruct-FP8-dynamic",
                "precision_family": "fp8",
                "quantization": "fp8",
                "kv_cache_dtype": "auto",
                "is_baseline": False,
                "startup_time_s": 15.0,
                "memory_footprint": {"model_weights_gib": 1.85, "kv_cache_tokens_capacity": 65000},
            },
            "awq": {
                "model": "Qwen/Qwen2.5-1.5B-Instruct-AWQ",
                "precision_family": "awq",
                "quantization": "awq_marlin",
                "kv_cache_dtype": "auto",
                "is_baseline": False,
                "startup_time_s": 14.0,
                "memory_footprint": {"model_weights_gib": 1.15, "kv_cache_tokens_capacity": 78000},
            },
        },
        "skipped_profiles": [
            {"name": "nvfp4", "model": "nvidia/mock-nvfp4", "reason": "requires SM 10.0, detected SM 8.9"}
        ],
        "runs": [
            _run("bf16", "bf16", 1, 110.0, 45.0, 9.5, 92.0, 88.0, 90.0, 4.0),
            _run("bf16", "bf16", 16, 820.0, 210.0, 22.0, 92.0, 88.0, 90.0, 38.0),
            _run("fp8", "fp8", 1, 130.0, 40.0, 8.2, 91.5, 87.5, 89.5, 2.5),
            _run("fp8", "fp8", 16, 1120.0, 175.0, 17.5, 91.5, 87.5, 89.5, 24.0),
            _run("awq", "awq", 1, 145.0, 38.0, 7.5, 85.0, 76.0, 84.0, 1.8),
            _run("awq", "awq", 16, 1280.0, 160.0, 15.0, 85.0, 76.0, 84.0, 19.0),
        ],
    }


def test_pareto_frontier_math() -> None:
    pts = [
        {"id": "a", "x": 100, "y": 90},
        {"id": "b", "x": 200, "y": 95},  # dominates a
        {"id": "c", "x": 300, "y": 92},  # non-dominated (higher x)
        {"id": "d", "x": 250, "y": 88},  # dominated by c
    ]
    frontier = compute_pareto_frontier(pts, "x", "y", maximize_x=True, maximize_y=True)
    assert [p["id"] for p in frontier] == ["b", "c"]


def test_analysis_plots_and_markdown_report(tmp_path: Path) -> None:
    payload = _make_mock_sweep_payload()
    analysis = analyze_sweep_results(payload)

    assert analysis.baseline_profile == "bf16"
    # FP8 @ 16 meets SLA and has highest throughput among quality-safe profiles
    sla_rec = analysis.recommendations["interactive_sla"]
    assert sla_rec is not None
    assert sla_rec["profile_name"] == "fp8"
    assert sla_rec["concurrency"] == 16

    plots = generate_all_plots(payload, analysis, tmp_path / "plots")
    assert len(plots) == 4
    for p in plots.values():
        assert p.exists() and p.stat().st_size > 10_000

    report_path = generate_sizing_report(payload, analysis, plots, tmp_path / "sizing_report.md")
    md = report_path.read_text(encoding="utf-8")
    assert "At 16 concurrent users, `fp8`" in md
    assert "saves **40.3%** model weight VRAM" in md
    assert "degrades nested JSON by **12.00 pp**" in md
    assert "nvfp4" in md
    assert "pareto_throughput_vs_accuracy.png" in md
