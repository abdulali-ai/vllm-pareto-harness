"""Unit tests for Prometheus /metrics scraping and vLLM startup log parsing."""

from __future__ import annotations

from vllm_pareto.runner.vllm_server import parse_vllm_memory_footprint
from vllm_pareto.telemetry.prometheus import (
    parse_vllm_prometheus,
    summarize_prometheus_samples,
)


SAMPLE_METRICS_V08 = """
# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="fp8"} 0.425
vllm:num_requests_running{engine="0",model_name="fp8"} 16.0
vllm:num_requests_waiting{engine="0",model_name="fp8"} 2.0
vllm:num_preemptions_total{engine="0",model_name="fp8"} 3.0
"""

SAMPLE_METRICS_LEGACY = """
vllm:gpu_cache_usage_perc{model_name="bf16"} 0.78
vllm:num_requests_running{model_name="bf16"} 8.0
vllm:num_requests_waiting{model_name="bf16"} 0.0
vllm:num_preemptions_total{model_name="bf16"} 5.0
"""


def test_parse_vllm_prometheus_v08_and_legacy() -> None:
    s1 = parse_vllm_prometheus(SAMPLE_METRICS_V08, timestamp=1.0)
    assert s1.kv_cache_usage_pct is not None
    assert abs(s1.kv_cache_usage_pct - 42.5) < 1e-6
    assert s1.num_requests_running == 16.0
    assert s1.num_requests_waiting == 2.0
    assert s1.num_preemptions_total == 3.0

    s2 = parse_vllm_prometheus(SAMPLE_METRICS_LEGACY, timestamp=2.0)
    assert s2.kv_cache_usage_pct is not None
    assert abs(s2.kv_cache_usage_pct - 78.0) < 1e-6

    summary = summarize_prometheus_samples([s1, s2])
    assert summary.samples == 2
    assert abs(summary.peak_kv_cache_pct - 78.0) < 1e-6
    assert summary.peak_running_requests == 16.0
    assert summary.preemptions_delta == 2


def test_parse_vllm_memory_footprint() -> None:
    log_sample = """
    INFO 12-15 12:40:10 [model_runner.py:1112] Model loading took 1.8421 GiB and 3.421590 seconds
    INFO 12-15 12:40:14 [kv_cache_utils.py:634] GPU KV cache size: 84,320 tokens
    INFO 12-15 12:40:14 [kv_cache_utils.py:637] Maximum concurrency for 2,048 tokens per request: 41.17x
    """
    fp = parse_vllm_memory_footprint(log_sample)
    assert fp["model_weights_gib"] == 1.842
    assert fp["kv_cache_tokens_capacity"] == 84320
    assert fp["kv_cache_max_concurrency_est"] == 41.17
