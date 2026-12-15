"""Parser and async scraper for vLLM Prometheus /metrics endpoints."""

from __future__ import annotations

import re
from dataclasses import dataclass

import httpx


# Matches standard Prometheus text exposition format: metric_name{labels} value [timestamp]
_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|NaN|\+Inf|-Inf)"
)

# Support both vLLM v0.8+ (vllm:kv_cache_usage_perc) and older (vllm:gpu_cache_usage_perc)
_KV_CACHE_KEYS = ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")
_RUNNING_KEYS = ("vllm:num_requests_running",)
_WAITING_KEYS = ("vllm:num_requests_waiting",)
_PREEMPTION_KEYS = ("vllm:num_preemptions_total", "vllm:num_preemptions")


@dataclass
class PrometheusSample:
    """Point-in-time snapshot parsed from vLLM's /metrics endpoint."""

    timestamp: float
    kv_cache_usage_pct: float | None = None  # 0.0 - 100.0
    num_requests_running: float = 0.0
    num_requests_waiting: float = 0.0
    num_preemptions_total: float = 0.0


@dataclass
class PrometheusSummary:
    """Aggregated vLLM engine metrics over a concurrency run."""

    samples: int = 0
    peak_kv_cache_pct: float = 0.0
    mean_kv_cache_pct: float = 0.0
    peak_running_requests: float = 0.0
    peak_waiting_requests: float = 0.0
    preemptions_delta: int = 0

    def to_dict(self) -> dict:
        return {
            "samples": self.samples,
            "peak_kv_cache_pct": round(self.peak_kv_cache_pct, 2),
            "mean_kv_cache_pct": round(self.mean_kv_cache_pct, 2),
            "peak_running_requests": round(self.peak_running_requests, 1),
            "peak_waiting_requests": round(self.peak_waiting_requests, 1),
            "preemptions_delta": self.preemptions_delta,
        }


def parse_vllm_prometheus(text: str, timestamp: float) -> PrometheusSample:
    """Extract key vLLM engine gauges/counters from Prometheus text format."""
    metrics: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = _PROM_LINE_RE.match(line.strip())
        if not match:
            continue
        name, raw_val = match.group(1), match.group(2)
        try:
            val = float(raw_val)
        except ValueError:
            continue
        if val != val:  # NaN
            continue
        # Sum across label sets (e.g., multiple engines/ranks) for counters/gauges
        metrics[name] = metrics.get(name, 0.0) + val

    kv_ratio: float | None = None
    for key in _KV_CACHE_KEYS:
        if key in metrics:
            kv_ratio = metrics[key]
            break

    # vLLM exposes kv_cache_usage_perc as a 0.0..1.0 ratio (despite the "_perc" name)
    kv_pct: float | None = None
    if kv_ratio is not None:
        kv_pct = kv_ratio * 100.0 if kv_ratio <= 1.0001 else kv_ratio

    running = next((metrics[k] for k in _RUNNING_KEYS if k in metrics), 0.0)
    waiting = next((metrics[k] for k in _WAITING_KEYS if k in metrics), 0.0)
    preemptions = next((metrics[k] for k in _PREEMPTION_KEYS if k in metrics), 0.0)

    return PrometheusSample(
        timestamp=timestamp,
        kv_cache_usage_pct=kv_pct,
        num_requests_running=running,
        num_requests_waiting=waiting,
        num_preemptions_total=preemptions,
    )


async def scrape_vllm_metrics(
    client: httpx.AsyncClient,
    metrics_url: str,
    timestamp: float,
) -> PrometheusSample | None:
    """Fetch and parse vLLM /metrics asynchronously."""
    try:
        resp = await client.get(metrics_url, timeout=2.5)
        if resp.status_code != 200:
            return None
        return parse_vllm_prometheus(resp.text, timestamp=timestamp)
    except httpx.HTTPError:
        return None


def summarize_prometheus_samples(samples: list[PrometheusSample]) -> PrometheusSummary:
    """Summarize time-series Prometheus samples into peak/mean/delta stats."""
    if not samples:
        return PrometheusSummary()

    kv_vals = [s.kv_cache_usage_pct for s in samples if s.kv_cache_usage_pct is not None]
    running_vals = [s.num_requests_running for s in samples]
    waiting_vals = [s.num_requests_waiting for s in samples]
    preempt_delta = max(
        0,
        int(round(samples[-1].num_preemptions_total - samples[0].num_preemptions_total)),
    )

    return PrometheusSummary(
        samples=len(samples),
        peak_kv_cache_pct=max(kv_vals) if kv_vals else 0.0,
        mean_kv_cache_pct=(sum(kv_vals) / len(kv_vals)) if kv_vals else 0.0,
        peak_running_requests=max(running_vals, default=0.0),
        peak_waiting_requests=max(waiting_vals, default=0.0),
        preemptions_delta=preempt_delta,
    )
