"""Async streaming OpenAI-compatible load generator and accuracy aggregator."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np

from vllm_pareto.config import DecodingMode
from vllm_pareto.evals.dataset import EvalItem
from vllm_pareto.evals.scorer import EvalScore, score_response
from vllm_pareto.telemetry.collector import TelemetryCollector, TelemetrySummary


@dataclass
class RequestTrace:
    """Fine-grained latency, token, and evaluation trace for a single request."""

    item_id: str
    category: str
    nesting_depth: int
    ok: bool
    error: str | None = None
    ttft_ms: float | None = None
    e2e_ms: float = 0.0
    itl_ms_list: list[float] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    response_text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    score: EvalScore | None = None

    @property
    def tpot_ms(self) -> float | None:
        if self.ttft_ms is None or self.completion_tokens <= 1:
            return None
        decode_ms = max(0.0, self.e2e_ms - self.ttft_ms)
        return decode_ms / (self.completion_tokens - 1)


@dataclass
class ConcurrencyRunResult:
    """Complete systems + accuracy metrics for one (precision, concurrency) point."""

    profile_name: str
    precision_family: str
    model: str
    concurrency: int
    decoding_mode: str
    total_requests: int
    successful_requests: int
    failed_requests: int
    wall_time_s: float
    total_prompt_tokens: int
    total_completion_tokens: int
    output_tokens_per_s: float
    total_tokens_per_s: float
    requests_per_s: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    ttft_mean_ms: float
    itl_p50_ms: float
    itl_p95_ms: float
    itl_p99_ms: float
    itl_mean_ms: float
    tpot_p50_ms: float
    tpot_p95_ms: float
    e2e_p50_ms: float
    e2e_p95_ms: float
    # Accuracy metrics (0 - 100 scale)
    composite_accuracy_pct: float
    task_pass_rate_pct: float
    json_parse_rate_pct: float
    json_schema_accuracy_pct: float
    flat_json_accuracy_pct: float
    nested_json_accuracy_pct: float
    tool_name_accuracy_pct: float
    tool_call_accuracy_pct: float
    single_tool_accuracy_pct: float
    multi_tool_accuracy_pct: float
    # Server telemetry
    telemetry: dict[str, Any] = field(default_factory=dict)
    # Derived efficiency metrics
    tokens_per_s_per_gb_vram: float = 0.0
    tokens_per_s_per_watt: float = 0.0
    category_breakdown: dict[str, dict[str, float]] = field(default_factory=dict)
    sample_failures: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "precision_family": self.precision_family,
            "model": self.model,
            "concurrency": self.concurrency,
            "decoding_mode": self.decoding_mode,
            "total_requests": self.total_requests,
            "successful_requests": self.successful_requests,
            "failed_requests": self.failed_requests,
            "error_rate_pct": round(
                (self.failed_requests / self.total_requests * 100.0)
                if self.total_requests > 0
                else 0.0,
                2,
            ),
            "wall_time_s": round(self.wall_time_s, 3),
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "output_tokens_per_s": round(self.output_tokens_per_s, 2),
            "total_tokens_per_s": round(self.total_tokens_per_s, 2),
            "requests_per_s": round(self.requests_per_s, 3),
            "ttft_p50_ms": round(self.ttft_p50_ms, 2),
            "ttft_p95_ms": round(self.ttft_p95_ms, 2),
            "ttft_p99_ms": round(self.ttft_p99_ms, 2),
            "ttft_mean_ms": round(self.ttft_mean_ms, 2),
            "itl_p50_ms": round(self.itl_p50_ms, 2),
            "itl_p95_ms": round(self.itl_p95_ms, 2),
            "itl_p99_ms": round(self.itl_p99_ms, 2),
            "itl_mean_ms": round(self.itl_mean_ms, 2),
            "tpot_p50_ms": round(self.tpot_p50_ms, 2),
            "tpot_p95_ms": round(self.tpot_p95_ms, 2),
            "e2e_p50_ms": round(self.e2e_p50_ms, 2),
            "e2e_p95_ms": round(self.e2e_p95_ms, 2),
            "composite_accuracy_pct": round(self.composite_accuracy_pct, 2),
            "task_pass_rate_pct": round(self.task_pass_rate_pct, 2),
            "json_parse_rate_pct": round(self.json_parse_rate_pct, 2),
            "json_schema_accuracy_pct": round(self.json_schema_accuracy_pct, 2),
            "flat_json_accuracy_pct": round(self.flat_json_accuracy_pct, 2),
            "nested_json_accuracy_pct": round(self.nested_json_accuracy_pct, 2),
            "tool_name_accuracy_pct": round(self.tool_name_accuracy_pct, 2),
            "tool_call_accuracy_pct": round(self.tool_call_accuracy_pct, 2),
            "single_tool_accuracy_pct": round(self.single_tool_accuracy_pct, 2),
            "multi_tool_accuracy_pct": round(self.multi_tool_accuracy_pct, 2),
            "telemetry": self.telemetry,
            "tokens_per_s_per_gb_vram": round(self.tokens_per_s_per_gb_vram, 2),
            "tokens_per_s_per_watt": round(self.tokens_per_s_per_watt, 2),
            "category_breakdown": self.category_breakdown,
            "sample_failures": self.sample_failures,
        }


def _build_chat_payload(
    item: EvalItem,
    model: str,
    max_tokens: int,
    temperature: float,
    decoding_mode: DecodingMode,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": item.system_prompt},
            {"role": "user", "content": item.user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if item.is_tool_task and item.tools:
        payload["tools"] = item.tools
        payload["tool_choice"] = "auto"
    elif item.is_json_task and decoding_mode == "guided" and item.json_schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": item.id,
                "strict": True,
                "schema": item.json_schema,
            },
        }
    return payload


async def _send_streaming_request(
    client: httpx.AsyncClient,
    chat_url: str,
    item: EvalItem,
    model: str,
    max_tokens: int,
    temperature: float,
    decoding_mode: DecodingMode,
    timeout_s: float,
) -> RequestTrace:
    payload = _build_chat_payload(item, model, max_tokens, temperature, decoding_mode)
    t_start = time.perf_counter()
    t_first_token: float | None = None
    t_prev_token: float | None = None
    itl_ms_list: list[float] = []
    text_chunks: list[str] = []
    tool_calls_by_idx: dict[int, dict[str, Any]] = {}
    prompt_tokens = 0
    completion_tokens = 0
    emitted_chunks = 0

    try:
        async with client.stream(
            "POST",
            chat_url,
            json=payload,
            timeout=timeout_s,
        ) as response:
            if response.status_code != 200:
                body = (await response.aread()).decode("utf-8", errors="ignore")[:300]
                return RequestTrace(
                    item_id=item.id,
                    category=item.category,
                    nesting_depth=item.nesting_depth,
                    ok=False,
                    error=f"HTTP {response.status_code}: {body}",
                    e2e_ms=(time.perf_counter() - t_start) * 1000.0,
                )

            async for raw_line in response.aiter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                usage = chunk.get("usage")
                if isinstance(usage, dict):
                    prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                    completion_tokens = int(usage.get("completion_tokens") or completion_tokens)

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}

                got_token_data = False
                content_piece = delta.get("content")
                if content_piece:
                    text_chunks.append(content_piece)
                    got_token_data = True

                tc_deltas = delta.get("tool_calls") or []
                if tc_deltas:
                    got_token_data = True
                    for tc in tc_deltas:
                        idx = int(tc.get("index", 0))
                        entry = tool_calls_by_idx.setdefault(
                            idx,
                            {
                                "id": tc.get("id", f"call_{idx}"),
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if tc.get("id"):
                            entry["id"] = tc["id"]
                        fn_delta = tc.get("function") or {}
                        if fn_delta.get("name"):
                            entry["function"]["name"] += fn_delta["name"]
                        if fn_delta.get("arguments"):
                            entry["function"]["arguments"] += fn_delta["arguments"]

                if got_token_data:
                    now = time.perf_counter()
                    emitted_chunks += 1
                    if t_first_token is None:
                        t_first_token = now
                    elif t_prev_token is not None:
                        itl_ms_list.append((now - t_prev_token) * 1000.0)
                    t_prev_token = now

    except Exception as exc:
        return RequestTrace(
            item_id=item.id,
            category=item.category,
            nesting_depth=item.nesting_depth,
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
            e2e_ms=(time.perf_counter() - t_start) * 1000.0,
        )

    t_end = time.perf_counter()
    full_text = "".join(text_chunks)
    assembled_tool_calls = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx.keys())]
    if completion_tokens == 0 and emitted_chunks > 0:
        completion_tokens = emitted_chunks

    eval_score = score_response(item, full_text, assembled_tool_calls)

    return RequestTrace(
        item_id=item.id,
        category=item.category,
        nesting_depth=item.nesting_depth,
        ok=True,
        ttft_ms=((t_first_token - t_start) * 1000.0) if t_first_token is not None else None,
        e2e_ms=(t_end - t_start) * 1000.0,
        itl_ms_list=itl_ms_list,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        response_text=full_text,
        tool_calls=assembled_tool_calls,
        score=eval_score,
    )


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(values, q))


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _bool_rate_pct(values: list[bool]) -> float:
    if not values:
        return 0.0
    return sum(1 for v in values if v) / len(values) * 100.0


def aggregate_traces(
    *,
    profile_name: str,
    precision_family: str,
    model: str,
    concurrency: int,
    decoding_mode: str,
    wall_time_s: float,
    traces: list[RequestTrace],
    telemetry: TelemetrySummary | None,
) -> ConcurrencyRunResult:
    """Aggregate per-request traces and telemetry into a ConcurrencyRunResult."""
    total_reqs = len(traces)
    ok_traces = [t for t in traces if t.ok]
    failed_reqs = total_reqs - len(ok_traces)

    ttfts = [t.ttft_ms for t in ok_traces if t.ttft_ms is not None]
    all_itls = [itl for t in ok_traces for itl in t.itl_ms_list]
    tpots = [t.tpot_ms for t in ok_traces if t.tpot_ms is not None]
    e2es = [t.e2e_ms for t in ok_traces]

    total_prompt = sum(t.prompt_tokens for t in ok_traces)
    total_completion = sum(t.completion_tokens for t in ok_traces)
    safe_wall = max(wall_time_s, 1e-6)

    out_tps = total_completion / safe_wall
    tot_tps = (total_prompt + total_completion) / safe_wall
    rps = len(ok_traces) / safe_wall

    # Accuracy metrics (failed requests count as 0.0 accuracy so timeouts aren't hidden)
    all_composites = [(t.score.composite_score * 100.0 if t.ok and t.score else 0.0) for t in traces]
    all_passes = [bool(t.ok and t.score and t.score.task_passed) for t in traces]

    json_traces = [t for t in traces if t.category in {"flat_json", "nested_json"}]
    flat_traces = [t for t in traces if t.category == "flat_json"]
    nested_traces = [t for t in traces if t.category == "nested_json"]
    tool_traces = [t for t in traces if t.category in {"single_tool", "multi_tool"}]
    single_tool_traces = [t for t in traces if t.category == "single_tool"]
    multi_tool_traces = [t for t in traces if t.category == "multi_tool"]

    json_parse_rate = _bool_rate_pct(
        [bool(t.ok and t.score and t.score.json_valid) for t in json_traces]
    )
    json_schema_acc = _bool_rate_pct(
        [bool(t.ok and t.score and t.score.schema_valid) for t in json_traces]
    )
    flat_json_acc = _mean(
        [(t.score.composite_score * 100.0 if t.ok and t.score else 0.0) for t in flat_traces]
    )
    nested_json_acc = _mean(
        [(t.score.composite_score * 100.0 if t.ok and t.score else 0.0) for t in nested_traces]
    )
    tool_name_acc = _bool_rate_pct(
        [bool(t.ok and t.score and t.score.tool_name_match) for t in tool_traces]
    )
    tool_call_acc = _mean(
        [(t.score.composite_score * 100.0 if t.ok and t.score else 0.0) for t in tool_traces]
    )
    single_tool_acc = _mean(
        [(t.score.composite_score * 100.0 if t.ok and t.score else 0.0) for t in single_tool_traces]
    )
    multi_tool_acc = _mean(
        [(t.score.composite_score * 100.0 if t.ok and t.score else 0.0) for t in multi_tool_traces]
    )

    category_breakdown: dict[str, dict[str, float]] = {}
    for cat in ("flat_json", "nested_json", "single_tool", "multi_tool"):
        cat_traces = [t for t in traces if t.category == cat]
        if cat_traces:
            category_breakdown[cat] = {
                "count": float(len(cat_traces)),
                "composite_accuracy_pct": round(
                    _mean(
                        [
                            (t.score.composite_score * 100.0 if t.ok and t.score else 0.0)
                            for t in cat_traces
                        ]
                    ),
                    2,
                ),
                "pass_rate_pct": round(
                    _bool_rate_pct([bool(t.ok and t.score and t.score.task_passed) for t in cat_traces]),
                    2,
                ),
            }

    sample_failures: list[dict[str, Any]] = []
    for t in traces:
        if not t.ok:
            sample_failures.append(
                {"item_id": t.item_id, "category": t.category, "reason": t.error or "request_failed"}
            )
        elif t.score and not t.score.task_passed:
            sample_failures.append(
                {
                    "item_id": t.item_id,
                    "category": t.category,
                    "composite_score": round(t.score.composite_score, 3),
                    "reasons": t.score.failure_reasons[:3],
                }
            )
        if len(sample_failures) >= 12:
            break

    tel_dict = telemetry.to_dict() if telemetry is not None else {}
    peak_vram_gb = tel_dict.get("gpu", {}).get("peak_vram_gb", 0.0)
    mean_watts = tel_dict.get("gpu", {}).get("mean_power_watts", 0.0)
    tps_per_gb = (out_tps / peak_vram_gb) if peak_vram_gb > 0 else 0.0
    tps_per_watt = (out_tps / mean_watts) if mean_watts > 0 else 0.0

    return ConcurrencyRunResult(
        profile_name=profile_name,
        precision_family=precision_family,
        model=model,
        concurrency=concurrency,
        decoding_mode=decoding_mode,
        total_requests=total_reqs,
        successful_requests=len(ok_traces),
        failed_requests=failed_reqs,
        wall_time_s=wall_time_s,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        output_tokens_per_s=out_tps,
        total_tokens_per_s=tot_tps,
        requests_per_s=rps,
        ttft_p50_ms=_pct(ttfts, 50),
        ttft_p95_ms=_pct(ttfts, 95),
        ttft_p99_ms=_pct(ttfts, 99),
        ttft_mean_ms=_mean(ttfts),
        itl_p50_ms=_pct(all_itls, 50),
        itl_p95_ms=_pct(all_itls, 95),
        itl_p99_ms=_pct(all_itls, 99),
        itl_mean_ms=_mean(all_itls),
        tpot_p50_ms=_pct(tpots, 50),
        tpot_p95_ms=_pct(tpots, 95),
        e2e_p50_ms=_pct(e2es, 50),
        e2e_p95_ms=_pct(e2es, 95),
        composite_accuracy_pct=_mean(all_composites),
        task_pass_rate_pct=_bool_rate_pct(all_passes),
        json_parse_rate_pct=json_parse_rate,
        json_schema_accuracy_pct=json_schema_acc,
        flat_json_accuracy_pct=flat_json_acc,
        nested_json_accuracy_pct=nested_json_acc,
        tool_name_accuracy_pct=tool_name_acc,
        tool_call_accuracy_pct=tool_call_acc,
        single_tool_accuracy_pct=single_tool_acc,
        multi_tool_accuracy_pct=multi_tool_acc,
        telemetry=tel_dict,
        tokens_per_s_per_gb_vram=tps_per_gb,
        tokens_per_s_per_watt=tps_per_watt,
        category_breakdown=category_breakdown,
        sample_failures=sample_failures,
    )


async def run_concurrency_benchmark(
    *,
    base_url: str,
    model: str,
    items: list[EvalItem],
    concurrency: int,
    profile_name: str,
    precision_family: str = "custom",
    decoding_mode: DecodingMode = "unconstrained",
    max_tokens: int = 512,
    temperature: float = 0.0,
    repeats: int = 1,
    warmup_requests: int = 0,
    request_timeout_s: float = 120.0,
    telemetry_poll_interval_s: float = 0.35,
    api_key: str | None = None,
    collect_gpu: bool = True,
    collect_prometheus: bool = True,
    gpu_index: int = 0,
) -> ConcurrencyRunResult:
    """Execute one concurrency sweep point against an OpenAI-compatible vLLM server."""
    base = base_url.rstrip("/")
    chat_url = f"{base}/v1/chat/completions"
    metrics_url = f"{base}/metrics" if collect_prometheus else None

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    limits = httpx.Limits(
        max_connections=max(concurrency + 8, 64),
        max_keepalive_connections=max(concurrency + 4, 32),
    )

    async with httpx.AsyncClient(headers=headers, limits=limits) as client:
        # Optional warmup phase (excluded from measured telemetry)
        if warmup_requests > 0:
            warmup_items = [items[i % len(items)] for i in range(warmup_requests)]
            warmup_sem = asyncio.Semaphore(min(concurrency, warmup_requests))

            async def _warm(it: EvalItem) -> None:
                async with warmup_sem:
                    await _send_streaming_request(
                        client,
                        chat_url,
                        it,
                        model,
                        min(max_tokens, 128),
                        temperature,
                        decoding_mode,
                        request_timeout_s,
                    )

            await asyncio.gather(*(_warm(it) for it in warmup_items))

        # Ensure enough requests are dispatched to saturate the target concurrency
        scheduled_items: list[EvalItem] = []
        for _ in range(repeats):
            scheduled_items.extend(items)
        while len(scheduled_items) < concurrency:
            scheduled_items.append(items[len(scheduled_items) % len(items)])

        collector = TelemetryCollector(
            metrics_url=metrics_url,
            poll_interval_s=telemetry_poll_interval_s,
            gpu_index=gpu_index,
            collect_gpu=collect_gpu,
        )
        await collector.start()

        sem = asyncio.Semaphore(concurrency)

        async def _worker(it: EvalItem) -> RequestTrace:
            async with sem:
                return await _send_streaming_request(
                    client,
                    chat_url,
                    it,
                    model,
                    max_tokens,
                    temperature,
                    decoding_mode,
                    request_timeout_s,
                )

        t_wall_start = time.perf_counter()
        traces = await asyncio.gather(*(_worker(it) for it in scheduled_items))
        wall_time_s = time.perf_counter() - t_wall_start

        telemetry_summary = await collector.stop()

    return aggregate_traces(
        profile_name=profile_name,
        precision_family=precision_family,
        model=model,
        concurrency=concurrency,
        decoding_mode=decoding_mode,
        wall_time_s=wall_time_s,
        traces=list(traces),
        telemetry=telemetry_summary,
    )
