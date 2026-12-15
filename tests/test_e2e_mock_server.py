"""End-to-end integration test against a mock OpenAI-compatible SSE + Prometheus server."""

from __future__ import annotations

import asyncio
import json

import pytest
from aiohttp import web

from vllm_pareto.evals import EvalItem, ExpectedToolCall
from vllm_pareto.runner import detect_served_model, run_concurrency_benchmark


async def _start_mock_vllm_server():
    async def handle_models(_request: web.Request) -> web.Response:
        return web.json_response({"object": "list", "data": [{"id": "mock-fp8"}]})

    async def handle_metrics(_request: web.Request) -> web.Response:
        text = (
            'vllm:kv_cache_usage_perc{engine="0"} 0.31\n'
            'vllm:num_requests_running{engine="0"} 4.0\n'
            'vllm:num_requests_waiting{engine="0"} 0.0\n'
            'vllm:num_preemptions_total{engine="0"} 0.0\n'
        )
        return web.Response(text=text, content_type="text/plain")

    async def handle_chat(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        resp = web.StreamResponse(
            status=200,
            headers={"Content-Type": "text/event-stream"},
        )
        await resp.prepare(request)

        has_tools = bool(body.get("tools"))
        if has_tools:
            chunks = [
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "scale_", "arguments": ""}}]}}]},
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "deployment", "arguments": '{"replicas": '}}]}}]},
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '4, "service": "api"}'}}]}}]},
                {"choices": [], "usage": {"prompt_tokens": 42, "completion_tokens": 12}},
            ]
        else:
            tokens = ['{"host":', ' "node-1",', ' "gpus": 4}']
            chunks = [{"choices": [{"delta": {"content": tok}}]} for tok in tokens]
            chunks.append({"choices": [], "usage": {"prompt_tokens": 35, "completion_tokens": 9}})

        for ch in chunks:
            await asyncio.sleep(0.01)
            await resp.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    app = web.Application()
    app.router.add_get("/v1/models", handle_models)
    app.router.add_get("/metrics", handle_metrics)
    app.router.add_post("/v1/chat/completions", handle_chat)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


@pytest.mark.asyncio
async def test_e2e_streaming_client_and_prometheus_telemetry() -> None:
    runner, base_url = await _start_mock_vllm_server()
    try:
        model_id = await detect_served_model(base_url)
        assert model_id == "mock-fp8"

        items = [
            EvalItem(
                id="json_test",
                category="flat_json",
                nesting_depth=1,
                system_prompt="Return JSON.",
                user_prompt="Extract node-1 with 4 gpus.",
                json_schema={
                    "type": "object",
                    "properties": {"host": {"type": "string"}, "gpus": {"type": "integer"}},
                    "required": ["host", "gpus"],
                },
                expected_fields={"host": "node-1", "gpus": 4},
            ),
            EvalItem(
                id="tool_test",
                category="single_tool",
                nesting_depth=1,
                system_prompt="Use tools.",
                user_prompt="Scale api to 4 replicas.",
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "scale_deployment",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "service": {"type": "string"},
                                    "replicas": {"type": "integer"},
                                },
                                "required": ["service", "replicas"],
                            },
                        },
                    }
                ],
                expected_tool_calls=[
                    ExpectedToolCall(name="scale_deployment", required_args={"service": "api", "replicas": 4})
                ],
            ),
        ]

        res = await run_concurrency_benchmark(
            base_url=base_url,
            model=model_id,
            items=items,
            concurrency=4,
            profile_name="mock-fp8",
            precision_family="fp8",
            warmup_requests=1,
            collect_gpu=False,
            collect_prometheus=True,
            telemetry_poll_interval_s=0.02,
        )

        assert res.total_requests == 4
        assert res.successful_requests == 4
        assert res.failed_requests == 0
        assert res.output_tokens_per_s > 0
        assert res.ttft_p50_ms > 0
        assert res.itl_p50_ms > 0
        assert res.composite_accuracy_pct == 100.0
        assert res.json_schema_accuracy_pct == 100.0
        assert res.tool_call_accuracy_pct == 100.0
        assert abs(res.telemetry["vllm"]["peak_kv_cache_pct"] - 31.0) < 0.1
    finally:
        await runner.cleanup()
