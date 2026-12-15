"""Unit tests for eval dataset validity and JSON/tool-calling scorer."""

from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator

from vllm_pareto.evals import EvalItem, load_eval_dataset, score_response


DATASET_PATH = Path(__file__).resolve().parents[1] / "evals" / "structured_tool_eval.jsonl"


def test_default_dataset_loads_and_schemas_are_valid() -> None:
    items = load_eval_dataset(DATASET_PATH)
    assert len(items) == 32
    categories = {it.category for it in items}
    assert categories == {"flat_json", "nested_json", "single_tool", "multi_tool"}

    for item in items:
        if item.json_schema is not None:
            Draft202012Validator.check_schema(item.json_schema)
        if item.tools:
            for tool in item.tools:
                params = tool["function"]["parameters"]
                Draft202012Validator.check_schema(params)


def test_flat_json_exact_and_fenced_pass() -> None:
    items = {it.id: it for it in load_eval_dataset(DATASET_PATH)}
    item = items["flat_01_gpu_node"]
    valid_obj = {
        "hostname": "inf-us-west-04",
        "gpu_model": "H100",
        "gpu_count": 8,
        "vram_gb_per_gpu": 80,
        "precision": "fp8",
        "nvlink_enabled": True,
    }
    res = score_response(item, json.dumps(valid_obj))
    assert res.json_valid is True
    assert res.schema_valid is True
    assert res.semantic_score == 1.0
    assert res.task_passed is True
    assert res.composite_score == 1.0

    # Markdown fenced JSON should still parse cleanly
    fenced = f"```json\n{json.dumps(valid_obj, indent=2)}\n```"
    res_fenced = score_response(item, fenced)
    assert res_fenced.task_passed is True


def test_nested_json_catches_deep_schema_and_field_errors() -> None:
    items = {it.id: it for it in load_eval_dataset(DATASET_PATH)}
    item = items["nested_01_k8s_deployment"]
    bad_obj = {
        "metadata": {
            "name": "vllm-qwen",
            "namespace": "ml-prod",
            "labels": {"app": "qwen-router", "tier": "INVALID_TIER"},
        },
        "spec": {
            "replicas": 5,  # wrong (expected 3)
            "template": {
                "containers": [
                    {
                        "name": "vllm",
                        "image": "vllm/vllm-openai:v0.8.2",
                        "port": 8000,
                        "resources": {"limits": {"gpu": 2, "memory_gi": 64}},
                    }
                ]
            },
        },
    }
    res = score_response(item, json.dumps(bad_obj))
    assert res.json_valid is True
    assert res.schema_valid is False
    assert res.task_passed is False
    assert res.semantic_score is not None and res.semantic_score < 1.0
    assert any("schema_error" in r for r in res.failure_reasons)


def test_truncated_json_fails_cleanly() -> None:
    items = {it.id: it for it in load_eval_dataset(DATASET_PATH)}
    item = items["nested_02_order_manifest"]
    res = score_response(item, '{"order_id": "PO-7742", "customer": {"company": "OrbitX')
    assert res.json_valid is False
    assert res.schema_valid is False
    assert res.composite_score == 0.0
    assert res.task_passed is False


def test_single_tool_native_and_hermes_fallback() -> None:
    items = {it.id: it for it in load_eval_dataset(DATASET_PATH)}
    item = items["tool_single_01_scale"]

    native_calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "scale_deployment",
                "arguments": json.dumps(
                    {
                        "cluster": "prod-us-east",
                        "namespace": "inference",
                        "deployment": "vllm-worker",
                        "replicas": 12,
                        "dry_run": False,
                    }
                ),
            },
        }
    ]
    res = score_response(item, "", native_calls)
    assert res.tool_name_match is True
    assert res.tool_args_schema_valid is True
    assert res.task_passed is True
    assert res.composite_score == 1.0

    # Hermes <tool_call> fallback when server doesn't extract tool_calls
    hermes_text = (
        '<tool_call>{"name": "scale_deployment", "arguments": '
        '{"cluster": "prod-us-east", "namespace": "inference", "deployment": "vllm-worker", "replicas": 12}}</tool_call>'
    )
    res_fallback = score_response(item, hermes_text, [])
    assert res_fallback.task_passed is True


def test_multi_tool_order_independent_and_abstention() -> None:
    items = {it.id: it for it in load_eval_dataset(DATASET_PATH)}
    multi_item: EvalItem = items["tool_multi_01_triage_and_rollback"]

    # Reverse order of expected calls should still pass
    calls = [
        {
            "function": {
                "name": "create_incident_ticket",
                "arguments": json.dumps(
                    {
                        "title": "JSON regression after deploy",
                        "severity": "sev2",
                        "service": "chat-completions",
                        "page_oncall": True,
                    }
                ),
            }
        },
        {
            "function": {
                "name": "rollback_release",
                "arguments": json.dumps(
                    {
                        "service": "chat-completions",
                        "environment": "production",
                        "target_version": "v1.9.0",
                    }
                ),
            }
        },
    ]
    res = score_response(multi_item, "", calls)
    assert res.task_passed is True
    assert res.composite_score == 1.0

    # Abstention task should pass with no tool call and fail with any hallucinated tool call
    abstain_item = items["tool_multi_07_abstain_conceptual"]
    assert score_response(abstain_item, "TTFT is time to first token; ITL is inter-token latency.", []).task_passed is True
    assert score_response(abstain_item, "", [calls[0]]).task_passed is False
