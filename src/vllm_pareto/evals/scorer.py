"""Strict JSON schema, semantic extraction, and tool-calling evaluator."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import jsonschema
from jsonschema import Draft202012Validator

from vllm_pareto.evals.dataset import EvalItem, ExpectedToolCall


_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_HERMES_TOOL_RE = re.compile(r"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>", re.IGNORECASE)
_PATH_TOKEN_RE = re.compile(r"([^\.\[\]]+)|\[(\d+)\]")


@dataclass
class EvalScore:
    """Detailed accuracy breakdown for one model response."""

    item_id: str
    category: str
    nesting_depth: int = 1
    json_valid: bool | None = None
    schema_valid: bool | None = None
    semantic_score: float | None = None
    tool_name_match: bool | None = None
    tool_args_schema_valid: bool | None = None
    tool_args_value_score: float | None = None
    task_passed: bool = False
    composite_score: float = 0.0
    failure_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "category": self.category,
            "nesting_depth": self.nesting_depth,
            "json_valid": self.json_valid,
            "schema_valid": self.schema_valid,
            "semantic_score": (
                round(self.semantic_score, 4) if self.semantic_score is not None else None
            ),
            "tool_name_match": self.tool_name_match,
            "tool_args_schema_valid": self.tool_args_schema_valid,
            "tool_args_value_score": (
                round(self.tool_args_value_score, 4)
                if self.tool_args_value_score is not None
                else None
            ),
            "task_passed": self.task_passed,
            "composite_score": round(self.composite_score, 4),
            "failure_reasons": self.failure_reasons,
        }


def extract_json_payload(text: str) -> tuple[Any | None, str | None]:
    """Parse a JSON object/array from model text, tolerating markdown fences."""
    stripped = text.strip()
    if not stripped:
        return None, "empty_response"

    # First try strict direct parse
    try:
        return json.loads(stripped), None
    except json.JSONDecodeError:
        pass

    # Fallback: fenced ```json ... ``` block
    fence_match = _CODE_FENCE_RE.search(stripped)
    if fence_match:
        candidate = fence_match.group(1).strip()
        try:
            return json.loads(candidate), None
        except json.JSONDecodeError as exc:
            return None, f"json_decode_error_in_fence: {exc.msg}"

    # Last resort: extract outermost {...} if surrounded by brief prose
    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidate = stripped[first_brace : last_brace + 1]
        try:
            return json.loads(candidate), None
        except json.JSONDecodeError as exc:
            return None, f"json_decode_error: {exc.msg}"

    return None, "no_valid_json_found"


def _resolve_dot_path(obj: Any, path: str) -> tuple[bool, Any]:
    """Resolve paths like 'deployment.replicas' or 'items[0].sku'."""
    curr = obj
    for match in _PATH_TOKEN_RE.finditer(path):
        key, idx = match.group(1), match.group(2)
        if key is not None:
            if isinstance(curr, dict) and key in curr:
                curr = curr[key]
            else:
                return False, None
        elif idx is not None:
            i = int(idx)
            if isinstance(curr, list) and 0 <= i < len(curr):
                curr = curr[i]
            else:
                return False, None
    return True, curr


def _values_match(actual: Any, expected: Any) -> bool:
    """Compare extracted JSON/tool values with light type/case normalization."""
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual == expected
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if isinstance(actual, (int, float)) and not isinstance(actual, bool):
            return abs(float(actual) - float(expected)) <= 1e-4 * max(1.0, abs(float(expected)))
        return False
    if isinstance(expected, str):
        if not isinstance(actual, str):
            return False
        return actual.strip().lower() == expected.strip().lower()
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        return all(_values_match(a, e) for a, e in zip(actual, expected))
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        return all(k in actual and _values_match(actual[k], v) for k, v in expected.items())
    return actual == expected


def _validate_against_schema(instance: Any, schema: dict[str, Any]) -> tuple[bool, str | None]:
    try:
        validator = Draft202012Validator(schema)
        errors = sorted(validator.iter_errors(instance), key=lambda e: list(e.path))
        if not errors:
            return True, None
        first = errors[0]
        loc = ".".join(str(p) for p in first.path) or "<root>"
        return False, f"schema_error({loc}): {first.message}"
    except jsonschema.SchemaError as exc:
        return False, f"invalid_eval_schema: {exc.message}"


def _score_json_item(item: EvalItem, text: str) -> EvalScore:
    score = EvalScore(
        item_id=item.id,
        category=item.category,
        nesting_depth=item.nesting_depth,
    )
    parsed, err = extract_json_payload(text)
    if parsed is None:
        score.json_valid = False
        score.schema_valid = False
        score.semantic_score = 0.0
        score.task_passed = False
        score.composite_score = 0.0
        score.failure_reasons.append(err or "json_parse_failed")
        return score

    score.json_valid = True

    # Schema validation
    if item.json_schema is not None:
        ok, schema_err = _validate_against_schema(parsed, item.json_schema)
        score.schema_valid = ok
        if not ok and schema_err:
            score.failure_reasons.append(schema_err)
    else:
        score.schema_valid = True

    # Semantic field extraction checks
    if item.expected_fields:
        matched = 0
        for path, expected_val in item.expected_fields.items():
            found, actual_val = _resolve_dot_path(parsed, path)
            if found and _values_match(actual_val, expected_val):
                matched += 1
            else:
                score.failure_reasons.append(
                    f"field_mismatch({path}): expected={expected_val!r}, actual={actual_val!r}"
                )
        score.semantic_score = matched / len(item.expected_fields)
    else:
        score.semantic_score = 1.0

    # Composite: 50% strict schema + 50% semantic accuracy (0 if invalid JSON)
    schema_num = 1.0 if score.schema_valid else 0.0
    score.composite_score = 0.5 * schema_num + 0.5 * (score.semantic_score or 0.0)
    score.task_passed = bool(score.schema_valid and (score.semantic_score or 0.0) >= 0.999)
    return score


def _extract_fallback_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parse Hermes-style <tool_call> tags if a server didn't extract tool_calls."""
    extracted: list[dict[str, Any]] = []
    for match in _HERMES_TOOL_RE.finditer(text):
        try:
            obj = json.loads(match.group(1))
            if isinstance(obj, dict) and "name" in obj:
                args = obj.get("arguments", {})
                extracted.append(
                    {
                        "function": {
                            "name": str(obj["name"]),
                            "arguments": (
                                args if isinstance(args, str) else json.dumps(args)
                            ),
                        }
                    }
                )
        except json.JSONDecodeError:
            continue
    return extracted


def _normalize_tool_calls(
    raw_tool_calls: list[dict[str, Any]] | None,
    text: str,
) -> list[tuple[str, dict[str, Any] | None, str | None]]:
    """Return list of (name, parsed_args_dict_or_none, parse_error)."""
    calls = list(raw_tool_calls or [])
    if not calls and text:
        calls = _extract_fallback_tool_calls(text)

    normalized: list[tuple[str, dict[str, Any] | None, str | None]] = []
    for call in calls:
        fn = call.get("function", {}) if isinstance(call, dict) else {}
        name = str(fn.get("name", "")).strip()
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, dict):
            normalized.append((name, raw_args, None))
        elif isinstance(raw_args, str):
            raw_args_s = raw_args.strip() or "{}"
            try:
                parsed = json.loads(raw_args_s)
                if isinstance(parsed, dict):
                    normalized.append((name, parsed, None))
                else:
                    normalized.append((name, None, "tool_args_not_object"))
            except json.JSONDecodeError as exc:
                normalized.append((name, None, f"tool_args_json_error: {exc.msg}"))
        else:
            normalized.append((name, None, "tool_args_invalid_type"))
    return normalized


def _get_tool_param_schema(item: EvalItem, tool_name: str) -> dict[str, Any] | None:
    if not item.tools:
        return None
    for tool in item.tools:
        fn = tool.get("function", {})
        if fn.get("name") == tool_name:
            return fn.get("parameters")
    return None


def _score_tool_item(
    item: EvalItem,
    text: str,
    raw_tool_calls: list[dict[str, Any]] | None,
) -> EvalScore:
    score = EvalScore(
        item_id=item.id,
        category=item.category,
        nesting_depth=item.nesting_depth,
    )
    calls = _normalize_tool_calls(raw_tool_calls, text)

    # Abstention / no-tool edge case
    if item.expect_no_tool_call:
        abstained = len(calls) == 0
        score.tool_name_match = abstained
        score.tool_args_schema_valid = abstained
        score.tool_args_value_score = 1.0 if abstained else 0.0
        score.task_passed = abstained
        score.composite_score = 1.0 if abstained else 0.0
        if not abstained:
            names = [c[0] for c in calls]
            score.failure_reasons.append(f"unexpected_tool_call: {names}")
        return score

    expected_list: list[ExpectedToolCall] = item.expected_tool_calls or []
    if not expected_list:
        score.task_passed = True
        score.composite_score = 1.0
        return score

    if not calls:
        score.tool_name_match = False
        score.tool_args_schema_valid = False
        score.tool_args_value_score = 0.0
        score.task_passed = False
        score.composite_score = 0.0
        score.failure_reasons.append("missing_tool_call")
        return score

    # Match expected tool calls greedily by name (order-independent for parallel calls)
    unmatched_actual = list(range(len(calls)))
    matched_pairs: list[tuple[ExpectedToolCall, tuple[str, dict[str, Any] | None, str | None]]] = []
    for exp in expected_list:
        chosen_idx = None
        for idx in unmatched_actual:
            if calls[idx][0] == exp.name:
                chosen_idx = idx
                break
        if chosen_idx is not None:
            unmatched_actual.remove(chosen_idx)
            matched_pairs.append((exp, calls[chosen_idx]))
        else:
            score.failure_reasons.append(f"missing_expected_tool({exp.name})")

    extra_calls_penalty = len(unmatched_actual) > 0
    if extra_calls_penalty:
        extra_names = [calls[i][0] for i in unmatched_actual]
        score.failure_reasons.append(f"unexpected_extra_tools({extra_names})")

    name_match_ratio = len(matched_pairs) / len(expected_list)
    score.tool_name_match = (len(matched_pairs) == len(expected_list)) and not extra_calls_penalty

    # Validate arguments against tool parameter schema and expected values
    schema_passes = 0
    arg_checks_total = 0
    arg_checks_passed = 0

    for exp, (actual_name, parsed_args, parse_err) in matched_pairs:
        if parse_err is not None or parsed_args is None:
            score.failure_reasons.append(f"{actual_name}:{parse_err or 'invalid_args'}")
            arg_checks_total += max(1, len(exp.required_args))
            continue

        param_schema = _get_tool_param_schema(item, actual_name)
        if param_schema is not None:
            ok, schema_err = _validate_against_schema(parsed_args, param_schema)
            if ok:
                schema_passes += 1
            else:
                score.failure_reasons.append(f"{actual_name}:{schema_err}")
        else:
            schema_passes += 1

        if exp.required_args:
            for arg_k, arg_v in exp.required_args.items():
                arg_checks_total += 1
                if arg_k in parsed_args and _values_match(parsed_args[arg_k], arg_v):
                    arg_checks_passed += 1
                else:
                    score.failure_reasons.append(
                        f"{actual_name}.arg_mismatch({arg_k}): expected={arg_v!r}, actual={parsed_args.get(arg_k)!r}"
                    )
        else:
            arg_checks_total += 1
            arg_checks_passed += 1

    # Penalize unmatched expected calls in denominator
    missing_count = len(expected_list) - len(matched_pairs)
    for _ in range(missing_count):
        arg_checks_total += 1

    all_schemas_ok = (schema_passes == len(expected_list)) and not extra_calls_penalty
    score.tool_args_schema_valid = all_schemas_ok
    value_score = (arg_checks_passed / arg_checks_total) if arg_checks_total > 0 else 0.0
    if extra_calls_penalty:
        value_score *= max(0.0, 1.0 - 0.25 * len(unmatched_actual))
    score.tool_args_value_score = value_score

    schema_ratio = schema_passes / len(expected_list)
    score.composite_score = (
        35.0 * name_match_ratio + 30.0 * schema_ratio + 35.0 * value_score
    ) / 100.0
    if extra_calls_penalty:
        score.composite_score *= 0.85
    score.task_passed = bool(
        score.tool_name_match and score.tool_args_schema_valid and value_score >= 0.999
    )
    return score


def score_response(
    item: EvalItem,
    text: str,
    raw_tool_calls: list[dict[str, Any]] | None = None,
) -> EvalScore:
    """Evaluate a model output against an EvalItem's schema and semantic/tool criteria."""
    if item.is_tool_task:
        return _score_tool_item(item, text, raw_tool_calls)
    return _score_json_item(item, text)
