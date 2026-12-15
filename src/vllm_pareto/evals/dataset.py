"""Dataset models and JSONL loader for structured-output & tool-calling evaluations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


EvalCategory = Literal[
    "flat_json",
    "nested_json",
    "single_tool",
    "multi_tool",
]


class ExpectedToolCall(BaseModel):
    """Expected tool invocation and argument constraints."""

    name: str
    required_args: dict[str, Any] = Field(
        default_factory=dict,
        description="Expected exact/normalized values for critical arguments.",
    )
    arg_types: dict[str, str] = Field(
        default_factory=dict,
        description="Expected JSON types for arguments (string, integer, number, boolean, array, object).",
    )


class EvalItem(BaseModel):
    """Single evaluation test case covering either structured JSON or tool calling."""

    id: str
    category: EvalCategory
    system_prompt: str
    user_prompt: str
    # Structured JSON fields
    json_schema: dict[str, Any] | None = None
    expected_fields: dict[str, Any] = Field(
        default_factory=dict,
        description="Dot-path expected values (e.g. 'deployment.replicas': 3, 'items[0].sku': 'A100').",
    )
    nesting_depth: int = Field(1, ge=1)
    # Tool-calling fields
    tools: list[dict[str, Any]] | None = None
    expected_tool_calls: list[ExpectedToolCall] | None = None
    expect_no_tool_call: bool = False

    @property
    def is_tool_task(self) -> bool:
        return self.category in {"single_tool", "multi_tool"}

    @property
    def is_json_task(self) -> bool:
        return self.category in {"flat_json", "nested_json"}


def load_eval_dataset(path: str | Path) -> list[EvalItem]:
    """Load evaluation items from a JSONL file."""
    dataset_path = Path(path)
    items: list[EvalItem] = []
    with dataset_path.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                payload = json.loads(line)
                items.append(EvalItem.model_validate(payload))
            except Exception as exc:
                raise ValueError(f"Invalid eval item at {dataset_path}:{lineno}: {exc}") from exc
    if not items:
        raise ValueError(f"Eval dataset is empty: {dataset_path}")
    return items
