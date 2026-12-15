"""Configuration models, YAML loader, and hardware precision compatibility."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


PrecisionFamily = Literal["bf16", "fp16", "fp8", "awq", "gptq", "nvfp4", "custom"]
DecodingMode = Literal["unconstrained", "guided"]


class PrecisionProfile(BaseModel):
    """Defines a single quantization/precision configuration to benchmark."""

    name: str = Field(..., description="Unique display label (e.g., 'bf16', 'fp8', 'awq', 'nvfp4').")
    precision_family: PrecisionFamily = "custom"
    model: str = Field(..., description="HuggingFace repo ID or local path.")
    dtype: str = Field("auto", description="vLLM --dtype flag.")
    quantization: str | None = Field(
        None,
        description="vLLM --quantization flag (e.g., 'fp8', 'awq', 'awq_marlin', 'gptq_marlin', 'modelopt_fp4').",
    )
    kv_cache_dtype: str = Field("auto", description="vLLM --kv-cache-dtype flag ('auto' or 'fp8').")
    gpu_memory_utilization: float = Field(0.88, ge=0.1, le=0.98)
    max_model_len: int = Field(2048, ge=256)
    max_num_seqs: int = Field(64, ge=1)
    enforce_eager: bool = False
    enable_auto_tool_choice: bool = True
    tool_call_parser: str = "hermes"
    extra_vllm_args: list[str] = Field(default_factory=list)
    min_compute_capability: tuple[int, int] = Field(
        (7, 5),
        description="Minimum NVIDIA SM compute capability required for native execution.",
    )
    is_baseline: bool = Field(
        False,
        description="Mark this profile as the accuracy/VRAM baseline (typically BF16).",
    )
    notes: str = ""


class SlaThresholds(BaseModel):
    """Target SLA thresholds rendered on plots and used for sizing recommendations."""

    max_ttft_p95_ms: float = 500.0
    max_itl_p95_ms: float = 50.0
    max_accuracy_drop_pp: float = 2.0


class SweepConfig(BaseModel):
    """Top-level configuration for a full precision x concurrency benchmark sweep."""

    name: str = "vllm-pareto-sweep"
    description: str = ""
    dataset_path: str = "evals/structured_tool_eval.jsonl"
    output_dir: str = "results/latest"
    host: str = "127.0.0.1"
    port: int = 8000
    concurrencies: list[int] = Field(default_factory=lambda: [1, 4, 8, 16, 32])
    decoding_mode: DecodingMode = "unconstrained"
    warmup_requests: int = Field(4, ge=0)
    repeats_per_concurrency: int = Field(
        1,
        ge=1,
        description="How many passes over the eval dataset to run per concurrency level.",
    )
    max_tokens: int = Field(512, ge=32)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    request_timeout_s: float = Field(120.0, ge=5.0)
    server_startup_timeout_s: float = Field(240.0, ge=30.0)
    telemetry_poll_interval_s: float = Field(0.35, ge=0.1)
    skip_unsupported_precisions: bool = True
    sla: SlaThresholds = Field(default_factory=SlaThresholds)
    profiles: list[PrecisionProfile] = Field(default_factory=list)

    def resolve_dataset_path(self, config_dir: Path | None = None) -> Path:
        p = Path(self.dataset_path)
        if p.is_absolute() or p.exists():
            return p
        if config_dir is not None:
            candidate = (config_dir / p).resolve()
            if candidate.exists():
                return candidate
        return p


def load_sweep_config(path: str | Path) -> SweepConfig:
    """Load and validate a YAML sweep configuration file."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return SweepConfig.model_validate(raw)
