# vLLM Pareto Harness (`vllm-pareto`)

An automated AI inference benchmarking harness that bridges **systems telemetry** (aggregate throughput, TTFT, p95 ITL, VRAM weight footprint, KV-cache pool capacity & utilization, preemptions) with **structured-output & tool-calling task accuracy** across quantization precisions (`BF16`, `FP8`, `AWQ`, `NVFP4`) and concurrency levels (`1, 4, 8, 16, 32`).

Designed for AI Infrastructure & Inference engineers evaluating self-hosted open-weight models on OpenAI-compatible `vLLM` servers.

---

## Key Capabilities

- **Dual Execution Modes:**
  - `vllm-pareto sweep <config.yaml>` — Fully managed multi-precision × concurrency orchestration (launches `vllm serve`, verifies `/health` + `/v1/models`, parses actual weight GiB & KV-cache token pool from startup logs, sweeps concurrencies, tears down process groups cleanly, and gates unsupported precisions by GPU SM Compute Capability).
  - `vllm-pareto bench --base-url <url>` — Targets *any* already-running OpenAI-compatible vLLM server (local or remote cloud).
- **True Streaming Systems Telemetry:**
  - Async SSE client (`stream=True`, `include_usage=True`) measuring per-request **TTFT** (p50/p95/p99), per-token **ITL** (p50/p95/p99), **TPOT**, **E2E latency**, and **aggregate output tokens/sec**.
  - Concurrent background telemetry polling both **vLLM Prometheus `/metrics`** (`vllm:kv_cache_usage_perc`, running/waiting queue depth, preemption deltas) and **GPU NVML/`nvidia-smi`** metrics.
- **Multi-Tier Structured-Output & Tool-Calling Eval Suite (32 curated tasks):**
  - **Flat JSON Schema (8):** strict Draft 2020-12 schema + typed fields, enums, bounds, semantic matching.
  - **Deeply Nested JSON (8, depth 3–4):** Kubernetes manifests, multi-line orders, ML job specs, VPC topologies, IAM policies, postmortems.
  - **Single Tool Calling (8):** 6-tool SRE/cloud palette with parameter schema validation + exact argument extraction.
  - **Multi-Tool Parallel & Abstention Edge Cases (8):** parallel dual-tool invocations + 2 no-tool refusal cases.
  - Supports both `--decoding-mode unconstrained` (exposing raw quantization degradation) and `--decoding-mode guided` (`response_format: json_schema` overhead vs. semantic accuracy).
- **Joint Pareto Engine & Automated Sizing Reports:**
  - Computes 2D non-dominated Pareto frontiers, generates 4 high-DPI plots, and writes an executive Markdown sizing report (`sizing_report.md`) with SLA recommendations and precision deltas vs. BF16.

---

## Live Benchmark Results — NVIDIA GeForce RTX 4060 (8 GB VRAM, SM 8.9)

Measured locally on `Qwen2.5-1.5B-Instruct` with `vLLM 0.35.0` across concurrencies `[1, 4, 8, 16, 32]` (`nvfp4` automatically hardware-gated on SM 8.9 < SM 10.0):

| Precision | Model Weights | KV-Cache Pool | Out tok/s (`c=16`) | Out tok/s (`c=32`) | p95 TTFT (`c=16`) | p95 ITL (`c=16`) | Composite Acc | Δ vs BF16 | Tool-Call Acc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`bf16`** (baseline) | 2.97 GiB | 102,400 tok | 608.4 | 997.4 | 197 ms | 18.2 ms | **96.4%** | baseline | 93.3% |
| **`fp8`** (SM 8.9 native) | 1.71 GiB (**-42.4%**) | 147,456 tok (**1.44x**) | **809.2** (1.33x) | 1,046.3 | 152 ms | 15.3 ms | **96.7%** | **+0.26 pp** | **93.5%** |
| **`awq`** (W4A16 Marlin) | 1.09 GiB (**-63.3%**) | 174,080 tok (**1.70x**) | **1,437.6** (2.36x) | **2,050.7** | **127 ms** | **12.5 ms** | **95.6%** | **-0.85 pp** | 92.2% |

> **Full auto-generated sizing report:** [`results/rtx4060_qwen25_1.5b/sizing_report.md`](results/rtx4060_qwen25_1.5b/sizing_report.md)

### Joint Pareto Frontier & Systems Scaling Plots

![Joint Pareto Frontier](results/rtx4060_qwen25_1.5b/plots/pareto_throughput_vs_accuracy.png)

![Latency Scaling](results/rtx4060_qwen25_1.5b/plots/latency_scaling_pareto.png)

![VRAM and KV-Cache Scaling](results/rtx4060_qwen25_1.5b/plots/vram_and_kv_cache_scaling.png)

![Accuracy Breakdown](results/rtx4060_qwen25_1.5b/plots/accuracy_degradation_breakdown.png)

---

## Quickstart

### 1. Install
```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[server,dev]"
```

### 2. Inspect Local GPU & Eval Dataset
```bash
.venv/bin/vllm-pareto doctor
.venv/bin/vllm-pareto inspect-evals
```

### 3. Run a Managed Multi-Precision Sweep
```bash
# Local RTX 4060 8GB sweep (BF16, FP8, AWQ; auto-skips Blackwell-only NVFP4)
.venv/bin/vllm-pareto sweep configs/rtx4060_qwen25_1.5b.yaml

# Tight-VRAM 3B stress test
.venv/bin/vllm-pareto sweep configs/rtx4060_qwen25_3b.yaml

# Cloud H100 / L40S / RTX 5090 / B200 7B-8B sweep (enables native NVFP4 on SM 10.0+)
.venv/bin/vllm-pareto sweep configs/cloud_blackwell_8b.yaml

# Optional: compare guided JSON decoding overhead vs. unconstrained mode
.venv/bin/vllm-pareto sweep configs/rtx4060_qwen25_1.5b.yaml --decoding-mode guided --output-dir results/guided
```

### 4. Benchmark Any Live OpenAI-Compatible Endpoint
```bash
.venv/bin/vllm-pareto bench \
  --base-url http://127.0.0.1:8000 \
  --profile-name fp8-prod \
  --concurrencies 1,4,8,16,32 \
  --output-dir results/live_fp8
```

### 5. Regenerate Plots & Report From Saved Results
```bash
.venv/bin/vllm-pareto report results/rtx4060_qwen25_1.5b/results.json
```

### 6. Run Test Suite (CPU-Only, Mock SSE + Prometheus Server)
```bash
.venv/bin/pytest -v
```

---

## Repository Structure

```text
├── configs/
│   ├── rtx4060_qwen25_1.5b.yaml       # Verified 8GB RTX 4060 sweep config
│   ├── rtx4060_qwen25_3b.yaml         # 3B tight-VRAM KV-cache stress config
│   └── cloud_blackwell_8b.yaml        # 7B-8B cloud / Blackwell NVFP4 template
├── evals/
│   └── structured_tool_eval.jsonl     # 32-task JSON schema & tool-calling eval set
├── src/vllm_pareto/
│   ├── config.py                      # Pydantic sweep & precision profile schemas
│   ├── hardware.py                    # SM compute capability detection & GPU sampler
│   ├── evals/                         # Dataset loader + Draft 2020-12 & tool-call scorer
│   ├── telemetry/                     # Async vLLM /metrics scraper + unified collector
│   ├── runner/                        # Streaming SSE load generator + managed vLLM controller
│   ├── analysis/                      # Pareto frontier engine, matplotlib plots, Markdown report
│   └── cli.py                         # Typer + Rich CLI
├── tests/                             # Unit & end-to-end mock-server integration tests
└── results/rtx4060_qwen25_1.5b/       # Verified RTX 4060 benchmark outputs & plots
```
