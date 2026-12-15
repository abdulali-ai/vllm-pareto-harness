# vLLM Pareto Harness (`vllm-pareto`)

[![CI](https://github.com/abdulali-ai/vllm-pareto-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/abdulali-ai/vllm-pareto-harness/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![vLLM](https://img.shields.io/badge/vLLM-0.35.0%20verified-059669)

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

Measured locally on `Qwen2.5-1.5B-Instruct` with `vLLM 0.35.0` across concurrencies `[1, 4, 8, 16, 32]` (`nvfp4` automatically hardware-gated on SM 8.9; SM 10.0+ gate covers both datacenter Blackwell B200 at SM 10.0 and consumer RTX 5090 at SM 12.0):

| Precision | Model Weights | KV-Cache Pool | Out tok/s (`c=16`) | Out tok/s (`c=32`) | p95 TTFT (`c=16`) | p95 ITL (`c=16`) | Peak KV% (`c=32`) / Preempts | Composite Acc | Δ vs BF16 | Tool-Call Acc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **`bf16`** (baseline) | 2.97 GiB | 102,400 tok | 608.4 | 997.4 | 197 ms | 18.2 ms | 6.8% / 0 | **96.4%** | baseline | 93.3% |
| **`fp8`** (SM 8.9 native) | 1.71 GiB (**-42.4%**) | 147,456 tok (**1.44x**) | **809.2** (1.33x) | 1,046.3 | 152 ms | 15.3 ms | 4.7% / 0 | **96.7%** | **+0.26 pp** | **93.5%** |
| **`awq`** (W4A16 Marlin) | 1.09 GiB (**-63.3%**) | 174,080 tok (**1.70x**) | **1,437.6** (2.36x) | **2,050.7** | **127 ms** | **12.5 ms** | **3.8% / 0** | **95.6%** | **-0.85 pp** | 92.2% |

### Key Findings
- **FP8 (SM 8.9 native)** cuts model weight memory by **42.4%** (2.97 → 1.71 GiB) and expands the KV-cache pool by **1.44x**, delivering **1.33x** higher throughput at `c=16` (`809.2` vs. `608.4 tok/s`) with a **+0.26 pp** composite accuracy delta.
- **AWQ (W4A16 Marlin)** shrinks weights by **63.3%** (`1.09 GiB`, **1.70x** KV-cache pool) and pushes throughput to **2,050.7 tok/s** at `c=32` (**2.36x** at `c=16`), trading off only **-0.85 pp** in composite structured-output accuracy (`95.6%` vs. `96.4%`).
- **Tail latency under load:** At `c=16`, AWQ cuts p95 TTFT from **197 ms → 127 ms** and p95 ITL from **18.2 ms → 12.5 ms** with **0 KV-cache preemptions** (`3.8%` peak KV utilization at `c=32`), keeping interactive streaming well inside real-time SLOs on an 8 GB consumer GPU.

### Guided (`response_format: json_schema`) vs. Unconstrained Decoding (`awq` @ `c=32`)

Comparing vLLM's `xgrammar` constrained decoding against unconstrained prompting on `Qwen/Qwen2.5-1.5B-Instruct-AWQ` at peak concurrency (`c=32`):

| Decoding Mode | Out tok/s | TTFT p50 / p95 | ITL p50 / p95 | Peak KV% / Preempts | JSON Schema Acc | Composite Acc |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: |
| **`unconstrained`** | 2,050.7 | 84 / 214 ms | 8.0 / 8.6 ms | 3.8% / 0 | 100.0% | 95.6% |
| **`guided`** (`json_schema` / xgrammar) | 2,014.5 (**-1.8%**) | **135** / 221 ms (**+51 ms p50**) | 8.0 / 8.6 ms | 3.7% / 0 | 100.0% | 95.6% |

> **Takeaway:** Structured grammar masking adds **+51 ms** to median TTFT at `c=32` (`-1.8%` aggregate throughput, negligible decode ITL impact) while leaving AWQ's composite score unchanged at `95.6%`—confirming that AWQ's `-0.85 pp` delta vs. BF16 stems from **semantic field & tool-argument drift**, not JSON syntax errors. Full guided artifacts are saved in [`results/rtx4060_qwen25_1.5b_awq_guided/`](results/rtx4060_qwen25_1.5b_awq_guided/sizing_report.md).

> **Full auto-generated multi-precision sizing report:** [`results/rtx4060_qwen25_1.5b/sizing_report.md`](results/rtx4060_qwen25_1.5b/sizing_report.md)

### Joint Pareto Frontier & Systems Scaling Plots

![Joint Pareto Frontier](results/rtx4060_qwen25_1.5b/plots/pareto_throughput_vs_accuracy.png)

![Latency Scaling](results/rtx4060_qwen25_1.5b/plots/latency_scaling_pareto.png)

![VRAM and KV-Cache Scaling](results/rtx4060_qwen25_1.5b/plots/vram_and_kv_cache_scaling.png)

![Accuracy Breakdown](results/rtx4060_qwen25_1.5b/plots/accuracy_degradation_breakdown.png)

---

## Benchmarking Hygiene & Scoring Methodology

### Measurement Controls
- **Warmup Exclusion:** Each precision profile runs `3` warmup requests prior to `c=1` to prime CUDA kernels and JIT caches; warmup traffic is strictly excluded from timed metrics and telemetry windows.
- **Prefix Caching:** vLLM's automatic prefix caching (`enable_prefix_caching=True`) is left enabled by default to reflect realistic production serving where system prompts and shared tool schemas repeat across requests. To isolate cold-prefill TTFT without shared-prefix reuse, add `--no-enable-prefix-caching` to `extra_vllm_args` in the sweep YAML.
- **Decoding & Serving Budgets:** All runs use deterministic greedy decoding (`temperature=0.0`), `max_tokens=448`, `max_model_len=2048`, `max_num_seqs=64`, and `gpu_memory_utilization=0.85`. Actual model weight GiB and KV-cache token capacities are parsed directly from vLLM startup logs rather than relying solely on `nvidia-smi` pre-allocated pool totals.
- **Contention & Telemetry Sampling:** During each concurrency window, a background collector polls vLLM `/metrics` and `nvidia-smi` every `300 ms` to record peak/mean `vllm:kv_cache_usage_perc`, running/waiting queue depth, and `vllm:num_preemptions_total` deltas. For VRAM-bound contention testing on 8 GB GPUs, use [`configs/rtx4060_qwen25_3b.yaml`](configs/rtx4060_qwen25_3b.yaml).

### Composite Accuracy Formula
Every eval item produces a continuous score in `[0.0, 1.0]` (failed/timed-out HTTP requests score `0.0` so errors cannot inflate accuracy), and **Composite Accuracy (%)** is the unweighted mean across all 32 tasks × 100:

- **Structured JSON tasks (`flat_json`, `nested_json`):**
  $$\text{Score}_{\text{JSON}} = 0.50 \times \mathbb{I}(\text{Draft 2020-12 Schema Valid}) + 0.50 \times \frac{\text{Matched Dot-Path Fields}}{\text{Total Expected Fields}}$$
  *(Invalid or truncated JSON scores `0.0` immediately.)*
- **Tool-calling tasks (`single_tool`, `multi_tool`):**
  $$\text{Score}_{\text{Tool}} = \left(0.35 \times \text{Tool Name Match} + 0.30 \times \text{Param Schema Valid} + 0.35 \times \text{Required Arg Value Match}\right) \times p_{\text{extra}}$$
  where $p_{\text{extra}} = 0.85$ if unexpected extra tool calls are emitted (else `1.0`), parallel multi-tool calls are matched order-independently, and no-tool abstention edge cases (`expect_no_tool_call: true`) score binary `1.0` / `0.0`.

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

# Tight-VRAM 3B stress test (exposes KV-cache pressure & queueing on 8 GB GPUs)
.venv/bin/vllm-pareto sweep configs/rtx4060_qwen25_3b.yaml

# Cloud H100 / L40S / RTX 5090 / B200 7B-8B sweep (enables native NVFP4 on SM 10.0+)
.venv/bin/vllm-pareto sweep configs/cloud_blackwell_8b.yaml

# Benchmark constrained JSON decoding overhead vs. unconstrained mode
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
├── .github/workflows/ci.yml           # Automated pytest + eval validation CI (Python 3.11 & 3.12)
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
└── results/
    ├── rtx4060_qwen25_1.5b/           # Verified RTX 4060 multi-precision sweep & Pareto plots
    └── rtx4060_qwen25_1.5b_awq_guided/# Guided vs. unconstrained decoding benchmark artifacts
```
