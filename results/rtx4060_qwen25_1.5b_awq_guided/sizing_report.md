# vLLM Quantization & Concurrency Sizing Report — `rtx4060-qwen25-1.5b-pareto`

> RTX 4060 (8 GB VRAM, SM 8.9 Ada Lovelace) quantization x concurrency Pareto sweep on Qwen2.5-1.5B-Instruct comparing BF16, FP8 (W8A8), FP8 + FP8 KV-cache, and AWQ (W4A16). NVFP4 is declared with SM 10.0 requirement and automatically skipped on Ada Lovelace.

## 1. Environment & Benchmark Configuration

| Parameter | Value |
| :--- | :--- |
| **Timestamp (UTC)** | `2026-12-15T08:51:16Z` |
| **GPU Hardware** | `NVIDIA GeForce RTX 4060` (8.0 GB VRAM, SM 8.9, Driver `620.73.04`) |
| **vLLM Version** | `0.35.0` |
| **Decoding Mode** | `guided` |
| **Eval Dataset** | `evals/structured_tool_eval.jsonl` (32 tasks: Flat JSON, Nested JSON, Single Tool, Multi/Edge Tool) |
| **Concurrency Sweep** | `[1, 16, 32]` |
| **Baseline Profile** | `awq` |
| **Target SLA** | p95 TTFT ≤ `500 ms`, p95 ITL ≤ `40 ms`, Accuracy Drop ≤ `2.0 pp` |

## 2. Executive Sizing Findings

- **At 16 concurrent users, `awq`** achieved **1426.9 output tok/s** at **122.7 ms p95 TTFT**, **12.6 ms p95 ITL**, and **95.6%** composite accuracy.
- **Recommended Interactive Production Config** (meeting p95 TTFT ≤ 500 ms, p95 ITL ≤ 40 ms, ≤ 2.0 pp drop): **`awq` @ concurrency 32** (2014.5 tok/s, 95.6% accuracy).

### Workload Sizing Recommendations

| Workload Profile | Selected Config | Output tok/s | p95 TTFT | p95 ITL | Composite Acc | Nested JSON | Tool-Call |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Interactive Chat / Agent SLA** | `awq` @ `c=32` | 2014.5 | 220.7 ms | 8.6 ms | 95.6% | 100.0% | 92.2% |
| **Max Throughput (Quality-Safe)** | `awq` @ `c=32` | 2014.5 | 220.7 ms | 8.6 ms | 95.6% | 100.0% | 92.2% |
| **Strictest Accuracy** | `awq` @ `c=32` | 2014.5 | 220.7 ms | 8.6 ms | 95.6% | 100.0% | 92.2% |

## 3. Joint Pareto Frontier & Systems Scaling Plots

### Throughput vs. Structured-Output & Tool-Call Accuracy Pareto Frontier

![Throughput vs. Structured-Output & Tool-Call Accuracy Pareto Frontier](plots/pareto_throughput_vs_accuracy.png)

### p95 TTFT & p95 ITL Scaling vs. Aggregate Throughput

![p95 TTFT & p95 ITL Scaling vs. Aggregate Throughput](plots/latency_scaling_pareto.png)

### Model Weight VRAM, KV-Cache Pool Capacity & Peak Utilization

![Model Weight VRAM, KV-Cache Pool Capacity & Peak Utilization](plots/vram_and_kv_cache_scaling.png)

### Task-Category Accuracy & Quantization Degradation vs. Baseline

![Task-Category Accuracy & Quantization Degradation vs. Baseline](plots/accuracy_degradation_breakdown.png)

## 4. Precision Memory Footprint & KV-Cache Capacity

| Profile | Model | Quantization | KV Cache Dtype | Model Weights (GiB) | KV-Cache Pool (tokens) | Startup Time |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| `awq` | `Qwen/Qwen2.5-1.5B-Instruct-AWQ` | `checkpoint (awq)` | `auto` | 1.09 | 174,080 | 23.1s |

## 5. Structured-Output & Tool-Calling Accuracy by Precision

| Profile | Composite Acc | Δ vs Base | JSON Parse | JSON Schema | Flat JSON | Nested JSON (Depth 3-4) | Single Tool | Multi/Edge Tool |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `awq` | **95.6%** | baseline | 100.0% | 100.0% | 97.9% | 100.0% | 96.9% | 87.5% |

## 6. Full Precision × Concurrency Telemetry Matrix

| Profile | Conc | Out tok/s | Req/s | TTFT p50/p95 (ms) | ITL p50/p95 (ms) | Peak KV% | Preempts | Peak VRAM | tok/s/W | Comp Acc | Pareto? |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `awq` | 1 | 179.8 | 1.93 | 34 / 70 | 5.4 / 5.5 | 0.7% | 0 | 6.32 GiB | — | 95.6% |  |
| `awq` | 16 | 1426.9 | 15.32 | 68 / 123 | 6.4 / 12.6 | 2.6% | 0 | 6.32 GiB | — | 95.6% |  |
| `awq` | 32 | 2014.5 | 21.62 | 135 / 221 | 8.0 / 8.6 | 3.7% | 0 | 6.32 GiB | — | 95.6% | ★ |

*`★` denotes a point on the 2D Throughput vs. Composite Accuracy Pareto frontier (non-dominated).*
