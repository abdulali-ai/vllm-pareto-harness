# vLLM Quantization & Concurrency Sizing Report — `rtx4060-qwen25-1.5b-pareto`

> RTX 4060 (8 GB VRAM, SM 8.9 Ada Lovelace) quantization x concurrency Pareto sweep on Qwen2.5-1.5B-Instruct comparing BF16, FP8 (W8A8), FP8 + FP8 KV-cache, and AWQ (W4A16). NVFP4 is declared with SM 10.0 requirement and automatically skipped on Ada Lovelace.

## 1. Environment & Benchmark Configuration

| Parameter | Value |
| :--- | :--- |
| **Timestamp (UTC)** | `2026-12-15T08:20:03Z` |
| **GPU Hardware** | `NVIDIA GeForce RTX 4060` (8.0 GB VRAM, SM 8.9, Driver `620.73.04`) |
| **vLLM Version** | `0.35.0` |
| **Decoding Mode** | `unconstrained` |
| **Eval Dataset** | `evals/structured_tool_eval.jsonl` (32 tasks: Flat JSON, Nested JSON, Single Tool, Multi/Edge Tool) |
| **Concurrency Sweep** | `[1, 4, 8, 16, 32]` |
| **Baseline Profile** | `bf16` |
| **Target SLA** | p95 TTFT ≤ `500 ms`, p95 ITL ≤ `40 ms`, Accuracy Drop ≤ `2.0 pp` |

### Hardware-Gated / Skipped Profiles

- **`fp8_kv8`** (`RedHatAI/Qwen2.5-1.5B-Instruct-FP8-dynamic`): skipped — vLLM process exited prematurely (code=1) for profile 'fp8_kv8'.
- **`nvfp4`** (`nvidia/Qwen2.5-1.5B-Instruct-NVFP4`): skipped — requires SM 10.0, detected SM 8.9 (NVIDIA GeForce RTX 4060)

## 2. Executive Sizing Findings

- **At 16 concurrent users, `fp8`** saves **42.4%** model weight VRAM (1.71 GiB) and expands KV-cache capacity **1.44x**, reaches **809.2 tok/s** (1.33x vs. `bf16`), with **<0.1 pp** composite accuracy change.
- **At 16 concurrent users, `awq`** saves **63.3%** model weight VRAM (1.09 GiB) and expands KV-cache capacity **1.70x**, reaches **1437.6 tok/s** (2.36x vs. `bf16`), with **-0.81 pp** composite accuracy, while tool-calling degrades by **1.09 pp**.
- **Recommended Interactive Production Config** (meeting p95 TTFT ≤ 500 ms, p95 ITL ≤ 40 ms, ≤ 2.0 pp drop): **`awq` @ concurrency 32** (2050.7 tok/s, 95.6% accuracy).

### Workload Sizing Recommendations

| Workload Profile | Selected Config | Output tok/s | p95 TTFT | p95 ITL | Composite Acc | Nested JSON | Tool-Call |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Interactive Chat / Agent SLA** | `awq` @ `c=32` | 2050.7 | 214.4 ms | 8.6 ms | 95.6% | 100.0% | 92.2% |
| **Max Throughput (Quality-Safe)** | `awq` @ `c=32` | 2050.7 | 214.4 ms | 8.6 ms | 95.6% | 100.0% | 92.2% |
| **Strictest Accuracy** | `fp8` @ `c=8` | 574.3 | 131.1 ms | 12.0 ms | 96.9% | 100.0% | 93.8% |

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
| `bf16` | `Qwen/Qwen2.5-1.5B-Instruct` | `none` | `auto` | 2.97 | 102,400 | 23.1s |
| `fp8` | `RedHatAI/Qwen2.5-1.5B-Instruct-FP8-dynamic` | `checkpoint (fp8)` | `auto` | 1.71 | 147,456 | 309.8s |
| `awq` | `Qwen/Qwen2.5-1.5B-Instruct-AWQ` | `checkpoint (awq)` | `auto` | 1.09 | 174,080 | 218.6s |

## 5. Structured-Output & Tool-Calling Accuracy by Precision

| Profile | Composite Acc | Δ vs Base | JSON Parse | JSON Schema | Flat JSON | Nested JSON (Depth 3-4) | Single Tool | Multi/Edge Tool |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16` | **96.4%** | baseline | 100.0% | 100.0% | 99.0% | 100.0% | 99.3% | 87.5% |
| `fp8` | **96.7%** | +0.26 pp | 100.0% | 100.0% | 99.8% | 100.0% | 99.5% | 87.5% |
| `awq` | **95.6%** | -0.85 pp | 100.0% | 100.0% | 97.9% | 100.0% | 96.9% | 87.5% |

## 6. Full Precision × Concurrency Telemetry Matrix

| Profile | Conc | Out tok/s | Req/s | TTFT p50/p95 (ms) | ITL p50/p95 (ms) | Peak KV% | Preempts | Peak VRAM | tok/s/W | Comp Acc | Pareto? |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `awq` | 1 | 180.1 | 1.93 | 31 / 70 | 5.3 / 5.5 | 0.7% | 0 | 6.32 GiB | — | 95.6% |  |
| `awq` | 4 | 582.3 | 6.12 | 24 / 78 | 5.5 / 6.1 | 1.0% | 0 | 6.32 GiB | — | 95.6% |  |
| `awq` | 8 | 1018.6 | 10.93 | 33 / 87 | 5.7 / 9.0 | 2.0% | 0 | 6.32 GiB | — | 95.6% |  |
| `awq` | 16 | 1437.6 | 15.43 | 59 / 127 | 6.3 / 12.5 | 2.6% | 0 | 6.32 GiB | — | 95.6% |  |
| `awq` | 32 | 2050.7 | 22.01 | 84 / 214 | 8.0 / 8.6 | 3.8% | 0 | 6.32 GiB | — | 95.6% | ★ |
| `bf16` | 1 | 77.3 | 0.82 | 39 / 156 | 12.7 / 12.9 | 1.2% | 0 | 6.29 GiB | — | 96.4% |  |
| `bf16` | 4 | 263.4 | 2.78 | 41 / 167 | 12.9 / 13.7 | 1.9% | 0 | 6.29 GiB | — | 96.4% |  |
| `bf16` | 8 | 466.3 | 4.98 | 45 / 177 | 13.2 / 15.3 | 3.6% | 0 | 6.29 GiB | — | 96.4% |  |
| `bf16` | 16 | 608.4 | 6.39 | 88 / 197 | 13.7 / 18.2 | 4.6% | 0 | 6.29 GiB | — | 96.4% |  |
| `bf16` | 32 | 997.4 | 10.57 | 154 / 300 | 15.4 / 15.9 | 6.8% | 0 | 6.29 GiB | — | 96.6% |  |
| `fp8` | 1 | 105.2 | 1.09 | 29 / 116 | 9.3 / 9.5 | 0.9% | 0 | 6.27 GiB | — | 96.9% |  |
| `fp8` | 4 | 353.5 | 3.71 | 37 / 125 | 9.5 / 10.1 | 1.4% | 0 | 6.27 GiB | — | 96.7% |  |
| `fp8` | 8 | 574.3 | 5.99 | 37 / 131 | 9.7 / 12.0 | 2.5% | 0 | 6.27 GiB | — | 96.9% | ★ |
| `fp8` | 16 | 809.2 | 8.48 | 57 / 152 | 10.2 / 15.3 | 3.3% | 0 | 6.27 GiB | — | 96.4% |  |
| `fp8` | 32 | 1046.3 | 10.86 | 104 / 225 | 11.8 / 12.5 | 4.7% | 0 | 6.27 GiB | — | 96.7% | ★ |

*`★` denotes a point on the 2D Throughput vs. Composite Accuracy Pareto frontier (non-dominated).*
