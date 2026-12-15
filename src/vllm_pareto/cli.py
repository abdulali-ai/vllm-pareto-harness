"""Typer + Rich CLI for vLLM quantization, concurrency, and structured-output Pareto benchmarking."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version as pkg_version
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from vllm_pareto.analysis import analyze_sweep_results, generate_all_plots, generate_sizing_report
from vllm_pareto.config import DecodingMode, SweepConfig, load_sweep_config
from vllm_pareto.evals import load_eval_dataset
from vllm_pareto.hardware import detect_gpu
from vllm_pareto.runner import ManagedVllmServer, detect_served_model, run_concurrency_benchmark


import utils.transport
import utils.session
app = typer.Typer(
    name="vllm-pareto",
    help="vLLM Quantization, Concurrency & Structured-Output Pareto Benchmarking Harness.",
    no_args_is_help=True,
)
console = Console()


def _get_vllm_version() -> str:
    try:
        return pkg_version("vllm")
    except PackageNotFoundError:
        return "not-installed-locally"


def _save_and_render_outputs(payload: dict[str, Any], output_dir: Path) -> tuple[Path, Path, dict[str, Path]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    results_json = output_dir / "results.json"
    results_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    analysis = analyze_sweep_results(payload)
    plot_paths = generate_all_plots(payload, analysis, output_dir / "plots")
    report_path = generate_sizing_report(payload, analysis, plot_paths, output_dir / "sizing_report.md")
    return results_json, report_path, plot_paths


def _print_summary_table(runs: list[dict[str, Any]]) -> None:
    table = Table(title="Benchmark Summary", show_lines=False)
    table.add_column("Profile", style="cyan", no_wrap=True)
    table.add_column("Conc", justify="right")
    table.add_column("Out tok/s", justify="right", style="green")
    table.add_column("TTFT p95", justify="right")
    table.add_column("ITL p95", justify="right")
    table.add_column("Peak KV%", justify="right")
    table.add_column("Comp Acc", justify="right", style="bold")
    table.add_column("Nested JSON", justify="right")
    table.add_column("Tool Acc", justify="right")

    for r in runs:
        kv_pct = r.get("telemetry", {}).get("vllm", {}).get("peak_kv_cache_pct", 0.0)
        table.add_row(
            r["profile_name"],
            str(r["concurrency"]),
            f"{r['output_tokens_per_s']:.1f}",
            f"{r['ttft_p95_ms']:.0f} ms",
            f"{r['itl_p95_ms']:.1f} ms",
            f"{kv_pct:.1f}%",
            f"{r['composite_accuracy_pct']:.1f}%",
            f"{r['nested_json_accuracy_pct']:.1f}%",
            f"{r['tool_call_accuracy_pct']:.1f}%",
        )
    console.print(table)


@app.command()
def doctor(gpu_index: int = typer.Option(0, help="CUDA GPU index to inspect.")) -> None:
    """Inspect local GPU capabilities, vLLM installation, and supported precision families."""
    gpu = detect_gpu(gpu_index=gpu_index)
    vllm_ver = _get_vllm_version()

    if gpu is None:
        console.print("[yellow]No local NVIDIA GPU detected via nvidia-smi.[/yellow]")
        console.print("You can still run `vllm-pareto bench --base-url <url>` against remote servers.")
        return

    precisions = [
        ("BF16 / FP16", (8, 0)),
        ("FP8 (Native W8A8 & FP8 KV-Cache)", (8, 9)),
        ("AWQ / GPTQ (Marlin W4A16)", (8, 0)),
        ("NVFP4 (Native Blackwell FP4)", (10, 0)),
    ]

    table = Table(title=f"Hardware Compatibility — {gpu.name} ({gpu.total_vram_gb:.1f} GB, {gpu.sm_str})")
    table.add_column("Precision / Feature", style="bold")
    table.add_column("Min SM", justify="center")
    table.add_column("Status", justify="center")
    for label, req in precisions:
        ok = gpu.supports_compute_capability(req)
        status = "[green]NATIVE[/green]" if ok else "[yellow]UNSUPPORTED (skip/cloud)[/yellow]"
        table.add_row(label, f"SM {req[0]}.{req[1]}", status)

    console.print(Panel.fit(f"vLLM: [cyan]{vllm_ver}[/cyan] | Driver: [cyan]{gpu.driver_version}[/cyan]"))
    console.print(table)


@app.command("inspect-evals")
def inspect_evals(
    dataset: Path = typer.Option(Path("evals/structured_tool_eval.jsonl"), help="Path to JSONL eval dataset."),
) -> None:
    """Validate and summarize the structured-output and tool-calling eval dataset."""
    items = load_eval_dataset(dataset)
    counts: dict[str, int] = {}
    for it in items:
        counts[it.category] = counts.get(it.category, 0) + 1

    table = Table(title=f"Eval Dataset Summary — {dataset} ({len(items)} items)")
    table.add_column("Category", style="cyan")
    table.add_column("Count", justify="right")
    table.add_column("Avg Nesting Depth", justify="right")
    for cat, cnt in sorted(counts.items()):
        avg_depth = sum(i.nesting_depth for i in items if i.category == cat) / cnt
        table.add_row(cat, str(cnt), f"{avg_depth:.1f}")
    console.print(table)


@app.command()
def bench(
    base_url: str = typer.Option("http://127.0.0.1:8000", help="OpenAI-compatible vLLM server URL."),
    model: str | None = typer.Option(None, help="Served model ID (auto-detected from /v1/models if omitted)."),
    profile_name: str = typer.Option("live-endpoint", help="Label for this endpoint in plots and reports."),
    precision_family: str = typer.Option("custom", help="Precision family label (bf16, fp8, awq, nvfp4, custom)."),
    dataset: Path = typer.Option(Path("evals/structured_tool_eval.jsonl"), help="Path to JSONL eval set."),
    concurrencies: str = typer.Option("1,4,8,16,32", help="Comma-separated concurrency levels."),
    decoding_mode: DecodingMode = typer.Option("unconstrained", help="'unconstrained' or 'guided' JSON decoding."),
    output_dir: Path = typer.Option(Path("results/bench"), help="Directory for JSON results, plots, and report."),
    max_tokens: int = typer.Option(448, help="Max completion tokens per request."),
    repeats: int = typer.Option(1, help="Dataset passes per concurrency level."),
    warmup: int = typer.Option(2, help="Warmup requests before benchmarking."),
    api_key: str | None = typer.Option(None, envvar="OPENAI_API_KEY", help="Optional Bearer API key."),
    collect_gpu: bool = typer.Option(True, help="Poll local nvidia-smi telemetry."),
    collect_prometheus: bool = typer.Option(True, help="Scrape vLLM /metrics for KV-cache telemetry."),
    gpu_index: int = typer.Option(0, help="Local GPU index for nvidia-smi."),
) -> None:
    """Benchmark any already-running OpenAI-compatible vLLM server across concurrency levels."""
    items = load_eval_dataset(dataset)
    conc_list = [int(c.strip()) for c in concurrencies.split(",") if c.strip()]
    gpu_info = detect_gpu(gpu_index=gpu_index) if collect_gpu else None

    async def _run() -> dict[str, Any]:
        resolved_model = model or await detect_served_model(base_url, api_key=api_key)
        console.print(
            f"[bold green]Benchmarking[/bold green] `{resolved_model}` at `{base_url}` "
            f"over concurrencies {conc_list} ({len(items)} eval items, mode={decoding_mode})"
        )
        runs: list[dict[str, Any]] = []
        for idx, conc in enumerate(conc_list):
            console.print(f"  → Running concurrency [bold]{conc}[/bold] ...")
            res = await run_concurrency_benchmark(
                base_url=base_url,
                model=resolved_model,
                items=items,
                concurrency=conc,
                profile_name=profile_name,
                precision_family=precision_family,
                decoding_mode=decoding_mode,
                max_tokens=max_tokens,
                repeats=repeats,
                warmup_requests=warmup if idx == 0 else 0,
                api_key=api_key,
                collect_gpu=collect_gpu,
                collect_prometheus=collect_prometheus,
                gpu_index=gpu_index,
            )
            runs.append(res.to_dict())

        return {
            "name": f"bench-{profile_name}",
            "description": f"External OpenAI-compatible vLLM endpoint benchmark ({base_url})",
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "hardware": gpu_info.to_dict() if gpu_info else None,
            "vllm_version": _get_vllm_version(),
            "dataset_path": str(dataset),
            "dataset_size": len(items),
            "decoding_mode": decoding_mode,
            "concurrencies": conc_list,
            "sla": {"max_ttft_p95_ms": 500.0, "max_itl_p95_ms": 50.0, "max_accuracy_drop_pp": 2.0},
            "profiles": {
                profile_name: {
                    "model": resolved_model,
                    "precision_family": precision_family,
                    "quantization": None,
                    "kv_cache_dtype": "unknown",
                    "is_baseline": True,
                    "memory_footprint": {},
                }
            },
            "skipped_profiles": [],
            "runs": runs,
        }

    payload = asyncio.run(_run())
    results_json, report_path, _ = _save_and_render_outputs(payload, output_dir)
    _print_summary_table(payload["runs"])
    console.print(f"\n[green]Saved results:[/green] {results_json}")
    console.print(f"[green]Sizing report:[/green] {report_path}")


@app.command()
def sweep(
    config: Path = typer.Argument(..., help="Path to YAML sweep configuration file."),
    profiles: str | None = typer.Option(
        None,
        help="Optional comma-separated subset of profile names to execute (e.g. 'bf16,fp8,awq').",
    ),
    concurrencies: str | None = typer.Option(
        None,
        help="Optional comma-separated concurrency override (e.g. '1,4,8,16').",
    ),
    decoding_mode: DecodingMode | None = typer.Option(
        None,
        help="Optional override: 'unconstrained' or 'guided'.",
    ),
    output_dir: Path | None = typer.Option(None, help="Optional output directory override."),
    gpu_index: int = typer.Option(0, help="CUDA GPU index."),
) -> None:
    """Run a managed multi-precision x concurrency vLLM Pareto sweep from a YAML config."""
    cfg: SweepConfig = load_sweep_config(config)
    if concurrencies:
        cfg.concurrencies = [int(c.strip()) for c in concurrencies.split(",") if c.strip()]
    if decoding_mode:
        cfg.decoding_mode = decoding_mode
    if output_dir:
        cfg.output_dir = str(output_dir)

    selected_names = (
        {p.strip() for p in profiles.split(",") if p.strip()} if profiles else None
    )

    dataset_path = cfg.resolve_dataset_path(config.parent)
    items = load_eval_dataset(dataset_path)
    gpu_info = detect_gpu(gpu_index=gpu_index)
    out_dir = Path(cfg.output_dir)
    logs_dir = out_dir / "logs"

    if gpu_info is None:
        console.print("[red]Error:[/red] No local NVIDIA GPU detected for managed vLLM sweep.")
        raise typer.Exit(code=1)

    console.print(
        Panel.fit(
            f"[bold]{cfg.name}[/bold]\n"
            f"GPU: [cyan]{gpu_info.name}[/cyan] ({gpu_info.total_vram_gb:.1f} GB, {gpu_info.sm_str}) | "
            f"vLLM: [cyan]{_get_vllm_version()}[/cyan]\n"
            f"Eval Set: {len(items)} tasks | Concurrencies: {cfg.concurrencies} | Mode: {cfg.decoding_mode}"
        )
    )

    async def _run_sweep() -> dict[str, Any]:
        runs: list[dict[str, Any]] = []
        profiles_meta: dict[str, dict[str, Any]] = {}
        skipped: list[dict[str, Any]] = []

        for prof in cfg.profiles:
            if selected_names is not None and prof.name not in selected_names:
                continue

            if not gpu_info.supports_compute_capability(prof.min_compute_capability):
                reason = (
                    f"requires SM {prof.min_compute_capability[0]}.{prof.min_compute_capability[1]}, "
                    f"detected {gpu_info.sm_str} ({gpu_info.name})"
                )
                console.print(f"[yellow]Skipping `{prof.name}`:[/yellow] {reason}")
                skipped.append({"name": prof.name, "model": prof.model, "reason": reason})
                if not cfg.skip_unsupported_precisions:
                    raise RuntimeError(f"Profile '{prof.name}' unsupported: {reason}")
                continue

            console.print(
                f"\n[bold cyan]=== Launching Profile `{prof.name}` ({prof.model}) ===[/bold cyan]"
            )
            server = ManagedVllmServer(
                profile=prof,
                host=cfg.host,
                port=cfg.port,
                startup_timeout_s=cfg.server_startup_timeout_s,
                log_path=logs_dir / f"{prof.name}.log",
                gpu_index=gpu_index,
            )

            try:
                async with server:
                    fp = server.memory_footprint
                    console.print(
                        f"  [green]Ready in {server.startup_time_s:.1f}s[/green] | "
                        f"Weights: {fp.get('model_weights_gib') or '?'} GiB | "
                        f"KV Pool: {fp.get('kv_cache_tokens_capacity') or '?'} tokens"
                    )
                    profiles_meta[prof.name] = {
                        "model": prof.model,
                        "precision_family": prof.precision_family,
                        "dtype": prof.dtype,
                        "quantization": prof.quantization,
                        "kv_cache_dtype": prof.kv_cache_dtype,
                        "is_baseline": prof.is_baseline,
                        "notes": prof.notes,
                        "startup_time_s": round(server.startup_time_s, 2),
                        "memory_footprint": fp,
                    }

                    for idx, conc in enumerate(cfg.concurrencies):
                        console.print(f"  → Concurrency [bold]{conc}[/bold] ...")
                        res = await run_concurrency_benchmark(
                            base_url=server.base_url,
                            model=prof.name,
                            items=items,
                            concurrency=conc,
                            profile_name=prof.name,
                            precision_family=prof.precision_family,
                            decoding_mode=cfg.decoding_mode,
                            max_tokens=cfg.max_tokens,
                            temperature=cfg.temperature,
                            repeats=cfg.repeats_per_concurrency,
                            warmup_requests=cfg.warmup_requests if idx == 0 else 0,
                            request_timeout_s=cfg.request_timeout_s,
                            telemetry_poll_interval_s=cfg.telemetry_poll_interval_s,
                            collect_gpu=True,
                            collect_prometheus=True,
                            gpu_index=gpu_index,
                        )
                        d = res.to_dict()
                        runs.append(d)
                        console.print(
                            f"    out={d['output_tokens_per_s']:.1f} tok/s | "
                            f"TTFT p95={d['ttft_p95_ms']:.0f}ms | "
                            f"ITL p95={d['itl_p95_ms']:.1f}ms | "
                            f"KV={d['telemetry']['vllm']['peak_kv_cache_pct']:.1f}% | "
                            f"Acc={d['composite_accuracy_pct']:.1f}% "
                            f"(Nested={d['nested_json_accuracy_pct']:.1f}%, Tool={d['tool_call_accuracy_pct']:.1f}%)"
                        )
            except Exception as exc:
                console.print(f"[red]Profile `{prof.name}` failed:[/red] {exc}")
                skipped.append({"name": prof.name, "model": prof.model, "reason": str(exc)[:240]})

        return {
            "name": cfg.name,
            "description": cfg.description,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "hardware": gpu_info.to_dict(),
            "vllm_version": _get_vllm_version(),
            "dataset_path": str(dataset_path),
            "dataset_size": len(items),
            "decoding_mode": cfg.decoding_mode,
            "concurrencies": cfg.concurrencies,
            "sla": cfg.sla.model_dump(),
            "profiles": profiles_meta,
            "skipped_profiles": skipped,
            "runs": runs,
        }

    payload = asyncio.run(_run_sweep())
    results_json, report_path, plot_paths = _save_and_render_outputs(payload, out_dir)
    console.print("")
    _print_summary_table(payload["runs"])
    console.print(f"\n[bold green]Sweep complete![/bold green]")
    console.print(f"  Results JSON : {results_json}")
    console.print(f"  Sizing Report: {report_path}")
    for key, p in plot_paths.items():
        console.print(f"  Plot ({key}): {p}")


@app.command()
def report(
    results_json: Path = typer.Argument(..., help="Path to an existing results.json file."),
    output_dir: Path | None = typer.Option(None, help="Output directory for regenerated plots & report."),
) -> None:
    """Regenerate Pareto plots and Markdown sizing report from a saved results.json."""
    payload = json.loads(results_json.read_text(encoding="utf-8"))
    out_dir = output_dir or results_json.parent
    _, report_path, plot_paths = _save_and_render_outputs(payload, out_dir)
    console.print(f"[green]Regenerated report:[/green] {report_path}")
    for key, p in plot_paths.items():
        console.print(f"  Plot ({key}): {p}")


if __name__ == "__main__":
    app()
