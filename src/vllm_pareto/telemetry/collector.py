"""Unified background telemetry collector for GPU + vLLM /metrics."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

import httpx

from vllm_pareto.hardware import GpuSample, GpuSummary, sample_gpu_once, summarize_gpu_samples
from vllm_pareto.telemetry.prometheus import (
    PrometheusSample,
    PrometheusSummary,
    scrape_vllm_metrics,
    summarize_prometheus_samples,
)


@dataclass
class TelemetrySummary:
    """Combined server-side GPU + vLLM engine telemetry summary."""

    gpu: GpuSummary
    vllm: PrometheusSummary

    def to_dict(self) -> dict:
        return {
            "gpu": self.gpu.to_dict(),
            "vllm": self.vllm.to_dict(),
        }


class TelemetryCollector:
    """Polls nvidia-smi and vLLM /metrics concurrently in the background."""

    def __init__(
        self,
        metrics_url: str | None,
        poll_interval_s: float = 0.35,
        gpu_index: int = 0,
        collect_gpu: bool = True,
    ) -> None:
        self.metrics_url = metrics_url
        self.poll_interval_s = poll_interval_s
        self.gpu_index = gpu_index
        self.collect_gpu = collect_gpu
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._gpu_samples: list[GpuSample] = []
        self._prom_samples: list[PrometheusSample] = []

    async def start(self) -> None:
        self._stop_event.clear()
        self._gpu_samples.clear()
        self._prom_samples.clear()
        self._task = asyncio.create_task(self._poll_loop())

    async def stop(self) -> TelemetrySummary:
        self._stop_event.set()
        if self._task is not None:
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        return TelemetrySummary(
            gpu=summarize_gpu_samples(self._gpu_samples),
            vllm=summarize_prometheus_samples(self._prom_samples),
        )

    async def _poll_loop(self) -> None:
        async with httpx.AsyncClient() as client:
            while not self._stop_event.is_set():
                now = time.perf_counter()
                tasks = []
                if self.collect_gpu:
                    tasks.append(sample_gpu_once(timestamp=now, gpu_index=self.gpu_index))
                else:
                    tasks.append(asyncio.sleep(0, result=None))
                if self.metrics_url:
                    tasks.append(scrape_vllm_metrics(client, self.metrics_url, timestamp=now))
                else:
                    tasks.append(asyncio.sleep(0, result=None))

                gpu_sample, prom_sample = await asyncio.gather(*tasks, return_exceptions=True)
                if isinstance(gpu_sample, GpuSample):
                    self._gpu_samples.append(gpu_sample)
                if isinstance(prom_sample, PrometheusSample):
                    self._prom_samples.append(prom_sample)

                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=self.poll_interval_s)
                except asyncio.TimeoutError:
                    continue
