"""GPU hardware detection and lightweight telemetry via nvidia-smi."""

from __future__ import annotations

import asyncio
import platform
import subprocess
from dataclasses import dataclass, field


@dataclass
class GpuInfo:
    """Static hardware identity of the target NVIDIA GPU."""

    index: int
    name: str
    total_vram_mib: float
    compute_capability: tuple[int, int]
    driver_version: str

    @property
    def total_vram_gb(self) -> float:
        return self.total_vram_mib / 1024.0

    @property
    def sm_str(self) -> str:
        return f"SM {self.compute_capability[0]}.{self.compute_capability[1]}"

    def supports_compute_capability(self, required: tuple[int, int]) -> bool:
        return self.compute_capability >= required

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "name": self.name,
            "total_vram_mib": round(self.total_vram_mib, 1),
            "total_vram_gb": round(self.total_vram_gb, 2),
            "compute_capability": list(self.compute_capability),
            "sm": self.sm_str,
            "driver_version": self.driver_version,
            "host_os": platform.platform(),
        }


@dataclass
class GpuSample:
    """Point-in-time GPU telemetry reading."""

    timestamp: float
    vram_used_mib: float
    vram_total_mib: float
    gpu_util_pct: float
    power_watts: float
    temperature_c: float


@dataclass
class GpuSummary:
    """Aggregated GPU telemetry over a benchmark window."""

    samples: int = 0
    peak_vram_mib: float = 0.0
    mean_vram_mib: float = 0.0
    total_vram_mib: float = 0.0
    peak_vram_pct: float = 0.0
    mean_gpu_util_pct: float = 0.0
    peak_gpu_util_pct: float = 0.0
    mean_power_watts: float = 0.0
    peak_power_watts: float = 0.0
    peak_temp_c: float = 0.0
    raw_samples: list[GpuSample] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict:
        return {
            "samples": self.samples,
            "peak_vram_mib": round(self.peak_vram_mib, 1),
            "peak_vram_gb": round(self.peak_vram_mib / 1024.0, 2),
            "mean_vram_mib": round(self.mean_vram_mib, 1),
            "mean_vram_gb": round(self.mean_vram_mib / 1024.0, 2),
            "total_vram_mib": round(self.total_vram_mib, 1),
            "peak_vram_pct": round(self.peak_vram_pct, 2),
            "mean_gpu_util_pct": round(self.mean_gpu_util_pct, 1),
            "peak_gpu_util_pct": round(self.peak_gpu_util_pct, 1),
            "mean_power_watts": round(self.mean_power_watts, 1),
            "peak_power_watts": round(self.peak_power_watts, 1),
            "peak_temp_c": round(self.peak_temp_c, 1),
        }


def _parse_float(value: str, default: float = 0.0) -> float:
    cleaned = value.strip()
    if not cleaned or cleaned.upper() in {"N/A", "[N/A]", "NONE"}:
        return default
    try:
        return float(cleaned)
    except ValueError:
        return default


def detect_gpu(gpu_index: int = 0) -> GpuInfo | None:
    """Query local NVIDIA GPU metadata via nvidia-smi."""
    cmd = [
        "nvidia-smi",
        f"--id={gpu_index}",
        "--query-gpu=index,name,memory.total,compute_cap,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=True)
    except (FileNotFoundError, subprocess.SubprocessError):
        return None

    line = proc.stdout.strip().splitlines()
    if not line:
        return None
    parts = [p.strip() for p in line[0].split(",")]
    if len(parts) < 5:
        return None

    cc_parts = parts[3].split(".")
    major = int(cc_parts[0]) if len(cc_parts) >= 1 and cc_parts[0].isdigit() else 0
    minor = int(cc_parts[1]) if len(cc_parts) >= 2 and cc_parts[1].isdigit() else 0

    return GpuInfo(
        index=int(parts[0]) if parts[0].isdigit() else gpu_index,
        name=parts[1],
        total_vram_mib=_parse_float(parts[2]),
        compute_capability=(major, minor),
        driver_version=parts[4],
    )


async def sample_gpu_once(timestamp: float, gpu_index: int = 0) -> GpuSample | None:
    """Take a single async GPU utilization & memory snapshot."""
    cmd = [
        "nvidia-smi",
        f"--id={gpu_index}",
        "--query-gpu=memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=3.0)
    except (FileNotFoundError, asyncio.TimeoutError, OSError):
        return None

    if proc.returncode != 0:
        return None

    lines = stdout.decode("utf-8", errors="ignore").strip().splitlines()
    if not lines:
        return None
    parts = [p.strip() for p in lines[0].split(",")]
    if len(parts) < 5:
        return None

    return GpuSample(
        timestamp=timestamp,
        vram_used_mib=_parse_float(parts[0]),
        vram_total_mib=_parse_float(parts[1]),
        gpu_util_pct=_parse_float(parts[2]),
        power_watts=_parse_float(parts[3]),
        temperature_c=_parse_float(parts[4]),
    )


def summarize_gpu_samples(samples: list[GpuSample]) -> GpuSummary:
    """Aggregate raw GPU samples into peak/mean summary statistics."""
    if not samples:
        return GpuSummary()
    vrams = [s.vram_used_mib for s in samples]
    total = max((s.vram_total_mib for s in samples), default=0.0)
    utils = [s.gpu_util_pct for s in samples]
    powers = [s.power_watts for s in samples]
    temps = [s.temperature_c for s in samples]
    peak_vram = max(vrams)
    return GpuSummary(
        samples=len(samples),
        peak_vram_mib=peak_vram,
        mean_vram_mib=sum(vrams) / len(vrams),
        total_vram_mib=total,
        peak_vram_pct=(peak_vram / total * 100.0) if total > 0 else 0.0,
        mean_gpu_util_pct=sum(utils) / len(utils),
        peak_gpu_util_pct=max(utils),
        mean_power_watts=sum(powers) / len(powers),
        peak_power_watts=max(powers),
        peak_temp_c=max(temps),
        raw_samples=samples,
    )
