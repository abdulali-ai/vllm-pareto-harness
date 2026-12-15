"""Managed vLLM OpenAI-compatible server lifecycle controller."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

from vllm_pareto.config import PrecisionProfile
from vllm_pareto.hardware import sample_gpu_once


def _is_port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def _find_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


_WEIGHTS_GIB_RE = re.compile(r"Model loading took\s+([0-9]+(?:\.[0-9]+)?)\s*GiB", re.IGNORECASE)
_KV_TOKENS_RE = re.compile(r"GPU KV cache size:\s*([0-9,]+)\s*tokens", re.IGNORECASE)
_MAX_CONCURRENCY_RE = re.compile(
    r"Maximum concurrency for\s+[0-9,]+\s+tokens per request:\s*([0-9]+(?:\.[0-9]+)?)x",
    re.IGNORECASE,
)


def parse_vllm_memory_footprint(log_text: str) -> dict[str, float | int | None]:
    """Extract actual model weight GiB and KV-cache token capacity from vLLM startup logs."""
    weights_gib: float | None = None
    kv_tokens: int | None = None
    max_conc: float | None = None

    m_w = _WEIGHTS_GIB_RE.search(log_text)
    if m_w:
        weights_gib = float(m_w.group(1))
    m_kv = _KV_TOKENS_RE.search(log_text)
    if m_kv:
        kv_tokens = int(m_kv.group(1).replace(",", ""))
    m_c = _MAX_CONCURRENCY_RE.search(log_text)
    if m_c:
        max_conc = float(m_c.group(1))

    return {
        "model_weights_gib": round(weights_gib, 3) if weights_gib is not None else None,
        "kv_cache_tokens_capacity": kv_tokens,
        "kv_cache_max_concurrency_est": round(max_conc, 2) if max_conc is not None else None,
    }


async def detect_served_model(base_url: str, api_key: str | None = None) -> str:
    """Query /v1/models on an OpenAI-compatible server and return the first model ID."""
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    async with httpx.AsyncClient(headers=headers, timeout=10.0) as client:
        resp = await client.get(f"{base_url.rstrip('/')}/v1/models")
        resp.raise_for_status()
        payload = resp.json()
        data = payload.get("data") or []
        if not data:
            raise RuntimeError(f"No models reported by {base_url}/v1/models")
        return str(data[0]["id"])


def build_vllm_command(profile: PrecisionProfile, host: str, port: int) -> list[str]:
    """Build the CLI command to launch vLLM for a given PrecisionProfile."""
    # Prefer the sibling `vllm` binary in the current venv if present
    venv_vllm = Path(sys.executable).parent / "vllm"
    if venv_vllm.exists():
        cmd = [str(venv_vllm), "serve", profile.model]
    else:
        cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", profile.model]

    cmd.extend(
        [
            "--host",
            host,
            "--port",
            str(port),
            "--dtype",
            profile.dtype,
            "--kv-cache-dtype",
            profile.kv_cache_dtype,
            "--gpu-memory-utilization",
            str(profile.gpu_memory_utilization),
            "--max-model-len",
            str(profile.max_model_len),
            "--max-num-seqs",
            str(profile.max_num_seqs),
            "--served-model-name",
            profile.name,
        ]
    )

    if profile.quantization:
        cmd.extend(["--quantization", profile.quantization])

    venv_cc = Path(sys.executable).parent / "cc"
    has_cc = (
        any(shutil.which(cc) for cc in ("gcc", "clang", "cc"))
        or bool(os.environ.get("CC"))
        or venv_cc.exists()
    )
    if profile.enforce_eager or not has_cc:
        cmd.append("--enforce-eager")

    if profile.enable_auto_tool_choice:
        cmd.append("--enable-auto-tool-choice")
        if profile.tool_call_parser:
            cmd.extend(["--tool-call-parser", profile.tool_call_parser])

    if profile.extra_vllm_args:
        cmd.extend(profile.extra_vllm_args)

    return cmd


class ManagedVllmServer:
    """Async context manager that starts, health-checks, and tears down vLLM."""

    def __init__(
        self,
        profile: PrecisionProfile,
        host: str = "127.0.0.1",
        port: int = 8000,
        startup_timeout_s: float = 240.0,
        log_path: Path | None = None,
        gpu_index: int = 0,
    ) -> None:
        self.profile = profile
        self.host = host
        self.port = port
        self.startup_timeout_s = startup_timeout_s
        self.log_path = log_path
        self.gpu_index = gpu_index
        self.base_url = f"http://{host}:{port}"
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_file = None
        self.startup_time_s: float = 0.0
        self.baseline_vram_mib: float = 0.0
        self.memory_footprint: dict[str, float | int | None] = {
            "model_weights_gib": None,
            "kv_cache_tokens_capacity": None,
            "kv_cache_max_concurrency_est": None,
        }

    async def __aenter__(self) -> ManagedVllmServer:
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.stop()

    async def start(self) -> None:
        if _is_port_in_use(self.host, self.port):
            self.port = _find_free_port(self.host)
            self.base_url = f"http://{self.host}:{self.port}"

        pre_gpu = await sample_gpu_once(time.perf_counter(), gpu_index=self.gpu_index)
        self.baseline_vram_mib = pre_gpu.vram_used_mib if pre_gpu else 0.0

        cmd = build_vllm_command(self.profile, self.host, self.port)
        env = os.environ.copy()
        venv_bin = str(Path(sys.executable).parent)
        env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"
        venv_cc = Path(venv_bin) / "cc"
        if venv_cc.exists() and not any(shutil.which(c) for c in ("gcc", "clang")):
            env.setdefault("CC", str(venv_cc))
        venv_cxx = Path(venv_bin) / "c++"
        if venv_cxx.exists() and not any(shutil.which(c) for c in ("g++", "clang++")):
            env.setdefault("CXX", str(venv_cxx))
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        env.setdefault("VLLM_NO_USAGE_STATS", "1")

        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = self.log_path.open("wb")
            stdout_target = self._log_file
            stderr_target = subprocess.STDOUT
        else:
            stdout_target = subprocess.DEVNULL
            stderr_target = subprocess.DEVNULL

        t0 = time.perf_counter()
        self._proc = subprocess.Popen(
            cmd,
            stdout=stdout_target,
            stderr=stderr_target,
            env=env,
            start_new_session=True,
        )

        deadline = t0 + self.startup_timeout_s
        async with httpx.AsyncClient(timeout=3.0) as client:
            while time.perf_counter() < deadline:
                if self._proc.poll() is not None:
                    tail = self._read_log_tail()
                    raise RuntimeError(
                        f"vLLM process exited prematurely (code={self._proc.returncode}) "
                        f"for profile '{self.profile.name}'.\n--- Log tail ---\n{tail}"
                    )
                try:
                    resp = await client.get(f"{self.base_url}/health")
                    if resp.status_code == 200:
                        models_resp = await client.get(f"{self.base_url}/v1/models")
                        if models_resp.status_code == 200:
                            ids = {m.get("id") for m in models_resp.json().get("data", [])}
                            if self.profile.name in ids:
                                self.startup_time_s = time.perf_counter() - t0
                                if self.log_path is not None and self.log_path.exists():
                                    log_text = self.log_path.read_text(encoding="utf-8", errors="ignore")
                                    self.memory_footprint = parse_vllm_memory_footprint(log_text)
                                return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(1.0)

        tail = self._read_log_tail()
        await self.stop()
        raise TimeoutError(
            f"vLLM server for '{self.profile.name}' did not become healthy within "
            f"{self.startup_timeout_s:.0f}s.\n--- Log tail ---\n{tail}"
        )

    async def stop(self) -> None:
        if self._proc is not None:
            try:
                pgid = os.getpgid(self._proc.pid)
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except OSError:
                self._proc.terminate()

            # Wait up to 15s for graceful shutdown
            for _ in range(30):
                if self._proc.poll() is not None:
                    break
                await asyncio.sleep(0.5)

            if self._proc.poll() is None:
                try:
                    pgid = os.getpgid(self._proc.pid)
                    os.killpg(pgid, signal.SIGKILL)
                except OSError:
                    self._proc.kill()
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            self._proc = None

        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None

        # Wait briefly for CUDA context & VRAM to release before loading next model
        for _ in range(20):
            sample = await sample_gpu_once(time.perf_counter(), gpu_index=self.gpu_index)
            if sample is None or sample.vram_used_mib <= self.baseline_vram_mib + 400.0:
                break
            await asyncio.sleep(0.5)

    def _read_log_tail(self, max_lines: int = 35) -> str:
        if self.log_path is None or not self.log_path.exists():
            return "(no server log captured)"
        try:
            lines = self.log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            return "\n".join(lines[-max_lines:])
        except OSError:
            return "(unable to read server log)"
