"""Device selection, AMP context handling, and memory/timing helpers."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import psutil
import torch
from torch import nn

from flowbench.exceptions import DeviceUnavailableError

logger = logging.getLogger(__name__)


def resolve_device(
    requested: str = "auto",
    *,
    allow_cpu_fallback: bool = True,
) -> torch.device:
    """Resolve `auto` | `cpu` | `cuda[:idx]` into a validated `torch.device`."""
    req = requested.strip().lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req == "cpu":
        return torch.device("cpu")
    if req.startswith("cuda"):
        if torch.cuda.is_available():
            dev = torch.device(req)
            if dev.index is not None and dev.index >= torch.cuda.device_count():
                raise DeviceUnavailableError(
                    f"CUDA device index {dev.index} unavailable "
                    f"(found {torch.cuda.device_count()} GPU(s))."
                )
            return dev
        if allow_cpu_fallback:
            logger.warning("CUDA requested (%s) but unavailable; falling back to CPU.", req)
            return torch.device("cpu")
        raise DeviceUnavailableError(
            f"CUDA requested ('{req}'), but torch.cuda.is_available() is False."
        )
    raise DeviceUnavailableError(f"Unrecognized device specifier: '{requested}'.")


def amp_autocast_context(
    device: torch.device,
    precision: str = "fp32",
) -> AbstractContextManager[Any]:
    """Return an autocast context tuned for T4 FP16 when CUDA + fp16 is requested."""
    prec = precision.lower()
    if prec == "fp16" and device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    if prec == "fp16" and device.type != "cuda":
        logger.debug("Ignoring fp16 AMP request on CPU device; running fp32.")
    return nullcontext()


def sync_device(device: torch.device) -> None:
    """Synchronize CUDA streams when timing GPU kernels."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def reset_cuda_peak_memory(device: torch.device) -> None:
    """Reset CUDA peak allocation counter prior to profiling."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def get_cuda_peak_memory_mb(device: torch.device) -> float | None:
    """Return peak allocated CUDA memory in MiB, or None on CPU."""
    if device.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
    return None


def get_process_rss_mb() -> float:
    """Return current process resident set size (RSS) in MiB."""
    proc = psutil.Process(os.getpid())
    return float(proc.memory_info().rss / (1024.0 * 1024.0))


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return `(total_params, trainable_params)` for a PyTorch module."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def diagnose_cuda_environment() -> dict[str, Any]:
    """Probe PyTorch CUDA, env vars, and `nvidia-smi` to classify GPU availability/failures."""
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    torch_version = getattr(torch, "__version__", "unknown")
    torch_cuda_version = torch.version.cuda
    cuda_avail = bool(torch.cuda.is_available())
    device_count = 0
    gpu_name: str | None = None
    gpu_vram_gb: float | None = None
    cuda_init_error: str | None = None

    if cuda_avail:
        try:
            device_count = int(torch.cuda.device_count())
            if device_count > 0:
                props = torch.cuda.get_device_properties(0)
                gpu_name = str(props.name)
                gpu_vram_gb = round(props.total_memory / 1e9, 2)
        except Exception as exc:
            cuda_init_error = f"{type(exc).__name__}: {exc}"
    elif torch_cuda_version is not None:
        try:
            torch.cuda.init()
        except Exception as exc:
            cuda_init_error = f"{type(exc).__name__}: {exc}"

    nvidia_smi_path = shutil.which("nvidia-smi")
    nvidia_smi_ok = False
    nvidia_smi_output: str | None = None
    if nvidia_smi_path:
        try:
            proc = subprocess.run(
                [
                    nvidia_smi_path,
                    "--query-gpu=name,memory.total,driver_version",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            nvidia_smi_ok = proc.returncode == 0 and bool(proc.stdout.strip())
            out = (proc.stdout or proc.stderr or "").strip()
            nvidia_smi_output = out[:500] if out else None
        except (OSError, subprocess.SubprocessError) as exc:
            nvidia_smi_output = f"{type(exc).__name__}: {exc}"

    if cuda_avail and device_count > 0:
        diagnosis = "cuda_ready"
        recovery = "None — CUDA GPU is active and ready."
    elif torch_cuda_version is None:
        diagnosis = "cpu_only_pytorch_build"
        recovery = (
            "The active Python interpreter has a CPU-only PyTorch wheel (torch.version.cuda is None). "
            "On Colab, use the preinstalled CUDA runtime (do not pip-install CPU torch)."
        )
    elif cuda_visible is not None and cuda_visible.strip().lower() in ("", "-1", "none", "void"):
        diagnosis = "cuda_visible_devices_masked"
        recovery = (
            f"CUDA_VISIBLE_DEVICES={cuda_visible!r} is masking GPU devices. "
            "Unset CUDA_VISIBLE_DEVICES (or set it to '0') and restart the runtime."
        )
    elif not nvidia_smi_ok:
        diagnosis = "no_gpu_attached_or_runtime_not_reconnected"
        recovery = (
            "No active NVIDIA GPU is visible to this kernel (nvidia-smi unavailable or failed). "
            "Even if Colab UI shows 'T4 GPU selected', reconnect/restart the session "
            "(Runtime -> Disconnect and delete runtime, then Runtime -> Change runtime type -> T4 GPU -> Connect) "
            "and confirm Colab assigned a T4 GPU (not CPU quota fallback)."
        )
    else:
        diagnosis = "cuda_driver_or_init_error"
        recovery = (
            "nvidia-smi sees a GPU, but PyTorch CUDA failed to initialize. "
            "Restart the Colab runtime and verify PyTorch CUDA version compatibility with the driver."
        )

    return {
        "diagnosis": diagnosis,
        "cuda_available": cuda_avail,
        "device_count": device_count,
        "gpu_name": gpu_name,
        "gpu_total_vram_gb": gpu_vram_gb,
        "python_executable": sys.executable,
        "torch_version": torch_version,
        "torch_cuda_version": torch_cuda_version,
        "cuda_visible_devices": cuda_visible,
        "cuda_init_error": cuda_init_error,
        "nvidia_smi_found": bool(nvidia_smi_path),
        "nvidia_smi_ok": nvidia_smi_ok,
        "nvidia_smi_output": nvidia_smi_output,
        "recovery": recovery,
    }


def format_cuda_diagnosis(diag: dict[str, Any]) -> str:
    """Format a concise, actionable human-readable CUDA diagnostic summary."""
    return (
        f"diagnosis={diag['diagnosis']} | "
        f"python={diag['python_executable']} | "
        f"torch={diag['torch_version']} (cuda={diag['torch_cuda_version']}) | "
        f"CUDA_VISIBLE_DEVICES={diag['cuda_visible_devices']!r} | "
        f"nvidia_smi_ok={diag['nvidia_smi_ok']} ({diag['nvidia_smi_output'] or 'none'}) | "
        f"cuda_init_error={diag['cuda_init_error'] or 'none'} | "
        f"Recovery: {diag['recovery']}"
    )
