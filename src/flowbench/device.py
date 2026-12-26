"""Device selection, AMP context handling, and memory/timing helpers."""

from __future__ import annotations

import logging
import os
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
