"""Reproducibility controls, checksums, and experiment manifest recording."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil

try:
    import torch
except ImportError:  # pragma: no cover - optional fallback for light environments
    torch = None  # type: ignore[assignment]


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                # Some CUDA ops/versions restrict strict determinism.
                pass
        else:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True


def make_worker_init_fn(base_seed: int) -> Callable[[int], None]:
    """Build a DataLoader worker_init_fn that gives each worker a deterministic seed."""

    def _init_worker(worker_id: int) -> None:
        worker_seed = (base_seed + worker_id) % (2**32)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        if torch is not None:
            torch.manual_seed(worker_seed)

    return _init_worker


def make_torch_generator(seed: int) -> Any:
    """Create a seeded PyTorch CPU Generator for deterministic DataLoader shuffling."""
    if torch is None:
        return None
    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


def compute_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def get_git_info(project_root: str | Path) -> dict[str, Any]:
    """Inspect git state ONLY when `project_root` itself owns a `.git` directory."""
    root = Path(project_root).resolve()
    if not (root / ".git").exists():
        return {"is_git_repo": False, "commit": None, "branch": None, "dirty": None}

    def _git(*args: str) -> str | None:
        try:
            proc = subprocess.run(
                ["git", "-C", str(root), *args],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0:
                return proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
        return None

    commit = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    status = _git("status", "--porcelain")
    return {
        "is_git_repo": True,
        "commit": commit,
        "branch": branch,
        "dirty": bool(status) if status is not None else None,
    }


def collect_environment_info() -> dict[str, Any]:
    """Capture software versions and hardware specs for benchmark provenance."""
    packages: dict[str, str | None] = {}
    for mod_name in ("numpy", "pandas", "matplotlib", "cv2", "scipy", "PIL", "torch", "torchvision"):
        try:
            mod = __import__(mod_name)
            packages[mod_name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            packages[mod_name] = None

    mem = psutil.virtual_memory()
    hardware: dict[str, Any] = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "ram_total_gb": round(mem.total / 1e9, 2),
        "ram_available_gb": round(mem.available / 1e9, 2),
        "cuda_available": False,
        "cuda_version": None,
        "gpu_name": None,
        "gpu_total_vram_gb": None,
        "torch_num_threads": None,
    }
    if torch is not None:
        hardware["torch_num_threads"] = torch.get_num_threads()
        hardware["cuda_available"] = bool(torch.cuda.is_available())
        hardware["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            hardware["gpu_name"] = props.name
            hardware["gpu_total_vram_gb"] = round(props.total_memory / 1e9, 2)

    return {
        "python_version": sys.version,
        "packages": packages,
        "hardware": hardware,
    }


def build_run_manifest(
    *,
    run_id: str,
    project_root: str | Path,
    config: dict[str, Any],
    seed: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a JSON-serializable reproducibility manifest."""
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "git": get_git_info(project_root),
        "environment": collect_environment_info(),
        "config": config,
    }
    if extra:
        manifest["extra"] = extra
    return manifest


def save_run_manifest(manifest: dict[str, Any], output_path: str | Path) -> Path:
    """Persist run manifest JSON safely, converting Path objects to strings."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, default=str)
    return target
