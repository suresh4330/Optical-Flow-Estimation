"""Configuration loading, validation, and external path resolution."""

from __future__ import annotations

import logging
import os
import warnings
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from flowbench.exceptions import ConfigValidationError

logger = logging.getLogger(__name__)


class PathsConfig(BaseModel):
    """Resolved external directories kept separate from source code."""

    model_config = ConfigDict(extra="forbid")

    data_root: Path
    weights_root: Path
    cache_root: Path
    results_root: Path


class BaseConfig(BaseModel):
    """Top-level experiment defaults validated from YAML."""

    model_config = ConfigDict(extra="forbid")

    seed: int = Field(default=42, ge=0)
    deterministic: bool = True
    device: Literal["auto", "cpu", "cuda"] = "auto"
    allow_cpu_fallback: bool = True
    precision: Literal["fp32", "fp16"] = "fp32"
    num_threads: int | None = Field(default=None, ge=1)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two dictionaries without mutating either input."""
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file into a dictionary with strict type checks."""
    yaml_path = Path(path)
    if not yaml_path.is_file():
        raise ConfigValidationError(f"YAML configuration file not found: {yaml_path}")
    try:
        with yaml_path.open("r", encoding="utf-8") as handle:
            content = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ConfigValidationError(f"Failed to parse YAML '{yaml_path}': {exc}") from exc

    if content is None:
        return {}
    if not isinstance(content, dict):
        raise ConfigValidationError(
            f"Expected mapping at root of YAML '{yaml_path}', got {type(content).__name__}."
        )
    return content


def _load_dotenv_file(dotenv_path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE .env file without external dependencies."""
    values: dict[str, str] = {}
    if not dotenv_path.is_file():
        return values
    with dotenv_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                values[key] = val
    return values


def _is_google_colab() -> bool:
    """Detect whether execution is running inside Google Colab."""
    return "COLAB_RELEASE_TAG" in os.environ or Path("/content").is_dir()


def _default_external_base() -> Path:
    """Return a platform-appropriate external root outside source control and OneDrive."""
    if _is_google_colab():
        drive_root = Path("/content/drive/MyDrive/optical_flow")
        if Path("/content/drive/MyDrive").is_dir():
            return drive_root
        return Path("/content/optical_flow")
    if os.name == "nt":
        return Path("C:/ml_data/optical_flow")
    return Path.home() / "ml_data" / "optical_flow"


def resolve_paths(
    project_root: str | Path | None = None,
    *,
    data_root: str | Path | None = None,
    weights_root: str | Path | None = None,
    cache_root: str | Path | None = None,
    results_root: str | Path | None = None,
    local_override_path: str | Path | None = None,
    warn_onedrive: bool = True,
) -> PathsConfig:
    """Resolve data/weights/cache/results directories with deterministic precedence.

    Precedence (highest to lowest):
      1. Explicit function / CLI arguments
      2. Process environment variables (`FLOW_DATA_DIR`, etc.)
      3. `.env` file in `project_root`
      4. `configs/local.yaml` (or `local_override_path`)
      5. Safe external defaults outside source repo & OneDrive
    """
    root = Path(project_root) if project_root is not None else Path.cwd()
    dotenv_vars = _load_dotenv_file(root / ".env")

    local_cfg_path = (
        Path(local_override_path)
        if local_override_path is not None
        else root / "configs" / "local.yaml"
    )
    local_paths: dict[str, Any] = {}
    if local_cfg_path.is_file():
        loaded = load_yaml(local_cfg_path)
        local_paths = loaded.get("paths", loaded) if isinstance(loaded.get("paths"), dict) else {}

    ext_base = _default_external_base()

    def _pick(
        explicit: str | Path | None,
        env_key: str,
        yaml_key: str,
        default: Path,
    ) -> Path:
        if explicit is not None:
            return Path(explicit).expanduser().resolve()
        if os.environ.get(env_key):
            return Path(os.environ[env_key]).expanduser().resolve()
        if dotenv_vars.get(env_key):
            return Path(dotenv_vars[env_key]).expanduser().resolve()
        if local_paths.get(yaml_key):
            return Path(str(local_paths[yaml_key])).expanduser().resolve()
        return default.expanduser().resolve()

    resolved = PathsConfig(
        data_root=_pick(data_root, "FLOW_DATA_DIR", "data_root", ext_base / "datasets"),
        weights_root=_pick(weights_root, "FLOW_WEIGHTS_DIR", "weights_root", ext_base / "weights"),
        cache_root=_pick(cache_root, "FLOW_CACHE_DIR", "cache_root", ext_base / "cache"),
        results_root=_pick(results_root, "FLOW_RESULTS_DIR", "results_root", root / "results"),
    )

    if warn_onedrive:
        for label, path in (
            ("data_root", resolved.data_root),
            ("weights_root", resolved.weights_root),
            ("cache_root", resolved.cache_root),
        ):
            if "onedrive" in str(path).lower():
                warnings.warn(
                    f"{label} resolves inside OneDrive ({path}). Move large datasets/weights "
                    "outside OneDrive using FLOW_DATA_DIR / FLOW_WEIGHTS_DIR / FLOW_CACHE_DIR.",
                    UserWarning,
                    stacklevel=2,
                )
    return resolved


def load_base_config(path: str | Path = "configs/base.yaml") -> BaseConfig:
    """Load and validate base experiment configuration."""
    raw = load_yaml(path)
    raw.pop("paths", None)
    try:
        return BaseConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigValidationError(f"Invalid base configuration '{path}': {exc}") from exc


def load_method_config(
    config_path: str | Path,
    variant: str | None = None,
) -> dict[str, Any]:
    """Load a method YAML config and optionally merge a named variant into `params`."""
    raw = load_yaml(config_path)
    if "name" not in raw or "family" not in raw:
        raise ConfigValidationError(
            f"Method config '{config_path}' must define 'name' and 'family'."
        )
    params = dict(raw.get("params") or {})
    if variant is not None:
        variants = raw.get("variants") or {}
        if variant not in variants:
            available = ", ".join(sorted(variants.keys())) or "<none>"
            raise ConfigValidationError(
                f"Unknown variant '{variant}' in '{config_path}'. Available: {available}."
            )
        params = deep_merge(params, dict(variants[variant]))
    return {
        "name": raw["name"],
        "family": raw["family"],
        "variant": variant,
        "params": params,
    }


def configure_logging(level: str = "INFO") -> None:
    """Configure concise structured logging for CLI scripts."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
