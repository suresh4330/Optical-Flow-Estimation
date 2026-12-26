"""Torchvision RAFT optical flow estimator wrapper (zero-shot & in-domain tagged)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import optical_flow as tv_of

from flowbench.device import amp_autocast_context, count_parameters, sync_device
from flowbench.exceptions import CheckpointMismatchError, ConfigValidationError
from flowbench.io.flow_io import flow_torch_to_np
from flowbench.io.images import validate_image_pair
from flowbench.methods.base import BaseFlowEstimator, EstimatorMetadata, FlowPrediction
from flowbench.ops.geometry import pad_to_multiple, unpad_tensor
from flowbench.reproducibility import compute_sha256


def _weights_training_domain(variant: str, weights_name: str | None) -> str | None:
    if not weights_name or weights_name.lower() == "none":
        return None
    upper = weights_name.upper()
    if upper in ("C_T_V2", "C_T_V1"):
        return "FlyingChairs + FlyingThings3D (zero-shot on Sintel/KITTI)"
    if upper in ("DEFAULT", "C_T_SKHT_V2", "C_T_SKHT_V1", "C_T_SKHT_K_V2", "C_T_SKHT_K_V1"):
        return "FlyingChairs + FlyingThings3D + Sintel + KITTI + HD1K (in-domain on Sintel/KITTI)"
    return f"torchvision {variant}:{weights_name}"


class RAFTEstimator(BaseFlowEstimator):
    """Unified wrapper around torchvision `raft_large` and `raft_small`."""

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        *,
        device: torch.device,
        precision: str = "fp32",
        variant: str | None = None,
        weights_root: Path | None = None,
    ) -> None:
        cfg = dict(params or {})
        self.model_variant = str(cfg.get("variant", "raft_large")).lower()
        if self.model_variant not in ("raft_large", "raft_small"):
            raise ConfigValidationError(
                f"Unsupported RAFT variant '{self.model_variant}'. Expected 'raft_large' or 'raft_small'."
            )
        self.weights_name = cfg.get("weights_name", "C_T_V2")
        self.num_flow_updates = int(cfg.get("num_flow_updates", 20))
        self.padding_multiple = int(cfg.get("padding_multiple", 8))
        self.allow_download = bool(cfg.get("allow_download", False))
        self.device = device
        self.precision = precision
        self.weights_root = weights_root
        self._model: torch.nn.Module | None = None
        self._transforms: Any = None

        self.metadata = EstimatorMetadata(
            name="raft",
            family="deep",
            variant=variant or f"{self.model_variant}_{self.weights_name}",
            device=str(device),
            precision=precision,
            padding_multiple=self.padding_multiple,
            trained_on=_weights_training_domain(self.model_variant, self.weights_name),
            notes=f"variant={self.model_variant}, weights={self.weights_name}, updates={self.num_flow_updates}",
        )

    def _resolve_weights_enum(self) -> Any:
        if self.weights_name is None or str(self.weights_name).lower() == "none":
            return None
        enum_cls = (
            tv_of.Raft_Large_Weights if self.model_variant == "raft_large" else tv_of.Raft_Small_Weights
        )
        key = str(self.weights_name).upper()
        if not hasattr(enum_cls, key):
            available = [k for k in dir(enum_cls) if k.isupper()]
            raise ConfigValidationError(
                f"Unknown torchvision weights '{self.weights_name}' for {self.model_variant}. "
                f"Available: {', '.join(available)}."
            )
        return getattr(enum_cls, key)

    def prepare(self) -> None:
        if self._model is not None:
            return
        if self.weights_root is not None:
            hub_root = self.weights_root / "torch_hub"
            hub_root.mkdir(parents=True, exist_ok=True)
            os.environ["TORCH_HOME"] = str(hub_root)
            torch.hub.set_dir(str(hub_root))

        weights_enum = self._resolve_weights_enum()
        cached_path: Path | None = None
        if weights_enum is not None:
            hub_dir = Path(torch.hub.get_dir()) / "checkpoints"
            expected_file = Path(weights_enum.url).name
            cached_path = hub_dir / expected_file
            if not self.allow_download and not cached_path.is_file():
                raise CheckpointMismatchError(
                    f"RAFT weights '{expected_file}' not cached at '{cached_path}'. "
                    "Enable allow_download=true on Colab or pre-populate TORCH_HOME/checkpoints."
                )

        builder = tv_of.raft_large if self.model_variant == "raft_large" else tv_of.raft_small
        model = builder(weights=weights_enum, progress=True)
        model.eval().to(self.device)
        self._model = model
        self._transforms = weights_enum.transforms() if weights_enum is not None else None

        ckpt_sha = compute_sha256(cached_path) if (cached_path is not None and cached_path.is_file()) else None
        total_p, train_p = count_parameters(model)
        self.metadata = EstimatorMetadata(
            **{
                **self.metadata.__dict__,
                "total_params": total_p,
                "trainable_params": train_p,
                "checkpoint_path": str(cached_path) if (cached_path is not None and cached_path.is_file()) else None,
                "checkpoint_sha256": ckpt_sha,
            }
        )

    def _preprocess(
        self, img1_rgb: np.ndarray, img2_rgb: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t1 = torch.from_numpy(np.ascontiguousarray(img1_rgb.transpose(2, 0, 1)))
        t2 = torch.from_numpy(np.ascontiguousarray(img2_rgb.transpose(2, 0, 1)))
        if self._transforms is not None:
            t1, t2 = self._transforms(t1, t2)
        else:
            t1 = t1.float() / 127.5 - 1.0
            t2 = t2.float() / 127.5 - 1.0
        return t1.unsqueeze(0), t2.unsqueeze(0)

    def predict(self, img1_rgb: np.ndarray, img2_rgb: np.ndarray) -> FlowPrediction:
        validate_image_pair(img1_rgb, img2_rgb)
        self.prepare()
        assert self._model is not None

        t_e2e_start = time.perf_counter()
        t1_cpu, t2_cpu = self._preprocess(img1_rgb, img2_rgb)
        t1_pad, pad_spec = pad_to_multiple(t1_cpu, self.padding_multiple, mode="replicate")
        t2_pad, _ = pad_to_multiple(t2_cpu, self.padding_multiple, mode="replicate")
        # Torchvision RAFT correlation pyramid requires H, W >= 128 (8 * 16).
        min_dim = 128
        extra_h = max(0, min_dim - t1_pad.shape[2])
        extra_w = max(0, min_dim - t1_pad.shape[3])
        if extra_h > 0 or extra_w > 0:
            t1_pad = F.pad(t1_pad, (0, extra_w, 0, extra_h), mode="replicate")
            t2_pad = F.pad(t2_pad, (0, extra_w, 0, extra_h), mode="replicate")

        t1 = t1_pad.to(self.device, non_blocking=(self.device.type == "cuda"))
        t2 = t2_pad.to(self.device, non_blocking=(self.device.type == "cuda"))
        sync_device(self.device)

        with torch.inference_mode(), amp_autocast_context(self.device, self.precision):
            if self.device.type == "cuda":
                ev_start = torch.cuda.Event(enable_timing=True)
                ev_end = torch.cuda.Event(enable_timing=True)
                ev_start.record()
                preds = self._model(t1, t2, num_flow_updates=self.num_flow_updates)
                ev_end.record()
                sync_device(self.device)
                core_ms = float(ev_start.elapsed_time(ev_end))
            else:
                t_core_start = time.perf_counter()
                preds = self._model(t1, t2, num_flow_updates=self.num_flow_updates)
                core_ms = (time.perf_counter() - t_core_start) * 1000.0

        flow_final = unpad_tensor(preds[-1].float(), pad_spec)
        flow_np = flow_torch_to_np(flow_final)
        e2e_ms = (time.perf_counter() - t_e2e_start) * 1000.0
        return FlowPrediction(flow=flow_np, core_time_ms=core_ms, end_to_end_ms=e2e_ms)
