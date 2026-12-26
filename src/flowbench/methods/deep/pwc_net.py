"""Pure-PyTorch PWC-Net estimator wrapper with strict checkpoint loading."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from flowbench.device import amp_autocast_context, count_parameters, sync_device
from flowbench.exceptions import CheckpointMismatchError
from flowbench.io.flow_io import flow_torch_to_np
from flowbench.io.images import validate_image_pair
from flowbench.methods.base import BaseFlowEstimator, EstimatorMetadata, FlowPrediction
from flowbench.methods.deep.pwc_net_arch import PWCNet
from flowbench.methods.deep.weights import resolve_and_verify_weights
from flowbench.ops.geometry import pad_to_multiple, unpad_tensor

logger = logging.getLogger(__name__)


def _remap_pwc_state_dict(raw_state: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Normalize known `sniklaus/pytorch-pwc` checkpoint key prefixes (`module.`)."""
    if "state_dict" in raw_state and isinstance(raw_state["state_dict"], dict):
        raw_state = raw_state["state_dict"]
    remapped: dict[str, torch.Tensor] = {}
    for key, value in raw_state.items():
        clean_key = key.replace("module.", "") if key.startswith("module.") else key
        remapped[clean_key] = value
    return remapped


class PWCNetEstimator(BaseFlowEstimator):
    """PWC-Net estimator using canonical RGB->BGR conversion and strict weight verification."""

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
        self.padding_multiple = int(cfg.get("padding_multiple", 64))
        self.max_displacement = int(cfg.get("max_displacement", 4))
        self.output_flow_scale = float(cfg.get("output_flow_scale", 20.0))
        self.weights_filename = cfg.get("weights_filename")
        self.weights_sha256 = cfg.get("weights_sha256")
        self.weights_url = cfg.get("weights_url")
        self.allow_download = bool(cfg.get("allow_download", False))
        self.allow_random_init = bool(cfg.get("allow_random_init", False))
        self.trained_on = cfg.get("trained_on")
        self.device = device
        self.precision = precision
        self.weights_root = weights_root
        self._model: PWCNet | None = None

        self.metadata = EstimatorMetadata(
            name="pwc_net",
            family="deep",
            variant=variant or "pytorch_pwc_compat",
            device=str(device),
            precision=precision,
            padding_multiple=self.padding_multiple,
            trained_on=self.trained_on,
            notes="Pure-PyTorch local cost volume (no CuPy); expects BGR [0, 1] normalized input.",
        )

    def prepare(self) -> None:
        if self._model is not None:
            return
        model = PWCNet(
            max_displacement=self.max_displacement,
            output_flow_scale=self.output_flow_scale,
        )

        ckpt_path_str: str | None = None
        ckpt_sha: str | None = None
        if self.allow_random_init and not self.weights_filename:
            logger.warning("PWC-Net initialized with RANDOM weights (smoke/architecture test only).")
        elif self.weights_filename:
            if self.weights_root is None and not Path(self.weights_filename).is_absolute():
                if not self.allow_random_init:
                    raise CheckpointMismatchError(
                        "weights_root is required to resolve relative PWC-Net weights filename."
                    )
            else:
                candidate = Path(self.weights_filename)
                if not candidate.is_absolute():
                    assert self.weights_root is not None
                    candidate = self.weights_root / candidate

                if candidate.is_file() or self.allow_download:
                    resolved_path, ckpt_sha = resolve_and_verify_weights(
                        candidate,
                        expected_sha256=self.weights_sha256,
                        download_url=self.weights_url,
                        allow_download=self.allow_download,
                    )
                    raw = torch.load(resolved_path, map_location="cpu", weights_only=True)
                    mapped = _remap_pwc_state_dict(raw)
                    expected_keys = set(model.state_dict().keys())
                    got_keys = set(mapped.keys())
                    missing = sorted(expected_keys - got_keys)
                    unexpected = sorted(got_keys - expected_keys)
                    if missing or unexpected:
                        raise CheckpointMismatchError(
                            f"PWC-Net checkpoint key mismatch at '{resolved_path}': "
                            f"missing={len(missing)} (sample: {missing[:5]}), "
                            f"unexpected={len(unexpected)} (sample: {unexpected[:5]})."
                        )
                    model.load_state_dict(mapped, strict=True)
                    ckpt_path_str = str(resolved_path)
                elif not self.allow_random_init:
                    raise CheckpointMismatchError(
                        f"PWC-Net checkpoint not found at '{candidate}'. "
                        "Place weights externally in FLOW_WEIGHTS_DIR or set allow_download=true."
                    )
                else:
                    logger.warning(
                        "PWC-Net checkpoint '%s' missing; using random init for test only.", candidate
                    )
        elif not self.allow_random_init:
            raise CheckpointMismatchError(
                "No PWC-Net weights configured and allow_random_init=false."
            )

        model.eval().to(self.device)
        self._model = model
        total_p, train_p = count_parameters(model)
        self.metadata = EstimatorMetadata(
            **{
                **self.metadata.__dict__,
                "total_params": total_p,
                "trainable_params": train_p,
                "checkpoint_path": ckpt_path_str,
                "checkpoint_sha256": ckpt_sha,
            }
        )

    def _preprocess_bgr(
        self, img1_rgb: np.ndarray, img2_rgb: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Caffe-ported PWC-Net expects BGR channel order in [0, 1].
        bgr1 = np.ascontiguousarray(img1_rgb[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0
        bgr2 = np.ascontiguousarray(img2_rgb[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0
        return torch.from_numpy(bgr1).unsqueeze(0), torch.from_numpy(bgr2).unsqueeze(0)

    def predict(self, img1_rgb: np.ndarray, img2_rgb: np.ndarray) -> FlowPrediction:
        validate_image_pair(img1_rgb, img2_rgb)
        self.prepare()
        assert self._model is not None

        t_e2e_start = time.perf_counter()
        t1_cpu, t2_cpu = self._preprocess_bgr(img1_rgb, img2_rgb)
        t1_pad, pad_spec = pad_to_multiple(t1_cpu, self.padding_multiple, mode="replicate")
        t2_pad, _ = pad_to_multiple(t2_cpu, self.padding_multiple, mode="replicate")

        t1 = t1_pad.to(self.device, non_blocking=(self.device.type == "cuda"))
        t2 = t2_pad.to(self.device, non_blocking=(self.device.type == "cuda"))
        sync_device(self.device)

        with torch.inference_mode(), amp_autocast_context(self.device, self.precision):
            if self.device.type == "cuda":
                ev_start = torch.cuda.Event(enable_timing=True)
                ev_end = torch.cuda.Event(enable_timing=True)
                ev_start.record()
                flow_pad = self._model(t1, t2)
                ev_end.record()
                sync_device(self.device)
                core_ms = float(ev_start.elapsed_time(ev_end))
            else:
                t_core_start = time.perf_counter()
                flow_pad = self._model(t1, t2)
                core_ms = (time.perf_counter() - t_core_start) * 1000.0

        flow_unpad = unpad_tensor(flow_pad.float(), pad_spec)
        flow_np = flow_torch_to_np(flow_unpad)
        e2e_ms = (time.perf_counter() - t_e2e_start) * 1000.0
        return FlowPrediction(flow=flow_np, core_time_ms=core_ms, end_to_end_ms=e2e_ms)
