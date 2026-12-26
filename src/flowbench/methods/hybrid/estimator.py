"""End-to-end Hybrid DIS + CNN estimator including full DIS prepass timing."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from flowbench.device import amp_autocast_context, count_parameters, sync_device
from flowbench.exceptions import CheckpointMismatchError
from flowbench.io.flow_io import flow_np_to_torch, flow_torch_to_np
from flowbench.io.images import validate_image_pair
from flowbench.methods.base import BaseFlowEstimator, EstimatorMetadata, FlowPrediction
from flowbench.methods.classical.dis import DISEstimator
from flowbench.methods.hybrid.refiner_arch import HybridDISRefiner, HybridRefinerConfig
from flowbench.reproducibility import compute_sha256

logger = logging.getLogger(__name__)


class HybridDISCNNEstimator(BaseFlowEstimator):
    """Unified Hybrid DIS + CNN estimator that transparently profiles DIS + CNN overhead."""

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
        self.dis_preset = str(cfg.get("dis_preset", "MEDIUM")).upper()
        self.checkpoint_filename = cfg.get("checkpoint_filename")
        self.checkpoint_sha256 = cfg.get("checkpoint_sha256")
        self.use_checkpoint_config = bool(cfg.get("use_checkpoint_config", True))
        self.allow_random_init = bool(cfg.get("allow_random_init", False))
        self.trained_on = cfg.get("trained_on")
        self.device = device
        self.precision = precision
        self.weights_root = weights_root

        self.refiner_cfg = HybridRefinerConfig.from_dict(cfg)
        self._dis = DISEstimator(params={"preset": self.dis_preset})
        self._model: HybridDISRefiner | None = None

        self.metadata = EstimatorMetadata(
            name="hybrid_dis_cnn",
            family="hybrid",
            variant=variant or f"dis_{self.dis_preset.lower()}_cnn",
            device=str(device),
            precision=precision,
            padding_multiple=self.refiner_cfg.padding_multiple,
            trained_on=self.trained_on,
            notes=(
                f"DIS={self.dis_preset}, base_ch={self.refiner_cfg.base_channels}, "
                f"depth={self.refiner_cfg.depth}, fb={self.refiner_cfg.use_fb_consistency}, "
                f"gate={self.refiner_cfg.use_confidence_gate}, iters={self.refiner_cfg.num_iterations}"
            ),
        )

    def prepare(self) -> None:
        if self._model is not None:
            return

        ckpt_path_str: str | None = None
        ckpt_sha: str | None = None
        state_dict: dict[str, Any] | None = None

        if self.checkpoint_filename:
            candidate = Path(self.checkpoint_filename)
            if not candidate.is_absolute():
                if self.weights_root is None:
                    raise CheckpointMismatchError(
                        "weights_root required to resolve relative Hybrid DIS+CNN checkpoint."
                    )
                candidate = self.weights_root / candidate
            if not candidate.is_file():
                raise CheckpointMismatchError(f"Hybrid DIS+CNN checkpoint not found: '{candidate}'.")
            ckpt_sha = compute_sha256(candidate)
            if self.checkpoint_sha256 and ckpt_sha.lower() != self.checkpoint_sha256.lower():
                raise CheckpointMismatchError(
                    f"SHA-256 mismatch for '{candidate}': expected {self.checkpoint_sha256}, got {ckpt_sha}."
                )
            payload = torch.load(candidate, map_location="cpu", weights_only=False)
            if isinstance(payload, dict):
                if self.use_checkpoint_config and isinstance(payload.get("config"), dict):
                    ckpt_model_cfg = payload["config"].get("model")
                    if isinstance(ckpt_model_cfg, dict):
                        self.refiner_cfg = HybridRefinerConfig.from_dict(ckpt_model_cfg)
                        if "dis_preset" in ckpt_model_cfg:
                            self.dis_preset = str(ckpt_model_cfg["dis_preset"]).upper()
                            self._dis = DISEstimator(params={"preset": self.dis_preset})
                        logger.info(
                            "Synced HybridDISRefiner architecture from checkpoint config (DIS=%s, base_ch=%d, depth=%d, fb=%s, gate=%s, iters=%d).",
                            self.dis_preset,
                            self.refiner_cfg.base_channels,
                            self.refiner_cfg.depth,
                            self.refiner_cfg.use_fb_consistency,
                            self.refiner_cfg.use_confidence_gate,
                            self.refiner_cfg.num_iterations,
                        )
                state_dict = payload.get("model_state_dict", payload)
            else:
                state_dict = payload
            ckpt_path_str = str(candidate)
        elif not self.allow_random_init:
            raise CheckpointMismatchError(
                "Hybrid DIS+CNN checkpoint_filename is not set. Train on Colab T4 first or set "
                "allow_random_init=true strictly for smoke testing."
            )
        else:
            logger.warning(
                "HybridDISCNNEstimator running with zero-init / untrained weights (test mode only)."
            )

        self._dis.prepare()
        model = HybridDISRefiner(self.refiner_cfg)
        if state_dict is not None:
            model.load_state_dict(state_dict, strict=True)

        model.eval().to(self.device)
        self._model = model
        total_p, train_p = count_parameters(model)
        self.metadata = EstimatorMetadata(
            **{
                **self.metadata.__dict__,
                "total_params": total_p,
                "trainable_params": train_p,
                "padding_multiple": self.refiner_cfg.padding_multiple,
                "checkpoint_path": ckpt_path_str,
                "checkpoint_sha256": ckpt_sha,
                "notes": (
                    f"DIS={self.dis_preset}, base_ch={self.refiner_cfg.base_channels}, "
                    f"depth={self.refiner_cfg.depth}, fb={self.refiner_cfg.use_fb_consistency}, "
                    f"gate={self.refiner_cfg.use_confidence_gate}, iters={self.refiner_cfg.num_iterations}"
                ),
            }
        )

    def predict(self, img1_rgb: np.ndarray, img2_rgb: np.ndarray) -> FlowPrediction:
        validate_image_pair(img1_rgb, img2_rgb)
        self.prepare()
        assert self._model is not None

        t_e2e_start = time.perf_counter()

        # 1. Classical DIS forward pass (+ optional backward pass for FB cues)
        dis_fwd_pred = self._dis.predict(img1_rgb, img2_rgb)
        dis_bwd_ms = 0.0
        dis_bwd_t: torch.Tensor | None = None
        if self.refiner_cfg.use_fb_consistency:
            dis_bwd_pred = self._dis.predict(img2_rgb, img1_rgb)
            dis_bwd_ms = dis_bwd_pred.end_to_end_ms
            dis_bwd_t = flow_np_to_torch(dis_bwd_pred.flow, device=self.device)

        # 2. Prepare normalized tensors
        i1 = (
            torch.from_numpy(np.ascontiguousarray(img1_rgb.transpose(2, 0, 1)))
            .float()
            .unsqueeze(0)
            / 255.0
        ).to(self.device, non_blocking=(self.device.type == "cuda"))
        i2 = (
            torch.from_numpy(np.ascontiguousarray(img2_rgb.transpose(2, 0, 1)))
            .float()
            .unsqueeze(0)
            / 255.0
        ).to(self.device, non_blocking=(self.device.type == "cuda"))
        dis_fwd_t = flow_np_to_torch(dis_fwd_pred.flow, device=self.device)
        sync_device(self.device)

        # 3. CNN refinement forward pass
        with torch.inference_mode(), amp_autocast_context(self.device, self.precision):
            if self.device.type == "cuda":
                ev_start = torch.cuda.Event(enable_timing=True)
                ev_end = torch.cuda.Event(enable_timing=True)
                ev_start.record()
                out = self._model(i1, i2, dis_fwd_t, dis_bwd_t)
                ev_end.record()
                sync_device(self.device)
                cnn_ms = float(ev_start.elapsed_time(ev_end))
            else:
                t_cnn = time.perf_counter()
                out = self._model(i1, i2, dis_fwd_t, dis_bwd_t)
                cnn_ms = (time.perf_counter() - t_cnn) * 1000.0

        flow_np = flow_torch_to_np(out.flow.float())
        conf_np = (
            out.confidence_gate[0, 0].detach().cpu().float().numpy()
            if out.confidence_gate is not None
            else None
        )
        unc_np = (
            torch.exp(0.5 * out.log_var[0, 0].float()).detach().cpu().numpy()
            if out.log_var is not None
            else None
        )
        e2e_ms = (time.perf_counter() - t_e2e_start) * 1000.0
        core_total_ms = dis_fwd_pred.core_time_ms + (dis_bwd_ms if self.refiner_cfg.use_fb_consistency else 0.0) + cnn_ms

        return FlowPrediction(
            flow=flow_np,
            core_time_ms=core_total_ms,
            end_to_end_ms=e2e_ms,
            confidence=conf_np,
            uncertainty=unc_np,
            aux={
                "dis_fwd_ms": dis_fwd_pred.end_to_end_ms,
                "dis_bwd_ms": dis_bwd_ms,
                "cnn_core_ms": cnn_ms,
            },
        )
