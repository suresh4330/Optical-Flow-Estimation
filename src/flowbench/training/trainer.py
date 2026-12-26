"""Reproducible FP16 AMP trainer for Hybrid DIS + CNN optical flow refinement."""

from __future__ import annotations

import json
import logging
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from flowbench.config import PathsConfig, load_yaml
from flowbench.data.base import BaseFlowDataset, build_dataset
from flowbench.data.transforms import FlowTrainTransform, PairedTransformConfig
from flowbench.device import (
    amp_autocast_context,
    count_parameters,
    get_cuda_peak_memory_mb,
    reset_cuda_peak_memory,
    resolve_device,
)
from flowbench.io.cache import load_cached_flow
from flowbench.methods.classical.dis import DISEstimator
from flowbench.methods.hybrid.losses import HybridFlowLoss, HybridLossConfig
from flowbench.methods.hybrid.refiner_arch import HybridDISRefiner, HybridRefinerConfig
from flowbench.reproducibility import (
    build_run_manifest,
    make_torch_generator,
    make_worker_init_fn,
    save_run_manifest,
    set_seed,
)
from flowbench.training.callbacks import CSVMetricLogger, EarlyStopping

logger = logging.getLogger(__name__)


class HybridTrainingDataset(Dataset[dict[str, torch.Tensor]]):
    """PyTorch Dataset pairing raw frames, GT flow, and cached (or live) DIS flow."""

    def __init__(
        self,
        base_dataset: BaseFlowDataset,
        *,
        dis_preset: str = "MEDIUM",
        use_fb_consistency: bool = True,
        cache_dir: Path | None = None,
        transform: FlowTrainTransform | None = None,
    ) -> None:
        self.base_dataset = base_dataset
        self.dis_preset = dis_preset
        self.use_fb_consistency = use_fb_consistency
        self.cache_dir = cache_dir
        self.transform = transform
        self._dis: DISEstimator | None = None

    def __len__(self) -> int:
        return len(self.base_dataset)

    def _get_dis(self) -> DISEstimator:
        if self._dis is None:
            self._dis = DISEstimator(params={"preset": self.dis_preset})
            self._dis.prepare()
        return self._dis

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.base_dataset[index]
        dis_fwd: np.ndarray | None = None
        dis_bwd: np.ndarray | None = None

        if self.cache_dir is not None:
            cache_file = self.cache_dir / f"{sample.sample_id}.npz"
            if cache_file.is_file():
                cached_fwd, cached_bwd = load_cached_flow(cache_file)
                dis_fwd = cached_fwd
                if self.use_fb_consistency:
                    dis_bwd = cached_bwd

        if dis_fwd is None or (self.use_fb_consistency and dis_bwd is None):
            dis = self._get_dis()
            if dis_fwd is None:
                dis_fwd = dis.predict(sample.img1, sample.img2).flow
            if self.use_fb_consistency and dis_bwd is None:
                dis_bwd = dis.predict(sample.img2, sample.img1).flow

        if self.transform is not None:
            aug = self.transform(
                sample.img1,
                sample.img2,
                sample.flow_gt,
                sample.valid_mask,
                dis_fwd=dis_fwd,
                dis_bwd=dis_bwd if self.use_fb_consistency else None,
            )
            img1 = aug["img1"]
            img2 = aug["img2"]
            gt = aug["flow_gt"]
            mask = aug["valid_mask"]
            dis_fwd = aug["dis_fwd"]
            dis_bwd = aug["dis_bwd"]
        else:
            img1, img2 = sample.img1, sample.img2
            gt, mask = sample.flow_gt, sample.valid_mask

        assert img1 is not None and img2 is not None and gt is not None and mask is not None
        assert dis_fwd is not None

        item: dict[str, torch.Tensor] = {
            "img1": torch.from_numpy(np.ascontiguousarray(img1.transpose(2, 0, 1))).float() / 255.0,
            "img2": torch.from_numpy(np.ascontiguousarray(img2.transpose(2, 0, 1))).float() / 255.0,
            "flow_gt": torch.from_numpy(np.ascontiguousarray(gt.transpose(2, 0, 1))).float(),
            "valid_mask": torch.from_numpy(np.ascontiguousarray(mask)).unsqueeze(0).bool(),
            "dis_fwd": torch.from_numpy(np.ascontiguousarray(dis_fwd.transpose(2, 0, 1))).float(),
        }
        if self.use_fb_consistency and dis_bwd is not None:
            item["dis_bwd"] = torch.from_numpy(np.ascontiguousarray(dis_bwd.transpose(2, 0, 1))).float()
        return item


def _accumulate_flow_metrics(
    pred: torch.Tensor,
    gt: torch.Tensor,
    valid_mask: torch.Tensor,
) -> dict[str, float]:
    """Compute masked batch sums for AEPE, AAE, Fl-all, and 1/3/5 px accuracy thresholds."""
    p = pred.float()
    g = gt.float()
    mask = valid_mask.bool()
    n_valid = float(mask.sum().item())
    if n_valid == 0.0:
        return {
            "valid_px": 0.0,
            "epe_sum": 0.0,
            "aae_sum": 0.0,
            "fl_sum": 0.0,
            "acc1_sum": 0.0,
            "acc3_sum": 0.0,
            "acc5_sum": 0.0,
        }

    up, vp = p[:, 0:1], p[:, 1:2]
    ug, vg = g[:, 0:1], g[:, 1:2]
    du = up - ug
    dv = vp - vg
    epe = torch.sqrt(du * du + dv * dv)
    gt_mag = torch.sqrt(ug * ug + vg * vg)

    num = up * ug + vp * vg + 1.0
    den = torch.sqrt((up * up + vp * vp + 1.0) * (ug * ug + vg * vg + 1.0))
    cos_a = torch.clamp(num / den, -1.0, 1.0)
    aae_deg = torch.rad2deg(torch.acos(cos_a))

    rel_err = torch.where(gt_mag > 0.0, epe / gt_mag.clamp_min(1e-12), torch.where(epe > 0.0, torch.full_like(epe, float("inf")), torch.zeros_like(epe)))
    fl_outliers = (epe > 3.0) & (rel_err > 0.05)

    mask_f = mask.float()
    return {
        "valid_px": n_valid,
        "epe_sum": float((epe * mask_f).sum().item()),
        "aae_sum": float((aae_deg * mask_f).sum().item()),
        "fl_sum": float((fl_outliers.float() * mask_f).sum().item()),
        "acc1_sum": float(((epe < 1.0).float() * mask_f).sum().item()),
        "acc3_sum": float(((epe < 3.0).float() * mask_f).sum().item()),
        "acc5_sum": float(((epe < 5.0).float() * mask_f).sum().item()),
    }


def _validate_one_epoch(
    model: HybridDISRefiner,
    criterion: HybridFlowLoss,
    loader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
    precision: str,
) -> dict[str, float]:
    model.eval()
    loss_sum = 0.0
    steps = 0
    totals = {
        "valid_px": 0.0,
        "epe_sum": 0.0,
        "aae_sum": 0.0,
        "fl_sum": 0.0,
        "acc1_sum": 0.0,
        "acc3_sum": 0.0,
        "acc5_sum": 0.0,
    }
    dis_epe_sum = 0.0
    dis_fl_sum = 0.0

    with torch.inference_mode():
        for batch in loader:
            img1 = batch["img1"].to(device, non_blocking=(device.type == "cuda"))
            img2 = batch["img2"].to(device, non_blocking=(device.type == "cuda"))
            gt = batch["flow_gt"].to(device, non_blocking=(device.type == "cuda"))
            valid = batch["valid_mask"].to(device, non_blocking=(device.type == "cuda"))
            dis_fwd = batch["dis_fwd"].to(device, non_blocking=(device.type == "cuda"))
            dis_bwd = batch["dis_bwd"].to(device, non_blocking=(device.type == "cuda")) if "dis_bwd" in batch else None

            with amp_autocast_context(device, precision):
                out = model(img1, img2, dis_fwd, dis_bwd)
                loss, _ = criterion(out, img1, gt, valid)

            loss_sum += float(loss.item())
            steps += 1
            pred_acc = _accumulate_flow_metrics(out.flow, gt, valid)
            dis_acc = _accumulate_flow_metrics(dis_fwd, gt, valid)
            for key in totals:
                totals[key] += pred_acc[key]
            dis_epe_sum += dis_acc["epe_sum"]
            dis_fl_sum += dis_acc["fl_sum"]

    denom = max(totals["valid_px"], 1.0)
    val_aepe = totals["epe_sum"] / denom
    dis_aepe = dis_epe_sum / denom
    return {
        "val_loss": loss_sum / max(steps, 1),
        "val_aepe": val_aepe,
        "val_aae_deg": totals["aae_sum"] / denom,
        "val_fl_all": 100.0 * totals["fl_sum"] / denom,
        "val_acc_1px_pct": 100.0 * totals["acc1_sum"] / denom,
        "val_acc_3px_pct": 100.0 * totals["acc3_sum"] / denom,
        "val_acc_5px_pct": 100.0 * totals["acc5_sum"] / denom,
        "val_dis_aepe": dis_aepe,
        "val_dis_fl_all": 100.0 * dis_fl_sum / denom,
        "val_delta_vs_dis": val_aepe - dis_aepe,
    }


def _capture_rng_states() -> dict[str, Any]:
    states: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state_all()
    return states


def _restore_rng_states(states: dict[str, Any] | None) -> None:
    if not states:
        return
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    if "torch" in states:
        torch.set_rng_state(states["torch"])
    if "cuda" in states and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(states["cuda"])
        except RuntimeError as exc:
            logger.warning("Could not restore CUDA RNG state: %s", exc)


def _save_checkpoint(
    path: Path,
    *,
    epoch: int,
    model: HybridDISRefiner,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: torch.amp.GradScaler | None,
    early_stop: EarlyStopping,
    cfg: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "best_val_aepe": early_stop.best_value,
            "early_stop_state": early_stop.state_dict(),
            "rng_states": _capture_rng_states(),
            "config": cfg,
        },
        path,
    )


def _resolve_cache_dir(
    paths: PathsConfig,
    dataset_name: str,
    dis_preset: str,
    ds_cfg_dict: dict[str, Any],
) -> Path | None:
    if not bool(ds_cfg_dict.get("use_dis_cache", True)):
        return None
    tag = str(ds_cfg_dict.get("cache_tag", f"dis_{dis_preset.lower()}"))
    cand_cache = paths.cache_root / dataset_name / tag
    if not cand_cache.is_dir():
        logger.info("DIS cache not found at %s; computing DIS flows live.", cand_cache)
        return None
    meta_path = cand_cache / "cache_meta.json"
    if meta_path.is_file():
        with meta_path.open("r", encoding="utf-8") as handle:
            meta = json.load(handle)
        cached_preset = str(meta.get("preset", "")).upper()
        if cached_preset and cached_preset != dis_preset:
            logger.warning(
                "DIS cache at %s was built with preset=%s, requested=%s; falling back to live DIS.",
                cand_cache,
                cached_preset,
                dis_preset,
            )
            return None
    logger.info("Using precomputed DIS flow cache at %s", cand_cache)
    return cand_cache


def _safe_scheduler_step(
    scheduler: Any,
    *,
    optimizer_stepped: bool,
) -> bool:
    """Advance LR scheduler only after a real optimizer step (safe for FP16 AMP overflow)."""
    if scheduler is None or not optimizer_stepped:
        return False
    if isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
        if getattr(scheduler, "last_epoch", 0) >= getattr(scheduler, "total_steps", float("inf")):
            return False
    scheduler.step()
    return True


def train_hybrid_model(
    cfg: dict[str, Any],
    paths: PathsConfig,
    *,
    datasets_cfg_path: str | Path,
    project_root: str | Path,
    output_dir: Path | None = None,
    train_dataset_override: BaseFlowDataset | None = None,
    val_dataset_override: BaseFlowDataset | None = None,
) -> Path:
    """Train or resume `HybridDISRefiner` and export checkpoints, logs, and manifest."""
    seed = int(cfg.get("seed", 42))
    set_seed(seed, deterministic=bool(cfg.get("deterministic", True)))
    device = resolve_device(str(cfg.get("device", "auto")))
    precision = str(cfg.get("precision", "fp16" if device.type == "cuda" else "fp32"))
    use_amp = precision.lower() == "fp16" and device.type == "cuda"

    exp_name = str(cfg.get("experiment_name", "hybrid_dis_cnn"))
    run_dir = output_dir or (paths.weights_root / "hybrid_runs" / exp_name)
    run_dir.mkdir(parents=True, exist_ok=True)

    ds_cfg_dict = cfg.get("dataset") or {}
    model_cfg_dict = cfg.get("model") or {}
    loss_cfg_dict = cfg.get("loss") or {}
    aug_cfg_dict = cfg.get("augmentations") or {}
    tr_cfg = cfg.get("training") or {}

    dis_preset = str(model_cfg_dict.get("dis_preset", "MEDIUM")).upper()
    refiner_cfg = HybridRefinerConfig.from_dict(model_cfg_dict)
    loss_cfg = HybridLossConfig.from_dict(loss_cfg_dict)

    if train_dataset_override is not None and val_dataset_override is not None:
        raw_train = train_dataset_override
        raw_val = val_dataset_override
    else:
        ds_yaml = load_yaml(datasets_cfg_path)
        ds_name = str(ds_cfg_dict.get("name", "flying_chairs"))
        raw_train = build_dataset(
            ds_name,
            paths.data_root,
            ds_yaml,
            split="train",
            max_samples=ds_cfg_dict.get("max_train_samples"),
        )
        raw_val = build_dataset(
            ds_name,
            paths.data_root,
            ds_yaml,
            split="val",
            max_samples=ds_cfg_dict.get("max_val_samples"),
        )

    cache_dir = _resolve_cache_dir(paths, raw_train.name, dis_preset, ds_cfg_dict)

    crop_raw = aug_cfg_dict.get("crop_size", [368, 496])
    scale_raw = aug_cfg_dict.get("scale_range", [0.85, 1.15])
    transform = FlowTrainTransform(
        PairedTransformConfig(
            crop_size=(int(crop_raw[0]), int(crop_raw[1])),
            hflip_prob=float(aug_cfg_dict.get("hflip_prob", 0.5)),
            vflip_prob=float(aug_cfg_dict.get("vflip_prob", 0.1)),
            scale_range=(float(scale_raw[0]), float(scale_raw[1])),
            scale_prob=float(aug_cfg_dict.get("scale_prob", 0.5)),
            color_jitter_prob=float(aug_cfg_dict.get("color_jitter_prob", 0.5)),
            brightness=float(aug_cfg_dict.get("brightness", 0.15)),
            contrast=float(aug_cfg_dict.get("contrast", 0.15)),
            saturation=float(aug_cfg_dict.get("saturation", 0.1)),
        ),
        seed=seed,
    )

    train_ds = HybridTrainingDataset(
        raw_train,
        dis_preset=dis_preset,
        use_fb_consistency=refiner_cfg.use_fb_consistency,
        cache_dir=cache_dir,
        transform=transform,
    )
    val_ds = HybridTrainingDataset(
        raw_val,
        dis_preset=dis_preset,
        use_fb_consistency=refiner_cfg.use_fb_consistency,
        cache_dir=cache_dir,
        transform=None,
    )

    batch_size = int(tr_cfg.get("batch_size", 8))
    val_batch_size = int(tr_cfg.get("val_batch_size", 4))
    num_workers = int(tr_cfg.get("num_workers", 0))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=make_worker_init_fn(seed) if num_workers > 0 else None,
        generator=make_torch_generator(seed),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=make_worker_init_fn(seed + 1000) if num_workers > 0 else None,
    )

    model = HybridDISRefiner(refiner_cfg).to(device)
    total_p, train_p = count_parameters(model)
    logger.info("HybridDISRefiner initialized on %s (params=%d, trainable=%d)", device, total_p, train_p)

    criterion = HybridFlowLoss(loss_cfg)
    epochs = int(tr_cfg.get("epochs", 40))
    lr = float(tr_cfg.get("lr", 3e-4))
    weight_decay = float(tr_cfg.get("weight_decay", 1e-4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    sched_name = str(tr_cfg.get("scheduler", "onecycle")).lower()
    if sched_name == "onecycle":
        total_steps = max(epochs * max(len(train_loader), 1), 1)
        scheduler: Any = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=lr,
            total_steps=total_steps,
            pct_start=float(tr_cfg.get("warmup_pct", 0.08)),
        )
        step_per_batch = True
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
        step_per_batch = False

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None
    early_stop = EarlyStopping(patience=int(tr_cfg.get("early_stopping_patience", 10)))
    csv_logger = CSVMetricLogger(run_dir / "training_log.csv")
    grad_clip = float(tr_cfg.get("grad_clip_norm", 1.0))

    start_epoch = 1
    resume_from = tr_cfg.get("resume_from")
    if resume_from:
        ckpt = torch.load(Path(resume_from), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            saved_sched = ckpt["scheduler_state_dict"]
            scheduler.load_state_dict(saved_sched)
            if isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
                expected_total = max(epochs * max(len(train_loader), 1), 1)
                if getattr(scheduler, "total_steps", expected_total) < expected_total:
                    logger.warning(
                        "OneCycleLR total_steps extended on resume: %d -> %d (end phase adjusted).",
                        scheduler.total_steps,
                        expected_total,
                    )
                    scheduler.total_steps = expected_total
                    if hasattr(scheduler, "_schedule_phases") and scheduler._schedule_phases:
                        scheduler._schedule_phases[-1]["end_step"] = expected_total - 1
            elif isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR):
                if getattr(scheduler, "T_max", epochs) < epochs:
                    scheduler.T_max = max(epochs, 1)
        if scaler is not None and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        if isinstance(ckpt.get("early_stop_state"), dict):
            early_stop.load_state_dict(ckpt["early_stop_state"])
        else:
            early_stop.best_value = float(ckpt.get("best_val_aepe", float("inf")))
        _restore_rng_states(ckpt.get("rng_states"))
        start_epoch = int(ckpt["epoch"]) + 1
        logger.info(
            "Resumed training from '%s' at epoch %d (best_val_aepe=%.4f, bad_epochs=%d).",
            resume_from,
            start_epoch,
            early_stop.best_value,
            early_stop.bad_epochs,
        )

    manifest = build_run_manifest(
        run_id=exp_name,
        project_root=project_root,
        config=cfg,
        seed=seed,
        extra={
            "total_params": total_p,
            "trainable_params": train_p,
            "train_dataset": raw_train.manifest_summary(),
            "val_dataset": raw_val.manifest_summary(),
            "dis_cache_used": str(cache_dir) if cache_dir else None,
            "resumed_from": str(resume_from) if resume_from else None,
            "start_epoch": start_epoch,
        },
    )
    save_run_manifest(manifest, run_dir / "run_manifest.json")

    if start_epoch > epochs:
        logger.info("Checkpoint epoch (%d) already reached configured epochs (%d); nothing to run.", start_epoch - 1, epochs)
        return run_dir

    reset_cuda_peak_memory(device)
    for epoch in range(start_epoch, epochs + 1):
        t_epoch = time.perf_counter()
        model.train()
        loss_totals = {"loss_total": 0.0, "loss_flow": 0.0, "loss_smooth": 0.0, "loss_uncertainty": 0.0}
        n_steps = 0
        amp_skipped_steps = 0
        epoch_opt_steps = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            img1 = batch["img1"].to(device, non_blocking=(device.type == "cuda"))
            img2 = batch["img2"].to(device, non_blocking=(device.type == "cuda"))
            gt = batch["flow_gt"].to(device, non_blocking=(device.type == "cuda"))
            valid = batch["valid_mask"].to(device, non_blocking=(device.type == "cuda"))
            dis_fwd = batch["dis_fwd"].to(device, non_blocking=(device.type == "cuda"))
            dis_bwd = batch["dis_bwd"].to(device, non_blocking=(device.type == "cuda")) if "dis_bwd" in batch else None

            optimizer.zero_grad(set_to_none=True)
            with amp_autocast_context(device, precision):
                out = model(img1, img2, dis_fwd, dis_bwd)
                loss, breakdown = criterion(out, img1, gt, valid)

            if not math.isfinite(float(loss.item())):
                raise RuntimeError(f"Non-finite training loss encountered at epoch {epoch}: {breakdown}")

            if scaler is not None and use_amp:
                scale_before = scaler.get_scale()
                scaler.scale(loss).backward()
                if grad_clip > 0.0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                scale_after = scaler.get_scale()
                # GradScaler decreases scale strictly when inf/NaN caused optimizer.step() to be skipped.
                optimizer_stepped = scale_after >= scale_before
                if not optimizer_stepped:
                    amp_skipped_steps += 1
            else:
                loss.backward()
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                optimizer_stepped = True

            if optimizer_stepped:
                epoch_opt_steps += 1
            if step_per_batch:
                _safe_scheduler_step(scheduler, optimizer_stepped=optimizer_stepped)

            for k in loss_totals:
                loss_totals[k] += breakdown[k]
            n_steps += 1

        if not step_per_batch:
            _safe_scheduler_step(scheduler, optimizer_stepped=(epoch_opt_steps > 0))

        row: dict[str, Any] = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "amp_skipped_steps": amp_skipped_steps,
            **{f"train_{k}": v / max(n_steps, 1) for k, v in loss_totals.items()},
        }

        if epoch % int(tr_cfg.get("val_every_epochs", 1)) == 0 or epoch == epochs:
            val_metrics = _validate_one_epoch(model, criterion, val_loader, device, precision)
            row.update(val_metrics)
            is_best, should_stop = early_stop.step(val_metrics["val_aepe"])
            if is_best:
                _save_checkpoint(
                    run_dir / "best.pt",
                    epoch=epoch,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    early_stop=early_stop,
                    cfg=cfg,
                )
            logger.info(
                "Epoch %d/%d | train_loss=%.4f | val_aepe=%.4f | dis=%.4f (%+.4f) | fl=%.2f%% | acc1=%.1f%% | amp_skip=%d",
                epoch,
                epochs,
                row["train_loss_total"],
                val_metrics["val_aepe"],
                val_metrics["val_dis_aepe"],
                val_metrics["val_delta_vs_dis"],
                val_metrics["val_fl_all"],
                val_metrics["val_acc_1px_pct"],
                amp_skipped_steps,
            )
        else:
            should_stop = False

        peak_vram = get_cuda_peak_memory_mb(device)
        row["epoch_time_s"] = round(time.perf_counter() - t_epoch, 2)
        row["peak_vram_mb"] = round(peak_vram, 1) if peak_vram is not None else ""
        csv_logger.log(row)

        if epoch % int(tr_cfg.get("save_every_epochs", 1)) == 0 or epoch == epochs:
            _save_checkpoint(
                run_dir / "last.pt",
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                early_stop=early_stop,
                cfg=cfg,
            )

        if should_stop:
            logger.info("Early stopping triggered at epoch %d (best val_aepe=%.4f).", epoch, early_stop.best_value)
            break

    return run_dir
