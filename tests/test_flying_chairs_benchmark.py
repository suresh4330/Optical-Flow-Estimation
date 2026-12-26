"""Tests for AMP scheduler safety, FlyingChairs split exclusion, zero-shot tags, and honest status reporting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flowbench.config import load_yaml, resolve_paths
from flowbench.data.flying_chairs import FlyingChairsDataset
from flowbench.evaluation.runner import run_benchmark_suite
from flowbench.io.flow_io import write_flo
from flowbench.io.images import save_image_rgb
from flowbench.methods.base import EstimatorMetadata
from flowbench.training.trainer import _safe_scheduler_step
from flowbench.visualization.tables import generate_markdown_summary_table


def test_safe_scheduler_step_skips_when_amp_overflow_skips_optimizer() -> None:
    param = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.AdamW([param], lr=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=4)

    # Simulated AMP overflow: optimizer step skipped -> scheduler MUST NOT step.
    assert _safe_scheduler_step(sched, optimizer_stepped=False) is False
    assert sched.last_epoch == 0

    # Normal optimizer step -> scheduler advances cleanly.
    opt.step()
    assert _safe_scheduler_step(sched, optimizer_stepped=True) is True
    assert sched.last_epoch == 1


def test_zero_shot_classification_for_flying_chairs_and_sintel() -> None:
    raft_ct = EstimatorMetadata(
        name="raft", family="deep", trained_on="FlyingChairs + FlyingThings3D (zero-shot on Sintel/KITTI)"
    )
    pwc = EstimatorMetadata(
        name="pwc_net", family="deep", trained_on="FlyingChairs + FlyingThings3D"
    )
    hybrid = EstimatorMetadata(
        name="hybrid_dis_cnn", family="hybrid", trained_on="FlyingChairs (2,048 train subset, 3 epochs)"
    )
    raft_default = EstimatorMetadata(
        name="raft", family="deep", trained_on="FlyingChairs + FlyingThings3D + Sintel + KITTI + HD1K"
    )
    dis = EstimatorMetadata(name="dis", family="classical")

    # FlyingChairs must classify Chairs-trained models as in-domain (False).
    assert raft_ct.is_zero_shot_for("flying_chairs") is False
    assert pwc.is_zero_shot_for("flying_chairs") is False
    assert hybrid.is_zero_shot_for("flying_chairs") is False
    assert dis.is_zero_shot_for("flying_chairs") is None

    # Sintel/KITTI remain zero-shot for C_T_V2 and in-domain for DEFAULT.
    assert raft_ct.is_zero_shot_for("sintel_clean") is True
    assert raft_ct.is_zero_shot_for("kitti_2015") is True
    assert raft_default.is_zero_shot_for("sintel_clean") is False
    assert raft_default.is_zero_shot_for("kitti_2015") is False


def test_flying_chairs_val_exclusion_and_disjoint_partition(tmp_path: Path) -> None:
    data_dir = tmp_path / "FlyingChairs_release" / "data"
    split_file = tmp_path / "FlyingChairs_release" / "FlyingChairs_train_val.txt"
    img = np.zeros((8, 12, 3), dtype=np.uint8)
    flow = np.ones((8, 12, 2), dtype=np.float32)

    labels = []
    # Create 10 total pairs: 2 train (1), 8 val (2)
    for i in range(1, 11):
        sid = f"{i:05d}"
        save_image_rgb(data_dir / f"{sid}_img1.ppm", img)
        save_image_rgb(data_dir / f"{sid}_img2.ppm", img)
        write_flo(data_dir / f"{sid}_flow.flo", flow)
        labels.append("1" if i <= 2 else "2")
    split_file.write_text("\n".join(labels) + "\n", encoding="utf-8")

    ds_all = FlyingChairsDataset(data_dir, split_file=split_file, split="val")
    ds_pilot = FlyingChairsDataset(data_dir, split_file=split_file, split="val", start_index=0, max_samples=3)
    ds_heldout = FlyingChairsDataset(data_dir, split_file=split_file, split="val", start_index=3, max_samples=5)
    ds_excl = FlyingChairsDataset(
        data_dir, split_file=split_file, split="val", exclude_sample_ids=ds_pilot.sample_ids()
    )

    assert len(ds_all) == 8
    assert ds_pilot.sample_ids() == ["00003", "00004", "00005"]
    assert ds_heldout.sample_ids() == ["00006", "00007", "00008", "00009", "00010"]
    assert ds_heldout.sample_ids() == ds_excl.sample_ids()
    assert set(ds_pilot.sample_ids()).isdisjoint(set(ds_heldout.sample_ids()))
    assert ds_pilot.sample_ids() + ds_heldout.sample_ids() == ds_all.sample_ids()
    assert ds_heldout.sample_ids_sha256() == ds_excl.sample_ids_sha256()


def test_flying_chairs_benchmark_configs_and_disclosures() -> None:
    root = Path(__file__).resolve().parents[1]
    c512 = load_yaml(root / "configs" / "benchmark_flying_chairs_val512_heldout.yaml")
    c128 = load_yaml(root / "configs" / "benchmark_flying_chairs_val128_diagnostic.yaml")
    c640 = load_yaml(root / "configs" / "benchmark_flying_chairs_val.yaml")

    assert c512["datasets"][0]["start_index"] == 128
    assert c512["datasets"][0]["max_samples"] == 512
    assert c128["datasets"][0]["start_index"] == 0
    assert c128["datasets"][0]["max_samples"] == 128
    assert "NOT AN INDEPENDENT TEST" in c128["datasets"][0]["evaluation_note"]
    assert c640["datasets"][0]["start_index"] == 0
    assert c640["datasets"][0]["max_samples"] is None
    assert "128" in c640["datasets"][0]["evaluation_note"]

    for cfg in (c512, c128, c640):
        by_label = {m["label"]: m for m in cfg["methods"]}
        assert by_label["hybrid_pilot_2048"]["overrides"]["checkpoint_filename"] == "hybrid_runs/pilot_2048/best.pt"
        assert by_label["hybrid_pilot_2048"]["overrides"]["allow_random_init"] is False
        assert by_label["pwc_net"]["overrides"]["allow_random_init"] is False
        assert by_label["pwc_net"]["overrides"]["allow_download"] is False


def test_runner_honest_status_alignment_and_skipped_table(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    data_root = tmp_path / "datasets"
    fc_data = data_root / "FlyingChairs_release" / "data"
    split_file = data_root / "FlyingChairs_release" / "FlyingChairs_train_val.txt"
    img = np.zeros((32, 48, 3), dtype=np.uint8)
    flow = np.ones((32, 48, 2), dtype=np.float32)
    labels = []
    for i in range(1, 5):
        sid = f"{i:05d}"
        save_image_rgb(fc_data / f"{sid}_img1.ppm", img)
        save_image_rgb(fc_data / f"{sid}_img2.ppm", img)
        write_flo(fc_data / f"{sid}_flow.flo", flow)
        labels.append("2")
    split_file.write_text("\n".join(labels) + "\n", encoding="utf-8")

    paths = resolve_paths(
        tmp_path,
        data_root=data_root,
        weights_root=tmp_path / "empty_weights",
        cache_root=tmp_path / "cache",
        results_root=tmp_path / "results",
        warn_onedrive=False,
    )
    out_dir = run_benchmark_suite(
        root / "configs" / "benchmark_flying_chairs_val128_diagnostic.yaml",
        root / "configs" / "datasets.yaml",
        paths,
        project_root=root,
        run_id="partial_test",
        only_methods=["dis_fast", "dis_medium", "hybrid_pilot_2048", "pwc_net"],
        max_samples_override=2,
    )
    summary = json.loads((out_dir / "summary_metrics.json").read_text(encoding="utf-8"))
    assert summary["status"] == "completed_with_skips"
    skipped_methods = {s["method"] for s in summary["skipped"]}
    assert skipped_methods == {"hybrid_pilot_2048", "pwc_net"}
    align = summary["sample_id_alignment"]["flying_chairs"]
    assert align["aligned"] is True
    assert align["num_samples"] == 2
    assert align["first_sample_id"] == "00001"
    assert align["last_sample_id"] == "00002"

    md = generate_markdown_summary_table(
        summary["summaries"],
        "flying_chairs",
        skipped=summary["skipped"],
        run_status=summary["status"],
        evaluation_note=summary["evaluation_notes"].get("flying_chairs"),
    )
    assert "completed_with_skips" in md
    assert "NOT AN INDEPENDENT TEST" in md
    assert "Missing / Skipped Methods & Datasets" in md
    assert "pwc_net" in md and "hybrid_pilot_2048" in md

    # All-skipped run must report incomplete_no_results (never completed).
    out_none = run_benchmark_suite(
        root / "configs" / "benchmark_flying_chairs_val128_diagnostic.yaml",
        root / "configs" / "datasets.yaml",
        paths,
        project_root=root,
        run_id="none_test",
        only_methods=["pwc_net", "hybrid_pilot_2048"],
    )
    summary_none = json.loads((out_none / "summary_metrics.json").read_text(encoding="utf-8"))
    assert summary_none["status"] == "incomplete_no_results"
    assert pd.read_csv(out_dir / "per_pair_metrics.csv")["sample_id"].nunique() == 2


def test_global_allow_download_respects_explicit_method_opt_out(
    tmp_path: Path, monkeypatch
) -> None:
    root = Path(__file__).resolve().parents[1]
    data_root = tmp_path / "datasets"
    fc_data = data_root / "FlyingChairs_release" / "data"
    split_file = data_root / "FlyingChairs_release" / "FlyingChairs_train_val.txt"
    img = np.zeros((32, 48, 3), dtype=np.uint8)
    flow = np.ones((32, 48, 2), dtype=np.float32)
    save_image_rgb(fc_data / "00001_img1.ppm", img)
    save_image_rgb(fc_data / "00001_img2.ppm", img)
    write_flo(fc_data / "00001_flow.flo", flow)
    split_file.write_text("2\n", encoding="utf-8")

    dl_called = {"count": 0}

    def _forbid_download(*args, **kwargs):
        dl_called["count"] += 1
        raise AssertionError("Unexpected download attempt when allow_download: false is set in YAML!")

    monkeypatch.setattr("flowbench.methods.deep.weights.download_with_resume", _forbid_download)
    paths = resolve_paths(
        tmp_path,
        data_root=data_root,
        weights_root=tmp_path / "empty_weights",
        cache_root=tmp_path / "cache",
        results_root=tmp_path / "results",
        warn_onedrive=False,
    )
    out_dir = run_benchmark_suite(
        root / "configs" / "benchmark_flying_chairs_val128_diagnostic.yaml",
        root / "configs" / "datasets.yaml",
        paths,
        project_root=root,
        run_id="opt_out_test",
        only_methods=["pwc_net"],
        global_param_overrides={"allow_download": True},
    )
    assert dl_called["count"] == 0
    summary = json.loads((out_dir / "summary_metrics.json").read_text(encoding="utf-8"))
    assert summary["status"] == "incomplete_no_results"
    assert summary["skipped"][0]["method"] == "pwc_net"

    full_cfg = load_yaml(root / "configs" / "benchmark_full.yaml")
    pwc_full = {m["label"]: m for m in full_cfg["methods"]}["pwc_net"]
    assert pwc_full["overrides"]["allow_download"] is False
    assert pwc_full["overrides"]["allow_random_init"] is False
