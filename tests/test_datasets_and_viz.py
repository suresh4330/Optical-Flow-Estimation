"""Tests for dataset split isolation, mock disk adapters, and headless visualizations."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from flowbench.data.flying_chairs import FlyingChairsDataset
from flowbench.data.kitti import KITTI2015Dataset
from flowbench.data.sintel import SintelDataset
from flowbench.io.flow_io import write_flo, write_kitti_flow_png
from flowbench.io.images import save_image_rgb
from flowbench.visualization.colorwheel import flow_to_color, render_colorwheel_legend
from flowbench.visualization.comparisons import plot_delta_epe_map, plot_qualitative_grid
from flowbench.visualization.failure_cases import select_failure_cases
from flowbench.visualization.plots import plot_pareto_accuracy_vs_fps, plot_regime_breakdown
from flowbench.visualization.tables import (
    generate_latex_table,
    generate_markdown_summary_table,
    generate_paired_stats_table,
)


def test_sintel_sequence_split_has_zero_overlap(tmp_path: Path) -> None:
    root = tmp_path / "sintel"
    img = np.zeros((16, 24, 3), dtype=np.uint8)
    flow = np.ones((16, 24, 2), dtype=np.float32)

    for seq in ("alley_1", "market_2"):
        save_image_rgb(root / "clean" / seq / "frame_0001.png", img)
        save_image_rgb(root / "clean" / seq / "frame_0002.png", img)
        write_flo(root / "flow" / seq / "frame_0001.flo", flow)
        occ_path = root / "occlusions" / seq / "frame_0001.png"
        occ_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(occ_path), np.full((16, 24), 0, dtype=np.uint8))

    ds_train = SintelDataset(root, pass_name="clean", split="train", val_sequences=["alley_1"])
    ds_val = SintelDataset(root, pass_name="clean", split="val", val_sequences=["alley_1"])
    train_seqs = {ds_train[i].sequence for i in range(len(ds_train))}
    val_seqs = {ds_val[i].sequence for i in range(len(ds_val))}
    assert train_seqs == {"market_2"}
    assert val_seqs == {"alley_1"}
    assert train_seqs.isdisjoint(val_seqs)


def test_kitti_and_flying_chairs_mock_adapters(tmp_path: Path) -> None:
    img = np.zeros((16, 24, 3), dtype=np.uint8)
    flow = np.full((16, 24, 2), 2.0, dtype=np.float32)
    valid = np.ones((16, 24), dtype=bool)
    valid[0, :] = False

    kroot = tmp_path / "kitti"
    save_image_rgb(kroot / "image_2" / "000000_10.png", img)
    save_image_rgb(kroot / "image_2" / "000000_11.png", img)
    write_kitti_flow_png(kroot / "flow_occ" / "000000_10.png", flow, valid)
    write_kitti_flow_png(kroot / "flow_noc" / "000000_10.png", flow, valid)
    obj_path = kroot / "obj_map" / "000000_10.png"
    obj_path.parent.mkdir(parents=True, exist_ok=True)
    obj = np.zeros((16, 24), dtype=np.uint8)
    obj[4:8, 4:8] = 1
    cv2.imwrite(str(obj_path), obj)

    kds = KITTI2015Dataset(kroot)
    ks = kds[0]
    assert ks.valid_noc is not None and ks.fg_mask is not None
    assert bool(ks.fg_mask[5, 5]) and not bool(ks.fg_mask[0, 0])

    croot = tmp_path / "chairs" / "data"
    for idx in ("00001", "00002"):
        save_image_rgb(croot / f"{idx}_img1.ppm", img)
        save_image_rgb(croot / f"{idx}_img2.ppm", img)
        write_flo(croot / f"{idx}_flow.flo", flow)
    split_file = tmp_path / "chairs" / "FlyingChairs_train_val.txt"
    split_file.write_text("1\n2\n", encoding="utf-8")
    assert len(FlyingChairsDataset(croot, split_file=split_file, split="train")) == 1
    assert len(FlyingChairsDataset(croot, split_file=split_file, split="val")) == 1


def test_visualizations_and_tables_render_cleanly(tmp_path: Path) -> None:
    img = np.zeros((32, 48, 3), dtype=np.uint8)
    gt = np.full((32, 48, 2), 3.0, dtype=np.float32)
    valid = np.ones((32, 48), dtype=bool)
    pred_a = gt + 0.5
    pred_b = gt + 1.5

    rgb = flow_to_color(gt, max_flow=10.0, valid_mask=valid)
    assert rgb.shape == (32, 48, 3) and rgb.dtype == np.uint8
    legend = render_colorwheel_legend(64)
    assert legend.shape == (64, 64, 3)

    grid_p = plot_qualitative_grid(
        img, gt, valid, {"DIS": pred_b, "Hybrid": pred_a}, tmp_path / "grid.png", title="Unit Test"
    )
    delta_p = plot_delta_epe_map(img, gt, valid, pred_b, pred_a, tmp_path / "delta.png")
    assert grid_p.is_file() and delta_p.is_file()

    summaries = [
        {
            "method_label": "dis_medium",
            "dataset": "sintel_clean",
            "fps_e2e_median": 25.0,
            "peak_vram_mb": None,
            "metadata": {"name": "dis", "family": "classical", "device": "cpu", "total_params": 0, "is_zero_shot": None},
            "metrics": {"aepe": {"mean": 3.0, "std": 0.5}, "aae_deg": {"mean": 8.0, "std": 1.0}, "fl_all": {"mean": 15.0, "std": 2.0}},
        },
        {
            "method_label": "hybrid_dis_cnn",
            "dataset": "sintel_clean",
            "fps_e2e_median": 18.0,
            "peak_vram_mb": 420.0,
            "metadata": {"name": "hybrid_dis_cnn", "family": "hybrid", "device": "cuda:0", "total_params": 1_200_000, "is_zero_shot": True},
            "metrics": {"aepe": {"mean": 2.2, "std": 0.4}, "aae_deg": {"mean": 6.0, "std": 0.9}, "fl_all": {"mean": 10.0, "std": 1.5}},
        },
    ]
    md = generate_markdown_summary_table(summaries, "sintel_clean")
    tex = generate_latex_table(summaries, "sintel_clean", caption="Test")
    assert "zero-shot" in md and "hybrid" in md
    assert r"\begin{table}" in tex

    df = pd.DataFrame(
        [
            {"dataset": "sintel_clean", "method": "dis_medium", "sample_id": f"s{i}", "aepe": 3.0 + i * 0.1, "epe_noc": 2.0, "epe_occ": 6.0}
            for i in range(6)
        ]
        + [
            {"dataset": "sintel_clean", "method": "hybrid_dis_cnn", "sample_id": f"s{i}", "aepe": 2.2 + i * 0.1, "epe_noc": 1.5, "epe_occ": 4.8}
            for i in range(6)
        ]
    )
    stats_md = generate_paired_stats_table(df, "sintel_clean", [("hybrid_dis_cnn", "dis_medium")])
    assert "Wilcoxon" in stats_md
    fc = select_failure_cases(df, dataset_name="sintel_clean", primary_method="hybrid_dis_cnn", baseline_method="dis_medium", top_k=2)
    assert len(fc["worst_aepe"]) == 2
    assert plot_pareto_accuracy_vs_fps(summaries, "sintel_clean", tmp_path / "pareto.png").is_file()
    assert plot_regime_breakdown(df, "sintel_clean", [("epe_noc", "Non-Occ"), ("epe_occ", "Occ")], tmp_path / "break.png").is_file()
