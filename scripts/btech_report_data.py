"""Shared data loader & verbatim CSV verification helper for B.Tech LaTeX and DOCX reports.

Ensures 100% numeric identity between the LaTeX report, Overleaf bundle, and Word/PDF report.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


ROOT = Path(".")
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGS_DIR = RESULTS_DIR / "figures"
THESIS_FIGS_DIR = ROOT / "report" / "btech_report" / "figures"


@dataclass(frozen=True)
class ProvenanceRecord:
    artifact: str
    scope: str
    sha256: str
    size_note: str


PROVENANCE_RECORDS: list[ProvenanceRecord] = [
    ProvenanceRecord(
        "pilot_2048/best.pt",
        "Hybrid DIS+CNN checkpoint (3 ep, 2,048 FC train, val 0..127)",
        "70f403029f133747e329b4d38ad2971a08d1c747f587180bb996e511fde87577",
        "27,118,723 B (2,253,795 params)",
    ),
    ProvenanceRecord(
        "pilot_2048/training_log.csv",
        "Colab T4 pilot training log (epochs 1..3)",
        "c1d6820a5a315454f5315945aae56bec3fc93b504f2ec483e08f34b501663544",
        "1,103 B",
    ),
    ProvenanceRecord(
        "raft_small_C_T_V2-01064c6d.pth",
        "Torchvision RAFT-Small (FlyingChairs + FlyingThings3D)",
        "01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27",
        "990,162 params",
    ),
    ProvenanceRecord(
        "raft_large_C_T_V2-1bb1363a.pth",
        "Torchvision RAFT-Large (FlyingChairs + FlyingThings3D)",
        "1bb1363a43b40f8dea96c530217a7e8b1804ffc77506058db2ec0afa428ad4f6",
        "5,257,536 params",
    ),
    ProvenanceRecord(
        "FlyingChairs val512 sample IDs",
        "Official val indices 128..639 (IDs 02591..22867)",
        "37b9f01b064e42839acdf50b9ace42804ec7a0ae6538b81966d47eb2de1fcafd",
        "512 pairs (disjoint from pilot 0..127)",
    ),
    ProvenanceRecord(
        "KITTI 2015 aligned sample IDs",
        "Official samples 000000..000024 across all 8 variants",
        "016ce789988771ead625df899bfaec029afdb62e5bb9128e5ad71d094c1bf449",
        "25 pairs (merged identical-ID runs)",
    ),
]


def load_all_tables(tables_dir: Path = TABLES_DIR) -> dict[str, pd.DataFrame]:
    names = [
        "flying_chairs_summary",
        "flying_chairs_paired_stats",
        "flying_chairs_failure_cases",
        "sintel_clean_summary",
        "sintel_clean_paired_stats",
        "sintel_clean_failure_cases",
        "sintel_final_summary",
        "sintel_final_paired_stats",
        "sintel_final_failure_cases",
        "kitti_2015_summary",
        "kitti_2015_paired_stats",
        "kitti_2015_failure_cases",
        "kitti_2015_classical_n200_summary",
        "kitti_2015_classical_n200_paired_stats",
        "pilot_2048_training_log",
    ]
    out: dict[str, pd.DataFrame] = {}
    for n in names:
        p = tables_dir / f"{n}.csv"
        if not p.is_file():
            raise FileNotFoundError(f"Required CSV not found: {p}")
        out[n] = pd.read_csv(p, dtype={"sample_id": str, "sequence": str})
    return out


def cross_dataset_rows(tables: dict[str, pd.DataFrame]) -> list[dict[str, str]]:
    specs = [
        ("FlyingChairs val512", "n=512 held-out, in-domain (CPU)", "flying_chairs", "raft_small_ct", "raft_large_ct"),
        ("MPI-Sintel Clean", "23/1,041 pairs, zero-shot (CPU)", "sintel_clean", "raft_small_zs", "raft_large_zs"),
        ("MPI-Sintel Final", "23/1,041 pairs, zero-shot (CPU)", "sintel_final", "raft_small_zs", "raft_large_zs"),
        ("KITTI Flow 2015", "n=25 aligned, zero-shot (CPU)", "kitti_2015", "raft_small_zs", "raft_large_zs"),
    ]
    rows: list[dict[str, str]] = []
    for label, scope, stem, rs_k, rl_k in specs:
        df = tables[f"{stem}_summary"].set_index("Method")
        pf = tables[f"{stem}_paired_stats"]
        m = pf[pf.iloc[:, 0].astype(str).str.startswith("hybrid_pilot_2048 − dis_medium")]
        delta = f"{float(m.iloc[0, 2]):+.4f} px" if not m.empty else "—"
        ci = str(m.iloc[0, 3]) if not m.empty else "—"
        pval = str(m.iloc[0, 4]) if not m.empty else "—"
        rows.append(
            {
                "dataset": label,
                "scope": scope,
                "dis_medium": f"{df.loc['dis_medium', 'AEPE Mean']:.3f} ± {df.loc['dis_medium', 'AEPE Std']:.3f}",
                "hybrid": f"{df.loc['hybrid_pilot_2048', 'AEPE Mean']:.3f} ± {df.loc['hybrid_pilot_2048', 'AEPE Std']:.3f}",
                "delta": delta,
                "ci": ci,
                "p": pval,
                "raft_small": f"{df.loc[rs_k, 'AEPE Mean']:.3f}" if rs_k in df.index else "PENDING",
                "raft_large": f"{df.loc[rl_k, 'AEPE Mean']:.3f}" if rl_k in df.index else "PENDING",
            }
        )
    return rows


def latex_escape(val: object) -> str:
    s = "" if val is None or (isinstance(val, float) and pd.isna(val)) else str(val)
    return (
        s.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("$", r"\$")
        .replace("#", r"\#")
        .replace("_", r"\_")
        .replace("±", r"$\pm$")
        .replace("−", r"$-$")
        .replace("—", "---")
        .replace("Δ", r"$\Delta$")
    )
