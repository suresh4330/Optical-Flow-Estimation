"""Lightweight training callbacks (early stopping & resume-safe CSV epoch logger)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


class EarlyStopping:
    """Stop training when validation metric fails to improve for `patience` evals."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_value: float = float("inf")
        self.bad_epochs: int = 0

    def step(self, value: float) -> tuple[bool, bool]:
        """Return `(is_best, should_stop)` for the latest validation metric (lower is better)."""
        if value < self.best_value - self.min_delta:
            self.best_value = value
            self.bad_epochs = 0
            return True, False
        self.bad_epochs += 1
        return False, self.bad_epochs >= self.patience

    def state_dict(self) -> dict[str, float | int]:
        """Serialize early-stopping state for exact Colab resume."""
        return {"best_value": float(self.best_value), "bad_epochs": int(self.bad_epochs)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore early-stopping state from checkpoint."""
        self.best_value = float(state.get("best_value", float("inf")))
        self.bad_epochs = int(state.get("bad_epochs", 0))


class CSVMetricLogger:
    """Append per-epoch metric dicts cleanly to CSV (preserves headers on resume)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fieldnames: list[str] | None = None
        if self.path.is_file() and self.path.stat().st_size > 0:
            with self.path.open("r", newline="", encoding="utf-8") as handle:
                reader = csv.reader(handle)
                header = next(reader, None)
                if header:
                    self._fieldnames = header

    def log(self, row: dict[str, Any]) -> None:
        file_exists = self.path.is_file() and self.path.stat().st_size > 0
        if self._fieldnames is None:
            self._fieldnames = list(row.keys())
        with self.path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self._fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow({k: row.get(k, "") for k in self._fieldnames})
