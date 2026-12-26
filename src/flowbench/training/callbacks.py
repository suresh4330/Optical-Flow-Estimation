"""Lightweight training callbacks (early stopping & CSV epoch logger)."""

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


class CSVMetricLogger:
    """Append per-epoch metric dicts cleanly to a CSV file (survives Colab disconnects)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fieldnames: list[str] | None = None

    def log(self, row: dict[str, Any]) -> None:
        file_exists = self.path.is_file() and self.path.stat().st_size > 0
        if self._fieldnames is None:
            self._fieldnames = list(row.keys())
        with self.path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self._fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow({k: row.get(k, "") for k in self._fieldnames})
