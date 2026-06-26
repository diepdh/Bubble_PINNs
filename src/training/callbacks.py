"""Training callbacks: checkpoint, early stopping."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


class CheckpointCallback:
    def __init__(self, save_dir: str, monitor: str = "val_loss", mode: str = "min"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.monitor = monitor
        self.mode = mode
        self.best_value = float("inf") if mode == "min" else float("-inf")
        self.best_path: str | None = None

    def __call__(self, state: dict[str, Any]) -> None:
        current = state.get(self.monitor, 0.0)
        improved = (
            current < self.best_value if self.mode == "min"
            else current > self.best_value
        )
        if improved:
            self.best_value = current
            import torch
            self.best_path = str(self.save_dir / f"best_{self.monitor}.pt")
            torch.save(state, self.best_path)


class EarlyStopping:
    def __init__(self, patience: int = 5, min_delta: float = 0.0, monitor: str = "val_loss"):
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.counter = 0
        self.best_value = float("inf")
        self.early_stop = False

    def __call__(self, state: dict[str, Any]) -> None:
        current = state.get(self.monitor, 0.0)
        if current < self.best_value - self.min_delta:
            self.best_value = current
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True


class MetricsSaver:
    def __init__(self, save_path: str):
        self.save_path = Path(save_path)
        self.save_path.parent.mkdir(parents=True, exist_ok=True)

    def save(self, metrics: dict[str, Any]) -> None:
        with open(self.save_path, "w") as f:
            json.dump(metrics, f, indent=2, default=str)
