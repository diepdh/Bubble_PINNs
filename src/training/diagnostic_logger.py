"""Diagnostic logger for training runs — writes JSONL + config snapshots."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_REQUIRED_KEYS: dict[str, list[str]] = {
    "loss": [
        "total", "kinematic_residual", "dynamic_residual",
        "ic", "interface", "anchor", "weights",
    ],
    "gradients": [
        "total_norm", "per_component_norms", "max_gradient",
        "clip_count", "nan_inf_count",
    ],
    "physics": [
        "r_min", "r_max", "v_max", "predicted_tc", "M_w",
        "positivity_violations", "residual_max", "residual_max_location",
    ],
    "sampling": [
        "collocation_count", "collapse_window_density", "added_points",
        "residual_distribution_before", "residual_distribution_after",
    ],
    "runtime": [
        "training_time", "inference_time", "peak_memory",
        "optimizer_steps", "forward_evals",
    ],
}


def _validate_dict(payload: dict, category: str) -> None:
    required = _REQUIRED_KEYS.get(category, [])
    missing = [k for k in required if k not in payload]
    if missing:
        raise ValueError(
            f"{category} dict missing required key(s): {missing}"
        )


class DiagnosticLogger:
    def __init__(
        self,
        log_dir: str,
        config_snapshot: dict[str, Any] | None = None,
        flush_interval: int = 100,
    ):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.flush_interval = flush_interval
        self._step_counter = 0

        self._jsonl_path = self.log_dir / "diagnostic_log.jsonl"
        self._file_handle = open(self._jsonl_path, "a", encoding="utf-8")

        self._save_config_snapshot(config_snapshot)

    def _save_config_snapshot(self, extra: dict[str, Any] | None) -> None:
        snapshot: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "seed": extra.get("seed") if extra else None,
            "python_version": sys.version,
            "git_commit_hash": None,
            "package_versions": [],
            "hyperparams": {},
        }

        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0:
                snapshot["git_commit_hash"] = result.stdout.strip()
        except Exception:
            pass

        try:
            from importlib.metadata import distributions
            packages = sorted(
                f"{d.metadata['Name']}=={d.version}" for d in distributions()
            )
            snapshot["package_versions"] = packages
        except Exception:
            pass

        if extra:
            snapshot["hyperparams"] = {
                k: v for k, v in extra.items() if k != "seed"
            }

        snap_path = self.log_dir / "config_snapshot.json"
        with open(snap_path, "w", encoding="utf-8") as f:
            json.dump(snapshot, f, indent=2)

    def log_step(
        self,
        iteration: int,
        loss_dict: dict[str, float],
        grad_dict: dict[str, Any],
        physics_dict: dict[str, Any],
        sampling_dict: dict[str, Any],
        runtime_dict: dict[str, Any],
    ) -> None:
        _validate_dict(loss_dict, "loss")
        _validate_dict(grad_dict, "gradients")
        _validate_dict(physics_dict, "physics")
        _validate_dict(sampling_dict, "sampling")
        _validate_dict(runtime_dict, "runtime")

        record = {
            "iteration": iteration,
            "loss": loss_dict,
            "gradients": grad_dict,
            "physics": physics_dict,
            "sampling": sampling_dict,
            "runtime": runtime_dict,
            "timestamp": time.time(),
        }
        self._file_handle.write(json.dumps(record) + "\n")
        self._step_counter += 1
        if self._step_counter % self.flush_interval == 0:
            self._file_handle.flush()

    def close(self) -> None:
        if self._file_handle and not self._file_handle.closed:
            self._file_handle.flush()
            self._file_handle.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
