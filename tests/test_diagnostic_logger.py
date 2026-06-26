"""Tests for T009 — diagnostic logging system."""

from __future__ import annotations

import json
import os
import tempfile

import pytest

from src.training.diagnostic_logger import DiagnosticLogger


def _sample_loss_dict() -> dict[str, float]:
    return {
        "total": 0.5,
        "kinematic_residual": 0.2,
        "dynamic_residual": 0.2,
        "ic": 0.05,
        "interface": 0.03,
        "anchor": 0.01,
        "weights": 0.01,
    }


def _sample_grad_dict() -> dict:
    return {
        "total_norm": 0.1,
        "per_component_norms": [0.05, 0.03, 0.02],
        "max_gradient": 0.05,
        "clip_count": 0,
        "nan_inf_count": 0,
    }


def _sample_physics_dict() -> dict:
    return {
        "r_min": 0.5,
        "r_max": 1.0,
        "v_max": 0.1,
        "predicted_tc": 0.5,
        "M_w": 6.67e-5,
        "positivity_violations": 0,
        "residual_max": 0.01,
        "residual_max_location": 0.3,
    }


def _sample_sampling_dict() -> dict:
    return {
        "collocation_count": 1000,
        "collapse_window_density": 0.3,
        "added_points": 50,
        "residual_distribution_before": [0.1, 0.2, 0.3, 0.4],
        "residual_distribution_after": [0.15, 0.25, 0.35, 0.25],
    }


def _sample_runtime_dict() -> dict:
    return {
        "training_time": 12.5,
        "inference_time": 0.3,
        "peak_memory": 512.0,
        "optimizer_steps": 100,
        "forward_evals": 200,
    }


def test_log_step_does_not_throw():
    with tempfile.TemporaryDirectory() as tmp:
        logger = DiagnosticLogger(log_dir=tmp)
        logger.log_step(
            iteration=0,
            loss_dict=_sample_loss_dict(),
            grad_dict=_sample_grad_dict(),
            physics_dict=_sample_physics_dict(),
            sampling_dict=_sample_sampling_dict(),
            runtime_dict=_sample_runtime_dict(),
        )
        logger.close()


def test_log_file_created():
    with tempfile.TemporaryDirectory() as tmp:
        logger = DiagnosticLogger(log_dir=tmp)
        logger.log_step(0, _sample_loss_dict(), _sample_grad_dict(),
                        _sample_physics_dict(), _sample_sampling_dict(),
                        _sample_runtime_dict())
        logger.close()
        jsonl_path = os.path.join(tmp, "diagnostic_log.jsonl")
        assert os.path.exists(jsonl_path), "JSONL file not created"


def test_log_file_parseable():
    with tempfile.TemporaryDirectory() as tmp:
        logger = DiagnosticLogger(log_dir=tmp)
        for i in range(3):
            logger.log_step(i, _sample_loss_dict(), _sample_grad_dict(),
                            _sample_physics_dict(), _sample_sampling_dict(),
                            _sample_runtime_dict())
        logger.close()
        jsonl_path = os.path.join(tmp, "diagnostic_log.jsonl")
        with open(jsonl_path, "r") as f:
            lines = f.readlines()
        assert len(lines) == 3
        for line in lines:
            record = json.loads(line)
            assert "iteration" in record
            assert "loss" in record
            assert "gradients" in record
            assert "physics" in record
            assert "sampling" in record
            assert "runtime" in record


def test_config_snapshot_created():
    with tempfile.TemporaryDirectory() as tmp:
        logger = DiagnosticLogger(log_dir=tmp, config_snapshot={"seed": 42, "lr": 0.001})
        logger.close()
        snap_path = os.path.join(tmp, "config_snapshot.json")
        assert os.path.exists(snap_path)
        with open(snap_path, "r") as f:
            snap = json.load(f)
        assert "timestamp" in snap
        assert snap["seed"] == 42
        assert "hyperparams" in snap
        assert snap["hyperparams"]["lr"] == 0.001


def test_log_step_all_keys_present():
    with tempfile.TemporaryDirectory() as tmp:
        logger = DiagnosticLogger(log_dir=tmp)
        loss = _sample_loss_dict()
        grad = _sample_grad_dict()
        phys = _sample_physics_dict()
        samp = _sample_sampling_dict()
        runtime = _sample_runtime_dict()
        logger.log_step(0, loss, grad, phys, samp, runtime)
        logger.close()
        jsonl_path = os.path.join(tmp, "diagnostic_log.jsonl")
        with open(jsonl_path, "r") as f:
            record = json.loads(f.readline())

        for key in loss:
            assert key in record["loss"], f"loss missing key: {key}"
        for key in grad:
            assert key in record["gradients"], f"grad missing key: {key}"
        for key in phys:
            assert key in record["physics"], f"physics missing key: {key}"
        for key in samp:
            assert key in record["sampling"], f"sampling missing key: {key}"
        for key in runtime:
            assert key in record["runtime"], f"runtime missing key: {key}"


def test_logger_context_manager():
    with tempfile.TemporaryDirectory() as tmp:
        with DiagnosticLogger(log_dir=tmp) as logger:
            logger.log_step(0, _sample_loss_dict(), _sample_grad_dict(),
                            _sample_physics_dict(), _sample_sampling_dict(),
                            _sample_runtime_dict())
        jsonl_path = os.path.join(tmp, "diagnostic_log.jsonl")
        assert os.path.exists(jsonl_path)


def test_config_snapshot_schema_stable_without_extra():
    """All snapshot keys must exist even when no extra config is given."""
    with tempfile.TemporaryDirectory() as tmp:
        logger = DiagnosticLogger(log_dir=tmp, config_snapshot=None)
        logger.close()
        snap_path = os.path.join(tmp, "config_snapshot.json")
        with open(snap_path, "r") as f:
            snap = json.load(f)
    assert "seed" in snap
    assert "git_commit_hash" in snap
    assert "package_versions" in snap
    assert "hyperparams" in snap


def test_log_step_raises_on_missing_loss_key():
    with tempfile.TemporaryDirectory() as tmp:
        logger = DiagnosticLogger(log_dir=tmp)
        loss = _sample_loss_dict()
        del loss["total"]
        with pytest.raises(ValueError, match="loss.*missing.*total"):
            logger.log_step(0, loss, _sample_grad_dict(),
                            _sample_physics_dict(), _sample_sampling_dict(),
                            _sample_runtime_dict())
        logger.close()


def test_log_step_raises_on_missing_grad_key():
    with tempfile.TemporaryDirectory() as tmp:
        logger = DiagnosticLogger(log_dir=tmp)
        grad = _sample_grad_dict()
        del grad["total_norm"]
        with pytest.raises(ValueError, match="gradients.*missing.*total_norm"):
            logger.log_step(0, _sample_loss_dict(), grad,
                            _sample_physics_dict(), _sample_sampling_dict(),
                            _sample_runtime_dict())
        logger.close()


def test_log_step_raises_on_missing_physics_key():
    with tempfile.TemporaryDirectory() as tmp:
        logger = DiagnosticLogger(log_dir=tmp)
        phys = _sample_physics_dict()
        del phys["r_min"]
        with pytest.raises(ValueError, match="physics.*missing.*r_min"):
            logger.log_step(0, _sample_loss_dict(), _sample_grad_dict(),
                            phys, _sample_sampling_dict(),
                            _sample_runtime_dict())
        logger.close()


def test_log_step_raises_on_missing_sampling_key():
    with tempfile.TemporaryDirectory() as tmp:
        logger = DiagnosticLogger(log_dir=tmp)
        samp = _sample_sampling_dict()
        del samp["collocation_count"]
        with pytest.raises(ValueError, match="sampling.*missing.*collocation_count"):
            logger.log_step(0, _sample_loss_dict(), _sample_grad_dict(),
                            _sample_physics_dict(), samp,
                            _sample_runtime_dict())
        logger.close()


def test_log_step_raises_on_missing_runtime_key():
    with tempfile.TemporaryDirectory() as tmp:
        logger = DiagnosticLogger(log_dir=tmp)
        runtime = _sample_runtime_dict()
        del runtime["training_time"]
        with pytest.raises(ValueError, match="runtime.*missing.*training_time"):
            logger.log_step(0, _sample_loss_dict(), _sample_grad_dict(),
                            _sample_physics_dict(), _sample_sampling_dict(),
                            runtime)
        logger.close()


def test_auto_flush():
    with tempfile.TemporaryDirectory() as tmp:
        logger = DiagnosticLogger(log_dir=tmp, flush_interval=2)
        for i in range(5):
            logger.log_step(i, _sample_loss_dict(), _sample_grad_dict(),
                            _sample_physics_dict(), _sample_sampling_dict(),
                            _sample_runtime_dict())
        logger.close()
        jsonl_path = os.path.join(tmp, "diagnostic_log.jsonl")
        with open(jsonl_path, "r") as f:
            lines = f.readlines()
        assert len(lines) == 5
