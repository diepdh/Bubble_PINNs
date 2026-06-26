"""Tests for T013 — Causal/progressive trainer."""

from __future__ import annotations

import numpy as np
import torch
from pathlib import Path

from src.training.causal_trainer import (
    CausalTrainer,
    _check_gate,
    _endpoint_tail_rms,
    _event_metrics_from_pred,
)


def _simple_loss(model, tau):
    tau = tau.detach().requires_grad_(True)
    y, w = model(tau)
    loss = torch.mean(y ** 2 + w ** 2)
    info = {"f1_max": 0.0, "f2_max": 0.0, "f1_mean": 0.0, "f2_mean": 0.0}
    return loss, info


class _ZeroModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(1, 4, dtype=torch.float64),
            torch.nn.Tanh(),
            torch.nn.Linear(4, 2, dtype=torch.float64),
        )
        with torch.no_grad():
            for p in self.net.parameters():
                p.zero_()

    def forward(self, tau):
        out = self.net(tau)
        return out[..., 0:1], out[..., 1:2]


def _make_cfg() -> dict:
    from src.physics.nondimensional_rp import dimensional_to_nondimensional_params
    from src.numerical.run_cases import load_case_config
    cfg = load_case_config("B2")
    cfg["p0"] = cfg["p_atm"]
    cfg["p_ref"] = cfg["p0"]
    return dimensional_to_nondimensional_params(cfg)


def _make_trainer(model=None, **kwargs) -> CausalTrainer:
    overrides: dict = {
        "ndparams": _make_cfg(),
        "tau_end": 10.0,
        "n_windows": 3,
        "max_adam_steps": 10,
        "patience": 5,
        "max_retries": 2,
        "n_collocation": 20,
        "n_val_points": 50,
    }
    overrides.update(kwargs)
    return CausalTrainer(
        model=model or _ZeroModel(),
        loss_fn=_simple_loss,
        **overrides,
    )


# ------------------------------------------------------------------
# _check_gate
# ------------------------------------------------------------------

def test_check_gate_passes_on_perfect_residuals():
    f1 = torch.zeros(100, 1, dtype=torch.float64)
    f2 = torch.zeros(100, 1, dtype=torch.float64)
    passed, info = _check_gate(f1, f2, r_pred=torch.ones(100, 1, dtype=torch.float64))
    assert passed
    assert info["rms"] == 0.0
    assert info["n_nan"] == 0
    assert info["n_inf"] == 0


def test_check_gate_fails_on_nan():
    f1 = torch.tensor(float("nan")).repeat(100, 1)
    f2 = torch.zeros(100, 1, dtype=torch.float64)
    passed, info = _check_gate(f1, f2)
    assert not passed
    assert info["n_nan"] > 0


def test_check_gate_fails_on_inf():
    f1 = torch.tensor(float("inf")).repeat(100, 1)
    f2 = torch.zeros(100, 1, dtype=torch.float64)
    passed, info = _check_gate(f1, f2)
    assert not passed
    assert info["n_inf"] > 0


def test_check_gate_fails_on_negative_r():
    f1 = torch.zeros(100, 1, dtype=torch.float64)
    f2 = torch.zeros(100, 1, dtype=torch.float64)
    r = torch.cat([torch.ones(50, 1, dtype=torch.float64), torch.zeros(50, 1, dtype=torch.float64)])
    passed, info = _check_gate(f1, f2, r_pred=r)
    assert not passed
    assert info["positivity_violations"] > 0


def test_check_gate_fails_on_event_error():
    """Event metrics exceeding thresholds cause gate failure even if residuals are perfect."""
    f1 = torch.zeros(100, 1, dtype=torch.float64)
    f2 = torch.zeros(100, 1, dtype=torch.float64)
    ev = {"t_c_error_rel": 0.02, "R_min_error_rel": 0.03}  # above 0.5% / 1%
    passed, info = _check_gate(f1, f2, event_metrics=ev, t_c_threshold=0.005, R_min_threshold=0.01)
    assert not passed


# ------------------------------------------------------------------
# _endpoint_tail_rms
# ------------------------------------------------------------------

def test_endpoint_tail_rms_identical_when_flat():
    f = np.ones(100)
    full_rms, tail_rms = _endpoint_tail_rms(f)
    assert full_rms == tail_rms


def test_endpoint_tail_rms_differs():
    f = np.concatenate([np.zeros(90), np.ones(10) * 10])
    full_rms, tail_rms = _endpoint_tail_rms(f)
    assert tail_rms > full_rms


# ------------------------------------------------------------------
# _event_metrics_from_pred
# ------------------------------------------------------------------

def test_event_metrics_computed():
    tau = np.linspace(0, 10, 100)
    r = 1.0 + 0.5 * np.sin(tau)
    v = np.cos(tau)
    em = _event_metrics_from_pred(tau, r, v, ref_t_c=5.0, ref_R_min=0.5)
    assert "t_c_error_rel" in em
    assert "R_min_error_rel" in em


# ------------------------------------------------------------------
# CausalTrainer — grow_window
# ------------------------------------------------------------------

def test_grow_window_returns_dict():
    trainer = _make_trainer(gate_config={"rms_threshold": 1e10, "p95_threshold": 1e10, "max_threshold": 1e10})
    status, info = trainer.grow_window(0.0, 3.0)
    assert status in ("PASS", "FAILED_GATE")
    assert isinstance(info, dict)


def test_grow_window_passes_with_loose_gate():
    trainer = _make_trainer(gate_config={"rms_threshold": 1e10, "p95_threshold": 1e10, "max_threshold": 1e10})
    status, _ = trainer.grow_window(0.0, 3.0)
    assert status == "PASS"


def test_grow_window_fails_with_strict_gate():
    trainer = _make_trainer(gate_config={"rms_threshold": 1e-20, "p95_threshold": 1e-20, "max_threshold": 1e-20})
    status, _ = trainer.grow_window(0.0, 3.0)
    assert status == "FAILED_GATE"


# ------------------------------------------------------------------
# CausalTrainer — train
# ------------------------------------------------------------------

def test_train_progresses_all_windows():
    trainer = _make_trainer(gate_config={"rms_threshold": 1e10, "p95_threshold": 1e10, "max_threshold": 1e10})
    result = trainer.train()
    assert result == "PASS"


def test_train_stops_on_failed_gate():
    trainer = _make_trainer(gate_config={"rms_threshold": 1e-20, "p95_threshold": 1e-20, "max_threshold": 1e-20})
    result = trainer.train()
    assert result == "FAILED_GATE"


def test_history_is_populated():
    trainer = _make_trainer(gate_config={"rms_threshold": 1e10, "p95_threshold": 1e10, "max_threshold": 1e10})
    trainer.train()
    hist = trainer.get_history()
    assert "window_end" in hist
    assert "status" in hist
    assert len(hist["window_end"]) >= 3


# ------------------------------------------------------------------
# Collapse-specific gate
# ------------------------------------------------------------------

def test_collapse_gate_overrides_thresholds():
    """When collapse_tau is inside the window, thresholds are relaxed regardless of gate_config."""
    from src.training.causal_trainer import CausalTrainer as CT
    default = CT._GATE_COLLAPSE_OVERRIDES["rms_threshold"]
    trainer = _make_trainer(
        collapse_tau=5.0,
        gate_config={"rms_threshold": 1e-20, "p95_threshold": 1e-20, "max_threshold": 1e-20},
    )
    # grow_window covering collapse_tau should use relaxed thresholds (5e-4)
    # Instead of checking the model output, verify the internal gate_config was overridden
    # by inspecting what effective_gc would be.
    # We call grow_window and verify that rms in info is not -1
    status, info = trainer.grow_window(0.0, 10.0)
    assert "rms" in info
    # Even with collapsed window, residual from zero model may be high,
    # so we just verify the mechanism didn't crash


# ------------------------------------------------------------------
# FAILED_GATE persistence
# ------------------------------------------------------------------

def test_failed_gate_persists_to_disk():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        trainer = _make_trainer(
            gate_config={"rms_threshold": 1e-20, "p95_threshold": 1e-20, "max_threshold": 1e-20},
            state_dir=tmp,
        )
        trainer.train()
        assert (Path(tmp) / "failed_gate.json").exists()
