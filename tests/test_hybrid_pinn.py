"""Tests for T017 — Hybrid PINN (4 anchor strategies, artifact-level checks)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch

from src.pinn.hybrid_pinn import (
    HybridPINN,
    PLACEMENT_STRATEGIES,
    _place_active,
    _place_collapse,
    _place_interface,
    _place_uniform,
)


def _make_ndparams() -> dict:
    from src.physics.nondimensional_rp import dimensional_to_nondimensional_params
    from src.numerical.run_cases import load_case_config
    cfg = load_case_config("C1")
    cfg["p0"] = cfg["p_atm"]
    cfg["p_ref"] = cfg["p0"]
    return dimensional_to_nondimensional_params(cfg)


def _make_toy_ref():
    tau = np.linspace(0, 10, 200)
    R = 1.0 + 0.1 * np.sin(tau)
    V = np.cos(tau) * 0.1
    imin = int(np.argmin(R))
    return {"tau": tau, "R": R, "V": V, "t_c": float(tau[imin]), "R_min": float(R[imin])}


# ------------------------------------------------------------------
# 4 placement strategies
# ------------------------------------------------------------------

def test_all_4_strategies_registered():
    assert set(PLACEMENT_STRATEGIES.keys()) == {
        "uniform", "collapse_focused", "interface_focused", "active_learning",
    }


def test_uniform_count():
    tau = np.linspace(0, 10, 500)
    t, r, v = _place_uniform(tau, np.ones(500), np.zeros(500), 8)
    assert len(t) == 8


def test_collapse_focused():
    tau = np.linspace(0, 10, 500)
    t, r, v = _place_collapse(tau, np.ones(500), np.zeros(500), 10, t_c=5.0)
    assert len(t) == 10
    assert np.sum(np.abs(t - 5.0) < 1.0) >= 4


def test_interface_focused():
    tau = np.linspace(0, 10, 500)
    t, r, v = _place_interface(tau, np.ones(500), np.zeros(500), 6,
                                t_12=3.0, t_23=7.0, t_end=10.0)
    assert len(t) == 6


def test_active_learning():
    tau = np.linspace(0, 10, 500)
    R = 1.0 + 0.1 * np.sin(tau)
    V = np.cos(tau) * 0.1
    ndp = _make_ndparams()
    model = HybridPINN(ndparams=ndp, tau_end=10.0, n_anchors=5)
    ref = _make_toy_ref()
    model.set_boundaries(ref["tau"], ref["V"], ref["t_c"])
    t, r, v = _place_active(tau, R, V, 5, model)
    assert len(t) == 5


# ------------------------------------------------------------------
# HybridPINN
# ------------------------------------------------------------------

def test_creation():
    ndp = _make_ndparams()
    m = HybridPINN(ndparams=ndp, tau_end=10.0, n_anchors=5,
                   anchor_placement="active_learning")
    assert m.n_anchors == 5
    assert m.anchor_placement == "active_learning"


def test_place_anchors_active():
    ndp = _make_ndparams()
    ref = _make_toy_ref()
    m = HybridPINN(ndparams=ndp, tau_end=10.0, n_anchors=5,
                   anchor_placement="active_learning")
    m.set_boundaries(ref["tau"], ref["V"], ref["t_c"])
    m.place_anchors(ref)
    assert m.anchors is not None
    assert len(m.anchors[0]) == 5


def test_anchor_loss_differentiable():
    """anchor_loss must have grad_fn so optimizer can update model."""
    ndp = _make_ndparams()
    ref = _make_toy_ref()
    m = HybridPINN(ndparams=ndp, tau_end=10.0, n_anchors=5,
                   anchor_placement="uniform")
    m.set_boundaries(ref["tau"], ref["V"], ref["t_c"])
    m.place_anchors(ref)
    loss = m.anchor_loss()
    assert loss.requires_grad, "anchor_loss must be differentiable"
    loss.backward()
    params = list(m.xpinn.parameters())
    assert len(params) > 0
    assert any(p.grad is not None for p in params), "no gradients from anchor_loss"


def test_anchor_loss_zero_before_placement():
    ndp = _make_ndparams()
    m = HybridPINN(ndparams=ndp, tau_end=10.0)
    assert float(m.anchor_loss()) == 0.0


def test_checkpoint_no_tmp_path():
    ndp = _make_ndparams()
    ref = _make_toy_ref()
    with tempfile.TemporaryDirectory() as d:
        m = HybridPINN(ndparams=ndp, tau_end=10.0, n_anchors=3)
        m.set_boundaries(ref["tau"], ref["V"], ref["t_c"])
        m.place_anchors(ref)
        path = str(Path(d) / "h.pt")
        m.save_checkpoint(path)
        m2 = HybridPINN(ndparams=ndp, tau_end=10.0)
        m2.load_checkpoint(path)
        assert m2.anchors is not None


# ------------------------------------------------------------------
# Artifact
# ------------------------------------------------------------------

def test_results_dirs_separate():
    from src.config import REPO_ROOT
    hp = Path(REPO_ROOT) / "results" / "hybrid_pinn"
    pp = Path(REPO_ROOT) / "results" / "pure_pinn"
    assert str(hp).endswith("hybrid_pinn")
    assert str(pp).endswith("pure_pinn")
    assert hp != pp


def test_hybrid_artifact_exists():
    from src.config import REPO_ROOT
    import json
    base = Path(REPO_ROOT) / "results" / "hybrid_pinn" / "C1"
    for pl in ["uniform", "interface_focused", "collapse_focused", "active_learning"]:
        for n in [0, 5, 10, 20, 50]:
            path = base / pl / f"anchors_{n}" / "metrics.json"
            assert path.exists(), f"Missing {path}"
            data = json.loads(path.read_text())
            assert len(data) == 5, f"{path}: expected 5 seeds, got {len(data)}"
            assert {m["seed"] for m in data} == {0, 1, 2, 3, 4}
            for m in data:
                for k in ("global_L2", "R_min_error_rel", "t_c_error_rel",
                          "V_max_error_rel", "seed"):
                    assert k in m, f"{path} seed {m['seed']}: missing {k}"
