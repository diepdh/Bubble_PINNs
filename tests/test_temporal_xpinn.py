"""Tests for T014 — Temporal XPINN (3 subdomains, automatic boundaries, interface loss, stitch)."""

from __future__ import annotations

import numpy as np
import torch

from src.pinn.temporal_xpinn import (
    TemporalXPINN,
    compute_subdomain_boundaries,
)


# ------------------------------------------------------------------
# compute_subdomain_boundaries
# ------------------------------------------------------------------

def test_boundaries_normal():
    tau = np.linspace(0, 10, 1000)
    V = -(tau - 3.0) * (1.0 + 0.1 * tau)
    t_c = 8.0
    t_12, t_23, t_end = compute_subdomain_boundaries(tau, V, t_c)
    assert t_12 > 0
    assert t_23 > t_12
    assert abs(t_end - t_c) < 1e-6
    assert 3.0 < t_12 < 4.5
    assert 4.0 < t_23 < 6.5


def test_boundaries_fallback_when_no_negative_V():
    tau = np.linspace(0, 10, 1000)
    V = np.ones_like(tau)
    t_12, t_23, t_end = compute_subdomain_boundaries(tau, V, 8.0)
    assert t_12 > 0
    assert t_23 > t_12


def test_boundaries_fallback_when_too_close():
    """gap < 5% t_c triggers fallback."""
    tau = np.linspace(0, 10, 1000)
    V = np.zeros_like(tau)
    t_12, t_23, t_end = compute_subdomain_boundaries(tau, V, 8.0)
    assert t_12 > 0
    assert t_23 > t_12


def test_boundaries_fallback_gap_threshold():
    """Boundaries separated by < 5 % t_c should fall back (gap 3% of t_c)."""
    tau = np.linspace(0, 10, 10000)
    V = np.zeros_like(tau)
    t_12, t_23, _ = compute_subdomain_boundaries(tau, V, t_c=10.0)
    # Fallback gives 5% = 0.5 and 30% = 3.0
    assert t_23 - t_12 > 0.05 * 10.0


def test_boundaries_with_none_t_c():
    tau = np.linspace(0, 10, 100)
    V = -np.sin(tau * 2 * np.pi / 10) * 2.0
    t_12, t_23, t_end = compute_subdomain_boundaries(tau, V, None)
    assert abs(t_end - tau[-1]) < 1e-6


def test_boundaries_quantile_order():
    tau = np.linspace(0, 5, 500)
    V = np.ones(500)
    t_12, t_23, t_end = compute_subdomain_boundaries(tau, V, 4.0, fallback_quantiles=(0.2, 0.6))
    assert 0.5 < t_12 < 1.5
    assert 1.5 < t_23 < 3.5


# ------------------------------------------------------------------
# TemporalXPINN — per-subdomain
# ------------------------------------------------------------------

def test_xpinn_forward_subdomain():
    model = TemporalXPINN()
    tau = torch.linspace(0, 1, 10, dtype=torch.float64).reshape(-1, 1)
    for i in range(3):
        y, w = model.forward_subdomain(i, tau)
        assert y.shape == (10, 1)
        assert w.shape == (10, 1)


def test_xpinn_compute_r_u():
    model = TemporalXPINN()
    tau = torch.linspace(0, 1, 10, dtype=torch.float64).reshape(-1, 1)
    y, w, r, u = model.compute_r_u_subdomain(0, tau)
    assert r.shape == (10, 1)
    assert u.shape == (10, 1)
    assert torch.all(r > 0)


# ------------------------------------------------------------------
# Stitched forward
# ------------------------------------------------------------------

def test_forward_stitches_across_domains():
    model = TemporalXPINN()
    model.set_boundaries(3.0, 7.0, 10.0)
    tau = torch.linspace(0, 10, 100, dtype=torch.float64).reshape(-1, 1)
    y, w = model.forward(tau)
    assert y.shape == (100, 1)
    assert w.shape == (100, 1)
    # Points in D1 (< 3) should differ from D2 (3-7) because models are random
    y_d1 = y[tau.flatten() < 3.0]
    y_d2 = y[(tau.flatten() >= 3.0) & (tau.flatten() < 7.0)]
    # Just check shapes are correct
    assert len(y_d1) > 0
    assert len(y_d2) > 0


def test_compute_r_u_stitches():
    model = TemporalXPINN()
    model.set_boundaries(3.0, 7.0, 10.0)
    tau = torch.linspace(0, 10, 100, dtype=torch.float64).reshape(-1, 1)
    y, w, r, u = model.compute_r_u(tau)
    assert r.shape == (100, 1)
    assert u.shape == (100, 1)
    assert torch.all(r > 0)


def test_forward_without_boundaries_uses_model_0():
    model = TemporalXPINN()
    tau = torch.linspace(0, 1, 5, dtype=torch.float64).reshape(-1, 1)
    y, w = model.forward(tau)
    assert y.shape == (5, 1)


# ------------------------------------------------------------------
# Interface loss
# ------------------------------------------------------------------

def test_xpinn_interface_loss_zero_without_boundaries():
    model = TemporalXPINN()
    loss = model.interface_loss()
    assert float(loss) == 0.0


def test_xpinn_interface_loss_computes_with_boundaries():
    model = TemporalXPINN()
    model.set_boundaries(2.0, 5.0, 10.0)
    loss = model.interface_loss(n_points=5)
    assert float(loss.detach()) >= 0.0


def test_xpinn_interface_loss_small_when_models_aligned():
    model = TemporalXPINN()
    model.set_boundaries(2.0, 5.0, 10.0)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    loss = model.interface_loss(n_points=5)
    assert float(loss.detach()) < 1e-10


# ------------------------------------------------------------------
# Interface mismatch report
# ------------------------------------------------------------------

def test_mismatch_report_structure():
    model = TemporalXPINN()
    model.set_boundaries(2.0, 5.0, 10.0)
    report = model.interface_mismatch_report(n_points=5)
    assert "interface_12" in report
    assert "interface_23" in report
    assert "R_mismatch_rel" in report["interface_12"]
    assert "V_mismatch_rel" in report["interface_12"]


def test_mismatch_report_without_boundaries():
    model = TemporalXPINN()
    report = model.interface_mismatch_report()
    assert report == {}


def test_mismatch_report_zero_when_aligned():
    model = TemporalXPINN()
    model.set_boundaries(2.0, 5.0, 10.0)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    report = model.interface_mismatch_report(n_points=5)
    assert report["interface_12"]["R_mismatch_rel"] < 1e-10
    assert report["interface_12"]["V_mismatch_rel"] < 1e-10


# ------------------------------------------------------------------
# Boundaries & utilities
# ------------------------------------------------------------------

def test_xpinn_set_boundaries():
    model = TemporalXPINN()
    model.set_boundaries(1.0, 3.0, 10.0)
    assert model.boundaries == (1.0, 3.0, 10.0)


def test_xpinn_get_subdomain_range():
    model = TemporalXPINN()
    model.set_boundaries(2.0, 5.0, 10.0)
    assert model.get_subdomain_range(0) == (0.0, 2.0)
    assert model.get_subdomain_range(1) == (2.0, 5.0)
    assert model.get_subdomain_range(2) == (5.0, 10.0)


def test_xpinn_get_subdomain_range_no_boundaries():
    model = TemporalXPINN()
    assert model.get_subdomain_range(0) == (0.0, 0.0)


def test_xpinn_unequal_capacity():
    config = [
        {"hidden_dim": 16, "num_layers": 2},
        {"hidden_dim": 32, "num_layers": 3},
        {"hidden_dim": 64, "num_layers": 4},
    ]
    model = TemporalXPINN(subdomain_config=config)
    tau = torch.linspace(0, 1, 5, dtype=torch.float64).reshape(-1, 1)
    for i in range(3):
        y, w = model.forward_subdomain(i, tau)
        assert y.shape == (5, 1)


def test_subdomain_config_defaults():
    """Missing keys in config are filled with defaults."""
    config = [{"n_collocation": 100}, {}, {"lr": 5e-4}]
    model = TemporalXPINN(subdomain_config=config)
    c0 = model.get_subdomain_config(0)
    assert c0["hidden_dim"] == 64  # default
    assert c0["n_collocation"] == 100
    c2 = model.get_subdomain_config(2)
    assert c2["lr"] == 5e-4
    assert c2["num_layers"] == 4  # default
