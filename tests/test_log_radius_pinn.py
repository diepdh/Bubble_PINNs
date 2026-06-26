"""Tests for T011 — Log-radius PINN with hard IC."""

from __future__ import annotations

import tempfile

import numpy as np
import torch

from src.pinn.log_radius_pinn import LogRadiusPINN, compute_G, log_radius_physics_loss


def test_log_radius_pinn_hard_ic_satisfied():
    model = LogRadiusPINN(hidden_dim=16, num_layers=3)
    tau = torch.zeros(1, 1, dtype=torch.float64)
    y, w = model(tau)
    y_val = float(y[0].detach())
    w_val = float(w[0].detach())
    assert abs(y_val - 0.0) < 1e-14, f"y(0) = {y_val}, expected 0"
    assert abs(w_val - 0.0) < 1e-14, f"w(0) = {w_val}, expected 0"


def test_log_radius_pinn_r_positive():
    model = LogRadiusPINN(hidden_dim=16, num_layers=3)
    tau = torch.linspace(0, 1, 100, dtype=torch.float64).reshape(-1, 1)
    y, w, r, u = model.compute_r_u(tau)
    assert torch.all(r > 0), "radius must be positive for all tau"
    assert r.dtype == torch.float64


def test_log_radius_pinn_forward_shapes():
    model = LogRadiusPINN(hidden_dim=16, num_layers=3)
    tau = torch.linspace(0, 1, 20, dtype=torch.float64).reshape(-1, 1)
    y, w = model(tau)
    assert y.shape == (20, 1)
    assert w.shape == (20, 1)


def test_log_radius_pinn_r_u_consistency():
    model = LogRadiusPINN(hidden_dim=16, num_layers=3)
    tau = torch.linspace(0, 1, 50, dtype=torch.float64).reshape(-1, 1)
    y, w, r, u = model.compute_r_u(tau)
    r_from_y = torch.exp(y)
    u_from_rw = r * w
    assert torch.allclose(r, r_from_y, atol=1e-15)
    assert torch.allclose(u, u_from_rw, atol=1e-15)


def test_compute_G_not_nan():
    ndparams = {
        "k": 1.0,
        "epsilon": 0.01,
        "frequency_ratio": 1.0,
        "p0_over_pref": 1.0,
        "patm_over_pref": 1.0,
        "surface_coeff": 2.88e-4,
        "viscous_coeff": 5.33e-3,
        "t_star": 5.0e-6,
        "velocity_scale": 10.0,
        "radius_scale": 5e-5,
        "p_ref": 101325.0,
    }
    tau = torch.linspace(0.01, 1, 10, dtype=torch.float64).reshape(-1, 1)
    y = torch.linspace(-1, 1, 10, dtype=torch.float64).reshape(-1, 1)
    w = torch.linspace(-1, 1, 10, dtype=torch.float64).reshape(-1, 1)
    G = compute_G(y, w, tau, ndparams)
    assert not torch.any(torch.isnan(G))
    assert not torch.any(torch.isinf(G))


def test_physics_loss_runs():
    model = LogRadiusPINN(hidden_dim=16, num_layers=3)
    tau = torch.linspace(0.01, 0.5, 20, dtype=torch.float64).reshape(-1, 1)
    ndparams = {
        "k": 1.0,
        "epsilon": 0.01,
        "frequency_ratio": 1.0,
        "p0_over_pref": 1.0,
        "patm_over_pref": 1.0,
        "surface_coeff": 2.88e-4,
        "viscous_coeff": 5.33e-3,
        "t_star": 5.0e-6,
        "velocity_scale": 10.0,
        "radius_scale": 5e-5,
        "p_ref": 101325.0,
    }
    loss, info = log_radius_physics_loss(model, tau, ndparams)
    assert float(loss.detach()) > 0
    assert "f1_max" in info
    assert "f2_max" in info


def test_no_negative_radius_across_grid():
    model = LogRadiusPINN(hidden_dim=16, num_layers=3)
    tau = torch.linspace(0, 2, 500, dtype=torch.float64).reshape(-1, 1)
    _, _, r, _ = model.compute_r_u(tau)
    assert torch.all(r > 0), "radius must be positive across entire test grid"


def test_compute_G_autograd_flows():
    """G must be differentiable wrt y, w through autograd graph."""
    ndparams = {
        "k": 1.0,
        "epsilon": 0.01,
        "frequency_ratio": 1.0,
        "p0_over_pref": 1.0,
        "patm_over_pref": 1.0,
        "surface_coeff": 2.88e-4,
        "viscous_coeff": 5.33e-3,
    }
    tau = torch.linspace(0.1, 1, 5, dtype=torch.float64).reshape(-1, 1)
    tau.requires_grad_(True)
    y = 0.5 * tau
    w = 0.1 * tau
    G = compute_G(y, w, tau, ndparams)
    loss = torch.sum(G)

    grad_y = torch.autograd.grad(loss, y, retain_graph=True, create_graph=True)[0]
    grad_w = torch.autograd.grad(loss, w, retain_graph=True, create_graph=True)[0]
    grad_tau = torch.autograd.grad(loss, tau)[0]

    assert grad_y is not None, "gradient through y must exist"
    assert not torch.any(torch.isnan(grad_y)), "nan in gradient wrt y"
    assert grad_w is not None, "gradient through w must exist"
    assert not torch.any(torch.isnan(grad_w)), "nan in gradient wrt w"
    assert grad_tau is not None, "gradient through tau must exist"
    assert not torch.any(torch.isnan(grad_tau)), "nan in gradient wrt tau"


def test_log_transform_improves_sharp_gradient():
    """Demonstrate log-transform helps for functions with sharp gradients.
    Target: y(t) = exp(-10t). Vanilla learns y(t) directly.
    Log-radius learns z(t) = log(y(t)) = -10t (linear, trivial).
    """
    from src.pinn.vanilla import VanillaPINN

    torch.manual_seed(42)
    t_train = torch.linspace(0, 1, 200, dtype=torch.float64).reshape(-1, 1)
    t_test = torch.linspace(0, 1, 500, dtype=torch.float64).reshape(-1, 1)
    y_true = torch.exp(-10.0 * t_train)

    # Vanilla PINN: learns y directly
    vanilla_net = VanillaPINN(hard_ic=False, hidden_dim=32, num_layers=3)
    opt_v = torch.optim.AdamW(vanilla_net.parameters(), lr=1e-2)
    for _ in range(1000):
        opt_v.zero_grad()
        y_pred, _ = vanilla_net(t_train)
        loss = torch.mean((y_pred - y_true) ** 2)
        loss.backward()
        opt_v.step()
    with torch.no_grad():
        y_van, _ = vanilla_net(t_test)
    l2_van = float(torch.sqrt(torch.mean((y_van - torch.exp(-10.0 * t_test)) ** 2)).detach())

    # Log-radius: learns z = log(y), predicts y = exp(z)
    log_net = LogRadiusPINN(hidden_dim=32, num_layers=3)
    opt_l = torch.optim.AdamW(log_net.parameters(), lr=1e-2)
    for _ in range(1000):
        opt_l.zero_grad()
        z, w_log = log_net.forward(t_train)
        y_pred = torch.exp(z)
        loss = torch.mean((y_pred - y_true) ** 2)
        loss.backward()
        opt_l.step()
    with torch.no_grad():
        z_test, _ = log_net.forward(t_test)
        y_log = torch.exp(z_test)
    l2_log = float(torch.sqrt(torch.mean((y_log - torch.exp(-10.0 * t_test)) ** 2)).detach())

    print(f"\n  Sharp-gradient ODE (y=exp(-10t)) comparison:")
    print(f"    Vanilla L2: {l2_van:.6e}")
    print(f"    Log-radius L2: {l2_log:.6e}")

    assert l2_log < l2_van, (
        f"Log-radius should outperform vanilla on exp(-10t), "
        f"got vanilla L2={l2_van:.6e}, log L2={l2_log:.6e}"
    )
