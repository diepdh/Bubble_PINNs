import math

import numpy as np
from scipy.integrate import solve_ivp

from src.physics.dimensional_rp import reference_time_scale, rp_rhs
from src.physics.nondimensional_rp import (
    dimensional_to_nondimensional_params,
    ndrp_rhs,
)
from src.physics.transforms import (
    log_radius_forward,
    log_radius_inverse,
    log_radius_residual,
)


def _base_params() -> dict[str, float]:
    return {
        "rho": 1000.0,
        "mu": 0.001,
        "sigma": 0.072,
        "R0": 5.0e-5,
        "k": 1.4,
        "p0": 101325.0,
        "p_atm": 101325.0,
        "p_ref": 101325.0,
        "epsilon": 1.0e-4,
        "frequency_ratio": 1.0,
    }


def test_dimensional_equilibrium_residual_is_small():
    params = _base_params()
    params["p_infinity_override"] = params["p0"]
    rhs = rp_rhs(0.0, [params["R0"], 0.0], params)
    assert abs(rhs[0]) < 1.0e-14
    assert abs(rhs[1]) < 1.0e-10


def test_dimensional_and_nondimensional_trajectories_match():
    params = _base_params()
    ndparams = dimensional_to_nondimensional_params(params)
    t_star = reference_time_scale(params)
    velocity_scale = ndparams["velocity_scale"]
    initial_velocity = -2.5e-3
    initial_velocity_nd = initial_velocity / velocity_scale

    t_eval = np.linspace(0.0, 0.1 * t_star, 80)
    tau_eval = t_eval / t_star

    dim_sol = solve_ivp(
        lambda t, y: rp_rhs(t, y, params),
        (t_eval[0], t_eval[-1]),
        y0=[params["R0"], initial_velocity],
        t_eval=t_eval,
        rtol=1.0e-10,
        atol=1.0e-12,
    )
    nd_sol = solve_ivp(
        lambda tau, y: ndrp_rhs(tau, y, ndparams),
        (tau_eval[0], tau_eval[-1]),
        y0=[1.0, initial_velocity_nd],
        t_eval=tau_eval,
        rtol=1.0e-10,
        atol=1.0e-12,
    )

    assert dim_sol.success
    assert nd_sol.success

    radius_dim_to_nd = dim_sol.y[0] / params["R0"]
    velocity_dim_to_nd = dim_sol.y[1] / velocity_scale
    assert np.allclose(radius_dim_to_nd, nd_sol.y[0], rtol=1.0e-8, atol=1.0e-10)
    assert np.allclose(velocity_dim_to_nd, nd_sol.y[1], rtol=1.0e-8, atol=1.0e-10)


def test_log_radius_round_trip_is_machine_precision():
    radii = np.array([0.25, 0.8, 1.0, 1.75, 3.0], dtype=np.float64)
    reconstructed = np.array([log_radius_inverse(log_radius_forward(r)) for r in radii])
    assert np.max(np.abs(reconstructed - radii)) <= 10.0 * np.finfo(np.float64).eps


def test_log_radius_derivatives_match_finite_difference():
    tau = np.linspace(0.0, 1.0, 1001)
    dtau = tau[1] - tau[0]
    y = 0.2 * np.sin(1.3 * tau)
    w = 0.26 * np.cos(1.3 * tau)
    dw_dtau = -0.338 * np.sin(1.3 * tau)
    radius = np.exp(y)

    dr_fd = np.gradient(radius, dtau, edge_order=2)
    d2r_fd = np.gradient(dr_fd, dtau, edge_order=2)

    dr_formula = radius * w
    d2r_formula = radius * (dw_dtau + w * w)

    assert np.max(np.abs(dr_fd - dr_formula)) < 1.0e-4
    assert np.max(np.abs(d2r_fd - d2r_formula)) < 1.0e-3


def test_log_radius_residual_matches_nondimensional_rhs():
    params = _base_params()
    ndparams = dimensional_to_nondimensional_params(params)
    tau = 0.2
    radius_nd = 0.93
    velocity_nd = -0.04
    y = log_radius_forward(radius_nd)
    w = velocity_nd / radius_nd

    _, du_dtau = ndrp_rhs(tau, [radius_nd, velocity_nd], ndparams)
    dy_dtau = w
    dw_dtau = du_dtau / radius_nd - velocity_nd * velocity_nd / (radius_nd**2)

    f1, f2 = log_radius_residual(y, w, dy_dtau, dw_dtau, ndparams, tau=tau)
    assert abs(f1) < 1.0e-12
    assert abs(f2) < 1.0e-12
