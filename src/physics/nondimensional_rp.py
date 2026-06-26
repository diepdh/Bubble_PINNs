"""Nondimensional Rayleigh-Plesset dynamics."""

from __future__ import annotations

import math
from typing import Mapping

from src.physics.dimensional_rp import reference_time_scale


def dimensional_to_nondimensional_params(params: Mapping[str, float]) -> dict[str, float]:
    """Build the nondimensional parameter set used by ndrp_rhs."""
    rho = float(params["rho"])
    r0 = float(params["R0"])
    p0 = float(params["p0"])
    p_atm = float(params["p_atm"])
    sigma = float(params.get("sigma", 0.0))
    mu = float(params.get("mu", 0.0))
    k = float(params["k"])
    p_ref = float(params.get("p_ref", p0))
    if p_ref <= 0.0:
        raise ValueError("p_ref must be positive.")

    velocity_scale = math.sqrt(p_ref / rho)
    return {
        "k": k,
        "epsilon": float(params.get("epsilon", 0.0)),
        "frequency_ratio": float(params.get("frequency_ratio", 1.0)),
        "p0_over_pref": p0 / p_ref,
        "patm_over_pref": p_atm / p_ref,
        "surface_coeff": 2.0 * sigma / (r0 * p_ref),
        "viscous_coeff": 4.0 * mu / (r0 * math.sqrt(rho * p_ref)),
        "t_star": reference_time_scale(params),
        "velocity_scale": velocity_scale,
        "radius_scale": r0,
        "p_ref": p_ref,
    }


def pressure_at_tau(tau: float, ndparams: Mapping[str, float]) -> float:
    patm_over_pref = float(ndparams["patm_over_pref"])
    epsilon = float(ndparams.get("epsilon", 0.0))
    frequency_ratio = float(ndparams.get("frequency_ratio", 1.0))
    return patm_over_pref * (1.0 - epsilon * math.sin(frequency_ratio * tau))


def gas_pressure_nd(radius_nd: float, ndparams: Mapping[str, float]) -> float:
    if radius_nd <= 0.0:
        raise ValueError("radius_nd must stay positive.")
    p0_over_pref = float(ndparams["p0_over_pref"])
    surface_coeff = float(ndparams.get("surface_coeff", 0.0))
    k = float(ndparams["k"])
    return (p0_over_pref + surface_coeff) * radius_nd ** (-3.0 * k)


def ndrp_rhs(
    tau: float,
    state: tuple[float, float] | list[float],
    ndparams: Mapping[str, float],
) -> list[float]:
    """Return [dr/dtau, du/dtau] with r = R/R0 and u = dr/dtau."""
    radius_nd = float(state[0])
    velocity_nd = float(state[1])
    if radius_nd <= 0.0:
        raise ValueError("radius_nd must stay positive.")

    surface_coeff = float(ndparams.get("surface_coeff", 0.0))
    viscous_coeff = float(ndparams.get("viscous_coeff", 0.0))

    pressure_balance_nd = (
        gas_pressure_nd(radius_nd, ndparams)
        - pressure_at_tau(tau, ndparams)
        - surface_coeff / radius_nd
        - viscous_coeff * velocity_nd / radius_nd
    )
    acceleration_nd = (pressure_balance_nd - 1.5 * velocity_nd * velocity_nd) / radius_nd
    return [velocity_nd, acceleration_nd]
