"""Dimensional Rayleigh-Plesset dynamics."""

from __future__ import annotations

import math
from typing import Mapping


def _get_required(params: Mapping[str, float], key: str) -> float:
    if key not in params:
        raise KeyError(f"Missing required parameter: {key}")
    return float(params[key])


def reference_time_scale(params: Mapping[str, float]) -> float:
    """Return t* = R0 * sqrt(rho / p_ref)."""
    rho = _get_required(params, "rho")
    r0 = _get_required(params, "R0")
    p_ref = float(params.get("p_ref", params.get("p0", params.get("p_atm", 0.0))))
    if p_ref <= 0.0:
        raise ValueError("p_ref must be positive.")
    return r0 * math.sqrt(rho / p_ref)


def driving_pressure(t: float, params: Mapping[str, float]) -> float:
    """Acoustic forcing with phase chosen so p_infinity(0) = p_atm."""
    if "p_infinity_override" in params:
        return float(params["p_infinity_override"])

    p_atm = _get_required(params, "p_atm")
    epsilon = float(params.get("epsilon", 0.0))
    frequency_ratio = float(params.get("frequency_ratio", 1.0))
    omega = frequency_ratio / reference_time_scale(params)
    return p_atm * (1.0 - epsilon * math.sin(omega * t))


def gas_pressure(radius: float, params: Mapping[str, float]) -> float:
    """Polytropic gas pressure shifted so equilibrium holds at R = R0."""
    if radius <= 0.0:
        raise ValueError("radius must stay positive.")

    r0 = _get_required(params, "R0")
    k = _get_required(params, "k")
    p0 = _get_required(params, "p0")
    sigma = float(params.get("sigma", 0.0))
    return (p0 + 2.0 * sigma / r0) * (r0 / radius) ** (3.0 * k)


def rp_rhs(t: float, state: tuple[float, float] | list[float], params: Mapping[str, float]) -> list[float]:
    """Return [dR/dt, dV/dt] for the dimensional RP equation."""
    radius = float(state[0])
    velocity = float(state[1])
    if radius <= 0.0:
        raise ValueError("radius must stay positive.")

    rho = _get_required(params, "rho")
    sigma = float(params.get("sigma", 0.0))
    mu = float(params.get("mu", 0.0))

    pressure_balance = (
        gas_pressure(radius, params)
        - driving_pressure(t, params)
        - 2.0 * sigma / radius
        - 4.0 * mu * velocity / radius
    )
    acceleration = (pressure_balance / rho - 1.5 * velocity * velocity) / radius
    return [velocity, acceleration]
