"""Log-radius transforms for collapse-aware PINNs."""

from __future__ import annotations

import math
from typing import Mapping

from src.physics.nondimensional_rp import gas_pressure_nd, pressure_at_tau


def log_radius_forward(radius_nd: float) -> float:
    if radius_nd <= 0.0:
        raise ValueError("radius_nd must stay positive.")
    return math.log(radius_nd)


def log_radius_inverse(log_radius: float) -> float:
    return math.exp(log_radius)


def log_radius_residual(
    y: float,
    w: float,
    dy_dtau: float,
    dw_dtau: float,
    ndparams: Mapping[str, float],
    tau: float = 0.0,
) -> list[float]:
    """Return the residuals [f1, f2] in log-radius coordinates."""
    radius_nd = log_radius_inverse(y)
    surface_coeff = float(ndparams.get("surface_coeff", 0.0))
    viscous_coeff = float(ndparams.get("viscous_coeff", 0.0))

    pressure_balance_nd = (
        gas_pressure_nd(radius_nd, ndparams)
        - pressure_at_tau(tau, ndparams)
        - surface_coeff / radius_nd
        - viscous_coeff * w
    )
    f1 = dy_dtau - w
    f2 = dw_dtau - (pressure_balance_nd / (radius_nd * radius_nd) - 2.5 * w * w)
    return [f1, f2]
