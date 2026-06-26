"""Reference ODE solver for the dimensional Rayleigh-Plesset equation."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.integrate import solve_ivp

from src.physics.dimensional_rp import driving_pressure, reference_time_scale, rp_rhs
from src.numerical.events import collapse_event, radius_guard_event, rebound_event


def _normalize_params(params: Mapping[str, float]) -> dict[str, float]:
    normalized = {key: float(value) for key, value in params.items()}
    normalized.setdefault("p0", normalized.get("p_atm", 101325.0))
    normalized.setdefault("p_ref", normalized["p0"])
    normalized.setdefault("eta_R", 1.0e-4)
    normalized.setdefault("frequency_ratio", 1.0)
    normalized.setdefault("epsilon", 0.0)
    normalized.setdefault("c_l", 1500.0)
    normalized.setdefault("V0", -0.1)
    normalized.setdefault("t_end", 20.0 * reference_time_scale(normalized))
    normalized.setdefault("max_step", reference_time_scale(normalized) / 100.0)
    return normalized


def _collapse_metadata(solution, radius: np.ndarray, velocity: np.ndarray) -> tuple[float | None, float]:
    if solution.t_events[0].size > 0:
        return float(solution.t_events[0][0]), float(solution.y_events[0][0][0])
    return None, float(np.min(radius))


def solve_case(params: Mapping[str, float], method: str = "DOP853") -> dict[str, object]:
    """Solve one dimensional RP case and return a reviewable metadata bundle."""
    normalized = _normalize_params(params)
    initial_state = [normalized["R0"], normalized["V0"]]
    solution = solve_ivp(
        lambda t, y: rp_rhs(t, y, normalized),
        (0.0, normalized["t_end"]),
        y0=initial_state,
        method=method,
        max_step=normalized["max_step"],
        rtol=float(normalized.get("rtol", 1.0e-9)),
        atol=float(normalized.get("atol", 1.0e-12)),
        events=[
            collapse_event(normalized),
            radius_guard_event(normalized),
            rebound_event(normalized),
        ],
    )
    if not solution.success:
        raise RuntimeError(f"Reference solve failed: {solution.message}")

    radius = np.asarray(solution.y[0], dtype=np.float64)
    velocity = np.asarray(solution.y[1], dtype=np.float64)
    time = np.asarray(solution.t, dtype=np.float64)

    solver_flags: list[str] = []
    guard_triggered = solution.t_events[1].size > 0
    if guard_triggered:
        solver_flags.append("RADIUS_GUARD_TRIGGERED")
    if solution.t_events[0].size > 0:
        solver_flags.append("COLLAPSE_EVENT")
    if solution.t_events[2].size > 0:
        solver_flags.append("REBOUND_EVENT")

    t_c, r_min_event = _collapse_metadata(solution, radius, velocity)
    if guard_triggered and (t_c is None or float(solution.t_events[1][0]) <= t_c):
        t_c = None
        r_min_event = float(solution.y_events[1][0][0])

    mw_max = float(np.max(np.abs(velocity) / normalized["c_l"]))
    return {
        "t": time,
        "R": radius,
        "V": velocity,
        "t_c": t_c,
        "R_min_event": r_min_event,
        "V_max": float(np.max(np.abs(velocity))),
        "solver_flags": solver_flags,
        "M_w_max": mw_max,
        "forcing_p_infinity_t0": driving_pressure(0.0, normalized),
        "method": method,
        "success": bool(solution.success),
        "message": solution.message,
    }
