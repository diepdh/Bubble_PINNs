"""Convergence helpers for the RP reference solver."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from src.numerical.solve_reference import solve_case


def run_convergence_study(
    params: Mapping[str, float],
    tolerances: Iterable[tuple[float, float]],
    method: str = "DOP853",
) -> list[dict[str, object]]:
    """Run the same case with multiple (rtol, atol) settings."""
    results: list[dict[str, object]] = []
    for rtol, atol in tolerances:
        case_params = dict(params)
        case_params["rtol"] = float(rtol)
        case_params["atol"] = float(atol)
        solved = solve_case(case_params, method=method)
        results.append(
            {
                "rtol": float(rtol),
                "atol": float(atol),
                "t_c": solved["t_c"],
                "R_min_event": solved["R_min_event"],
                "V_max": solved["V_max"],
                "solver_flags": list(solved["solver_flags"]),
                "method": method,
            }
        )
    return results
