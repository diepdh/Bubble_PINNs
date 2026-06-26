"""Cross-validation between SciPy reference solvers."""

from __future__ import annotations

from collections.abc import Mapping

from src.numerical.solve_reference import solve_case


def crosscheck(params: Mapping[str, float]) -> dict[str, object]:
    """Compare DOP853 and Radau collapse times and return a gate verdict."""
    dop853 = solve_case(params, method="DOP853")
    radau = solve_case(params, method="Radau")

    tc_dop = dop853["t_c"]
    tc_rad = radau["t_c"]
    if tc_dop is None or tc_rad is None:
        relative_difference = float("inf")
    else:
        relative_difference = abs(float(tc_dop) - float(tc_rad)) / max(abs(float(tc_dop)), abs(float(tc_rad)))

    threshold = 1.0e-4 if float(params.get("epsilon", 0.0)) >= 0.1 else 1.0e-5
    return {
        "dop853": dop853,
        "radau": radau,
        "relative_t_c_difference": relative_difference,
        "threshold": threshold,
        "status": "PASS" if relative_difference <= threshold else "FAIL",
    }
