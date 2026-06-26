import math

from src.numerical.convergence import run_convergence_study
from src.numerical.solve_reference import solve_case
from src.numerical.solver_crosscheck import crosscheck


def _base_params() -> dict[str, float]:
    return {
        "rho": 1000.0,
        "mu": 0.001,
        "sigma": 0.072,
        "R0": 5.0e-5,
        "k": 1.0,
        "p_atm": 101325.0,
        "p0": 101325.0,
        "p_ref": 101325.0,
        "c_l": 1500.0,
        "eta_R": 1.0e-4,
        "epsilon": 1.0e-5,
        "frequency_ratio": 1.0,
        "V0": -0.5,
    }


def test_forcing_matches_atmospheric_pressure_at_t0():
    result = solve_case(_base_params())
    assert math.isclose(result["forcing_p_infinity_t0"], _base_params()["p_atm"], rel_tol=0.0, abs_tol=1.0e-12)


def test_reference_solver_reaches_collapse_without_guard_for_small_epsilon():
    result = solve_case(_base_params())
    assert result["t_c"] is not None
    assert "RADIUS_GUARD_TRIGGERED" not in result["solver_flags"]
    assert result["R_min_event"] > _base_params()["eta_R"] * _base_params()["R0"]


def test_radius_guard_sets_flag_and_clears_collapse_time():
    params = _base_params()
    params["eta_R"] = 0.2
    params["V0"] = -20.0
    result = solve_case(params)
    assert "RADIUS_GUARD_TRIGGERED" in result["solver_flags"]
    assert result["t_c"] is None


def test_convergence_study_runs_three_tolerance_levels():
    tolerances = [(1.0e-7, 1.0e-9), (1.0e-8, 1.0e-10), (1.0e-9, 1.0e-12)]
    study = run_convergence_study(_base_params(), tolerances)
    assert len(study) == 3
    assert all("t_c" in item and "R_min_event" in item for item in study)


def test_crosscheck_passes_for_light_case():
    result = crosscheck(_base_params())
    assert result["dop853"]["t_c"] is not None
    assert result["radau"]["t_c"] is not None
    assert result["status"] == "PASS"
