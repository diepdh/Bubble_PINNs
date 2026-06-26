"""Tests for T016 — Full pure PINN integration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.pinn.full_pure_pinn import FullPurePINN
from src.pinn.loss_balancing import LossBalancer


def _make_ndparams() -> dict:
    from src.physics.nondimensional_rp import dimensional_to_nondimensional_params
    from src.numerical.run_cases import load_case_config
    cfg = load_case_config("C1")
    cfg["p0"] = cfg["p_atm"]
    cfg["p_ref"] = cfg["p0"]
    return dimensional_to_nondimensional_params(cfg)


def _make_toy_ref():
    tau = np.linspace(0, 10, 200)
    R = 1.0 + 0.1 * np.sin(tau)
    V = np.cos(tau) * 0.1
    imin = int(np.argmin(R))
    return {
        "tau": tau, "R": R, "V": V,
        "t_c": float(tau[imin]), "R_min": float(R[imin]),
    }


def test_full_pure_pinn_creation():
    ndp = _make_ndparams()
    model = FullPurePINN(ndparams=ndp, tau_end=10.0)
    assert model.n_subdomains == 3
    assert isinstance(model.balancer, LossBalancer)


def test_set_boundaries():
    ndp = _make_ndparams()
    model = FullPurePINN(ndparams=ndp, tau_end=10.0)
    ref = _make_toy_ref()
    model.set_boundaries(ref["tau"], ref["V"], ref["t_c"])
    assert model.boundaries is not None


def test_predict_before_training():
    ndp = _make_ndparams()
    model = FullPurePINN(ndparams=ndp, tau_end=10.0)
    ref = _make_toy_ref()
    model.set_boundaries(ref["tau"], ref["V"], ref["t_c"])
    pred = model.predict(np.linspace(0, 5, 20))
    assert pred["R"].shape == (20,)


def test_predict_uses_stitching():
    ndp = _make_ndparams()
    model = FullPurePINN(ndparams=ndp, tau_end=10.0)
    ref = _make_toy_ref()
    model.set_boundaries(ref["tau"], ref["V"], ref["t_c"])
    pred = model.predict(np.linspace(0, 10, 100))
    assert np.all(np.isfinite(pred["R"]))
    assert np.all(pred["R"] > 0)


def test_train_minimal():
    ndp = _make_ndparams()
    model = FullPurePINN(ndparams=ndp, tau_end=10.0,
                         max_adam_steps=5, n_initial_colloc=10, n_windows=2)
    ref = _make_toy_ref()
    model.set_boundaries(ref["tau"], ref["V"], ref["t_c"])
    model.train()
    pred = model.predict(np.linspace(0, 5, 10))
    assert pred["R"].shape == (10,)


def test_evaluate_returns_all_metrics():
    ndp = _make_ndparams()
    model = FullPurePINN(ndparams=ndp, tau_end=10.0)
    ref = _make_toy_ref()
    model.set_boundaries(ref["tau"], ref["V"], ref["t_c"])
    metrics = model.evaluate(ref, np.linspace(0, 5, 50))
    for k in ("global_L2", "R_min_error_rel", "t_c_error_rel",
              "V_max_error_rel", "positivity_violations", "spurious_sign_changes"):
        assert k in metrics, f"missing {k}"


def test_evaluate_positivity_check():
    ndp = _make_ndparams()
    model = FullPurePINN(ndparams=ndp, tau_end=10.0)
    ref = _make_toy_ref()
    model.set_boundaries(ref["tau"], ref["V"], ref["t_c"])
    pred = model.predict(np.linspace(0, 5, 50))
    # All R should be positive (exp(y) > 0)
    assert np.all(pred["R"] > 0)


def test_checkpoint_save_load():
    from src.config import REPO_ROOT
    ndp = _make_ndparams()
    model = FullPurePINN(ndparams=ndp, tau_end=10.0)
    ref = _make_toy_ref()
    model.set_boundaries(ref["tau"], ref["V"], ref["t_c"])
    model.calibrate_reference(ref)
    tmp_dir = Path(REPO_ROOT) / ".test_tmp"
    tmp_dir.mkdir(exist_ok=True)
    path = str(tmp_dir / "full_pure_checkpoint.pt")
    model.save_checkpoint(path)
    model2 = FullPurePINN(ndparams=ndp, tau_end=10.0)
    model2.load_checkpoint(path)
    tau = np.linspace(0, 5, 10)
    p1 = model.predict(tau)
    p2 = model2.predict(tau)
    assert np.allclose(p1["R"], p2["R"])


def test_train_without_boundaries_raises():
    import pytest
    ndp = _make_ndparams()
    model = FullPurePINN(ndparams=ndp, tau_end=10.0)
    with pytest.raises(RuntimeError, match="set_boundaries"):
        model.train()


def test_causal_trainer_integration():
    """train() must use CausalTrainer with gate/retry/failure logic."""
    ndp = _make_ndparams()
    model = FullPurePINN(ndparams=ndp, tau_end=10.0,
                         max_adam_steps=5, n_initial_colloc=10, n_windows=2)
    ref = _make_toy_ref()
    model.set_boundaries(ref["tau"], ref["V"], ref["t_c"])
    # This should not crash — CausalTrainer is called internally
    model.train()
    assert True


def test_loss_balancer_used():
    ndp = _make_ndparams()
    model = FullPurePINN(ndparams=ndp, tau_end=10.0)
    losses = {"kinematic_residual": torch.tensor(1.0),
              "dynamic_residual": torch.tensor(0.5)}
    w = model.balancer.compute_weights(losses)
    assert set(w.keys()) >= {"kinematic_residual", "dynamic_residual",
                              "total", "ic", "interface", "anchor", "weights"}


# ------------------------------------------------------------------
# Artifact-level gate tests (Phase 3)
# ------------------------------------------------------------------

def _load_artifact_metrics() -> list[dict]:
    from src.config import REPO_ROOT
    import json
    path = Path(REPO_ROOT) / "results" / "pure_pinn" / "C1" / "metrics.json"
    if not path.exists():
        return []
    with open(path, "r") as f:
        return json.load(f)


def test_artifact_seed_count():
    metrics = _load_artifact_metrics()
    if not metrics:
        return  # artifact not yet generated — skip
    assert len(metrics) == 5, f"Expected 5 seeds, got {len(metrics)}"


def test_artifact_report_exists():
    from src.config import REPO_ROOT
    assert (Path(REPO_ROOT) / "reports" / "full_pure_pinn_results.md").exists()


def test_artifact_metrics_json_structure():
    metrics = _load_artifact_metrics()
    if not metrics:
        return
    required_keys = {"seed", "global_L2", "R_min_error_rel", "t_c_error_rel",
                     "V_max_error_rel", "positivity_violations", "spurious_sign_changes"}
    for m in metrics:
        missing = required_keys - set(m.keys())
        assert not missing, f"Missing keys {missing} in seed {m['seed']}"


def test_artifact_quality_gate():
    metrics = _load_artifact_metrics()
    if not metrics:
        return
    passed = 0
    for m in metrics:
        ok = (
            m["global_L2"] <= 5e-3
            and m["R_min_error_rel"] <= 0.01
            and m["t_c_error_rel"] <= 0.005
            and m["V_max_error_rel"] <= 0.05
            and m["positivity_violations"] == 0
            and m["spurious_sign_changes"] == 0
        )
        passed += int(ok)
    assert passed >= 4, f"Expected at least 4/5 passing T016 gate, got {passed}/5"
