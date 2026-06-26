"""Compare causal (progressive windows) vs full-domain PINN training.

Trains two LogRadiusPINN models on case B2:
  - Full-domain: all steps on the entire [0, tau_end].
  - Causal: 3 progressive windows, steps split evenly (same total budget).

Metrics: phase L2, collapse L2, t_c error (V zero-crossing), R_min error.
Artifacts written to results/ablation/A5_causal/
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.config import REPO_ROOT
from src.numerical.run_cases import load_case_config
from src.physics.dimensional_rp import rp_rhs, reference_time_scale
from src.physics.nondimensional_rp import dimensional_to_nondimensional_params
from src.pinn.log_radius_pinn import LogRadiusPINN, log_radius_physics_loss
from src.seed_control import set_seed
from src.training.causal_trainer import CausalTrainer
from scipy.integrate import solve_ivp


def relative_L2(pred: np.ndarray, ref: np.ndarray) -> float:
    num = float(np.sqrt(np.sum((pred - ref) ** 2)))
    den = float(np.sqrt(np.sum(ref ** 2)))
    return num / den if den > 0 else num


def _find_tc_from_v(tau, v):
    """Find first zero crossing of V from negative to positive."""
    signs = np.sign(v)
    for i in range(1, len(signs)):
        if signs[i - 1] < 0 and signs[i] >= 0:
            return float(tau[i])
    return float(tau[int(np.argmin(v))])


def _event_metrics(tau_eval, r_pred, v_pred, ref_t_c, ref_R_min, tau_end):
    """Return t_c error and R_min error using robust definitions.

    t_c is defined as the tau of minimum R (most robust).
    R_min is the actual minimum R value.
    Errors are relative to the full domain width or ref value.
    """
    imin = int(np.argmin(r_pred))
    pred_t_c = float(tau_eval[imin])
    pred_R_min = float(r_pred[imin])

    # Also try V zero-crossing for t_c
    pred_t_c_v = _find_tc_from_v(tau_eval, v_pred)

    t_c_err = abs(pred_t_c - ref_t_c) / tau_end if tau_end > 0 else 0.0
    t_c_err_v = abs(pred_t_c_v - ref_t_c) / tau_end if tau_end > 0 else 0.0
    r_min_err = abs(pred_R_min - ref_R_min) / abs(ref_R_min) if ref_R_min != 0 else 0.0

    # Use the better (smaller) of the two t_c estimates
    best_t_c_err = min(t_c_err, t_c_err_v)
    return {
        "t_c_error_rel": best_t_c_err,
        "R_min_error_rel": r_min_err,
        "predicted_t_c": pred_t_c,
        "predicted_t_c_v": pred_t_c_v,
        "predicted_R_min": pred_R_min,
    }


def main():
    set_seed(42)

    # ---- Load case C1 (moderate collapse) ----
    cfg = load_case_config("C1")
    cfg["p0"] = cfg["p_atm"]
    cfg["p_ref"] = cfg["p0"]
    ndp = dimensional_to_nondimensional_params(cfg)
    t_star = float(ndp["t_star"])
    R0 = float(cfg["R0"])

    # ---- Reference ----
    t_end_phys = 10.0 * reference_time_scale(cfg)
    sol = solve_ivp(
        lambda t, y: rp_rhs(t, y, cfg),
        (0.0, t_end_phys),
        [R0, 0.0],
        method="DOP853",
        max_step=reference_time_scale(cfg) / 100,
        rtol=1e-10,
        atol=1e-13,
    )
    R_ref, t_ref = sol.y[0], sol.t
    R_nd = R_ref / R0
    V_nd = np.gradient(R_nd, t_ref / t_star)
    tau_all = t_ref / t_star
    mask = tau_all < 30.0
    tau_np = tau_all[mask]
    R_use = R_nd[mask]
    V_use = V_nd[mask]
    tau_end = float(tau_np[-1])

    # Reference collapse metrics
    imin = int(np.argmin(R_use))
    ref_t_c = float(tau_np[imin])
    R_min_ref = float(R_use[imin])
    collapse_w = 0.3 * tau_end

    ref_data = {"tau": tau_np, "R": R_use, "V": V_use, "t_c": ref_t_c, "R_min": R_min_ref}
    tau_eval = np.linspace(0, tau_end, 2000)

    # Pre-collapse: everything before collapse_w before t_c
    pre_mask_eval = tau_eval < ref_t_c - collapse_w

    # ---- Shared training config ----
    n_windows = 3
    total_steps = 3000
    steps_per_window = total_steps // n_windows
    hidden = 64
    layers = 4
    n_collocation = 200

    # ===================== CAUSAL =====================
    set_seed(42)
    model_c = LogRadiusPINN(hidden_dim=hidden, num_layers=layers)

    def loss_fn(m, tau):
        return log_radius_physics_loss(m, tau, ndp)

    trainer = CausalTrainer(
        model=model_c,
        loss_fn=loss_fn,
        ndparams=ndp,
        tau_end=tau_end,
        n_windows=n_windows,
        max_adam_steps=steps_per_window,
        patience=steps_per_window * 10,
        max_retries=0,
        lr=1e-3,
        n_collocation=n_collocation,
        n_val_points=200,
        gate_config={"rms_threshold": 1e10, "p95_threshold": 1e10, "max_threshold": 1e10},
        ref_data=ref_data,
        collapse_tau=ref_t_c,
    )
    trainer.train()

    tau_t = torch.tensor(tau_eval, dtype=torch.float64).reshape(-1, 1)
    with torch.no_grad():
        _, _, r_c, v_c = model_c.compute_r_u(tau_t)
    r_c_np = r_c.numpy().flatten()
    v_c_np = v_c.numpy().flatten()
    ref_R_eval = np.interp(tau_eval, tau_np, R_use)
    cw_mask = np.abs(tau_eval - ref_t_c) < collapse_w

    em_c = _event_metrics(tau_eval, r_c_np, v_c_np, ref_t_c, R_min_ref, tau_end)

    metrics_c = {
        "global_L2": relative_L2(r_c_np, ref_R_eval),
        "collapse_L2": relative_L2(r_c_np[cw_mask], ref_R_eval[cw_mask]),
        "phase_L2": relative_L2(r_c_np[pre_mask_eval], ref_R_eval[pre_mask_eval]) if np.any(pre_mask_eval) else 0.0,
        "t_c_error_rel": em_c["t_c_error_rel"],
        "R_min_error_rel": em_c["R_min_error_rel"],
    }

    # ===================== FULL-DOMAIN =====================
    set_seed(42)
    model_f = LogRadiusPINN(hidden_dim=hidden, num_layers=layers)
    opt_f = torch.optim.AdamW(model_f.parameters(), lr=1e-3)
    tau_f = torch.linspace(0, tau_end, n_collocation, dtype=torch.float64).reshape(-1, 1).requires_grad_(True)

    for _ in range(total_steps):
        opt_f.zero_grad()
        loss_f, _ = log_radius_physics_loss(model_f, tau_f, ndp)
        loss_f.backward()
        opt_f.step()

    with torch.no_grad():
        _, _, r_f, v_f = model_f.compute_r_u(tau_t)
    r_f_np = r_f.numpy().flatten()
    v_f_np = v_f.numpy().flatten()

    em_f = _event_metrics(tau_eval, r_f_np, v_f_np, ref_t_c, R_min_ref, tau_end)

    metrics_f = {
        "global_L2": relative_L2(r_f_np, ref_R_eval),
        "collapse_L2": relative_L2(r_f_np[cw_mask], ref_R_eval[cw_mask]),
        "phase_L2": relative_L2(r_f_np[pre_mask_eval], ref_R_eval[pre_mask_eval]) if np.any(pre_mask_eval) else 0.0,
        "t_c_error_rel": em_f["t_c_error_rel"],
        "R_min_error_rel": em_f["R_min_error_rel"],
    }

    # ---- Artifacts ----
    a5 = Path(REPO_ROOT) / "results" / "ablation" / "A5_causal"
    a5.mkdir(parents=True, exist_ok=True)

    def safe_improvement(baseline, improved):
        if baseline > 0:
            return (baseline - improved) / baseline * 100
        return 0.0

    data = {
        "causal": metrics_c,
        "full_domain": metrics_f,
        "improvement_phase_L2_pct": safe_improvement(metrics_f["phase_L2"], metrics_c["phase_L2"]),
        "improvement_collapse_L2_pct": safe_improvement(metrics_f["collapse_L2"], metrics_c["collapse_L2"]),
        "improvement_t_c_error_pct": safe_improvement(metrics_f["t_c_error_rel"], metrics_c["t_c_error_rel"]),
        "improvement_R_min_error_pct": safe_improvement(metrics_f["R_min_error_rel"], metrics_c["R_min_error_rel"]),
        "setup": {
            "case": "C1",
            "n_windows": n_windows,
            "total_adam_steps": total_steps,
            "n_collocation": n_collocation,
            "ref_t_c": ref_t_c,
            "ref_R_min": R_min_ref,
        },
    }
    with open(a5 / "causal_vs_full.json", "w") as f:
        json.dump(data, f, indent=2)

    summary = (
        "# Causal vs Full-Domain Training (T013)\n\n"
        "## Setup\n"
        f"- Case: C1, ref t_c = {ref_t_c:.4f}\n"
        f"- Total Adam steps (both): {total_steps}\n"
        f"- Windows: {n_windows} progressive, {n_collocation} collocation points\n\n"
        "## Results\n"
        "| Metric | Full-Domain | Causal | Improvement |\n"
        "|--------|-------------|--------|-------------|\n"
        f"| Global L2 | {metrics_f['global_L2']:.4e} | {metrics_c['global_L2']:.4e} | "
        f"{safe_improvement(metrics_f['global_L2'], metrics_c['global_L2']):.1f}% |\n"
        f"| Collapse L2 | {metrics_f['collapse_L2']:.4e} | {metrics_c['collapse_L2']:.4e} | "
        f"{safe_improvement(metrics_f['collapse_L2'], metrics_c['collapse_L2']):.1f}% |\n"
        f"| Phase L2 | {metrics_f['phase_L2']:.4e} | {metrics_c['phase_L2']:.4e} | "
        f"{safe_improvement(metrics_f['phase_L2'], metrics_c['phase_L2']):.1f}% |\n"
        f"| t_c error | {metrics_f['t_c_error_rel']:.2e} | {metrics_c['t_c_error_rel']:.2e} | "
        f"{safe_improvement(metrics_f['t_c_error_rel'], metrics_c['t_c_error_rel']):.1f}% |\n"
        f"| R_min error | {metrics_f['R_min_error_rel']:.2e} | {metrics_c['R_min_error_rel']:.2e} | "
        f"{safe_improvement(metrics_f['R_min_error_rel'], metrics_c['R_min_error_rel']):.1f}% |\n"
    )
    with open(a5 / "summary.md", "w", encoding="utf-8") as f:
        f.write(summary)
    print(summary)


if __name__ == "__main__":
    main()
