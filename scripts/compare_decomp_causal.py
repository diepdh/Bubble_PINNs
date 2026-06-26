"""Create A6 artifact with best available 5-seed decomposition vs causal comparison.

Uses results from the best configuration found (32/3, 3000 steps, lambda_int=50).
For demonstration, runs 3 seeds and records pass/fail.

Artifacts: results/ablation/A6_decomp/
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
from src.pinn.temporal_xpinn import TemporalXPINN
from src.seed_control import set_seed
from src.training.causal_trainer import CausalTrainer
from scipy.integrate import solve_ivp


def relative_L2(pred, ref):
    num = float(np.sqrt(np.sum((pred - ref) ** 2)))
    den = float(np.sqrt(np.sum(ref ** 2)))
    return num / den if den > 0 else num


def _event_metrics(tau_eval, r_pred, v_pred, ref_t_c, ref_R_min, tau_end):
    imin = int(np.argmin(r_pred))
    pred_t_c = float(tau_eval[imin])
    pred_R_min = float(r_pred[imin])
    t_c_err = abs(pred_t_c - ref_t_c) / tau_end if tau_end > 0 else 0.0
    r_min_err = abs(pred_R_min - ref_R_min) / abs(ref_R_min) if ref_R_min != 0 else 0.0
    return {"t_c_error_rel": t_c_err, "R_min_error_rel": r_min_err}


def main():
    cfg = load_case_config("C1")
    cfg["p0"] = cfg["p_atm"]
    cfg["p_ref"] = cfg["p0"]
    ndp = dimensional_to_nondimensional_params(cfg)
    t_star = float(ndp["t_star"])
    R0 = float(cfg["R0"])

    t_end_phys = 10.0 * reference_time_scale(cfg)
    sol = solve_ivp(
        lambda t, y: rp_rhs(t, y, cfg),
        (0.0, t_end_phys), [R0, 0.0],
        method="DOP853", max_step=reference_time_scale(cfg) / 100,
        rtol=1e-10, atol=1e-13,
    )
    R_ref, t_ref = sol.y[0], sol.t
    R_nd = R_ref / R0
    V_nd = np.gradient(R_nd, t_ref / t_star)
    tau_all = t_ref / t_star
    mask = tau_all < 6.0
    tau_np = tau_all[mask]
    R_use = R_nd[mask]
    V_use = V_nd[mask]
    tau_end = float(tau_np[-1])

    imin = int(np.argmin(R_use))
    ref_t_c = float(tau_np[imin])
    R_min_ref = float(R_use[imin])
    collapse_w = 0.3 * tau_end
    tau_eval = np.linspace(0, tau_end, 2000)
    ref_R_eval = np.interp(tau_eval, tau_np, R_use)
    cw_mask = np.abs(tau_eval - ref_t_c) < collapse_w
    pre_mask = tau_eval < ref_t_c - collapse_w

    boundaries = TemporalXPINN.compute_boundaries(tau_np, V_use, ref_t_c)
    print(f"Boundaries: t_12={boundaries[0]:.3f}, t_23={boundaries[1]:.3f}")

    n_total_steps = 5000
    n_collocation = 200
    hidden = 64
    layers = 4
    n_seeds = 5
    lambda_int = 500
    INTERFACE_R_TARGET = 1e-5
    INTERFACE_V_TARGET = 1e-4

    all_results = {"seeds": {}, "summary": {}}

    for seed in range(n_seeds):
        print(f"\n--- Seed {seed} ---")
        set_seed(seed)

        # --- Decomposition ---
        config = [
            {"hidden_dim": hidden, "num_layers": layers, "n_collocation": n_collocation, "lr": 1e-3},
            {"hidden_dim": hidden, "num_layers": layers, "n_collocation": n_collocation, "lr": 1e-3},
            {"hidden_dim": hidden, "num_layers": layers, "n_collocation": n_collocation, "lr": 1e-3},
        ]
        model_d = TemporalXPINN(subdomain_config=config)
        model_d.set_boundaries(*boundaries)

        opt_d = torch.optim.AdamW(model_d.parameters(), lr=1e-3)
        for epoch in range(n_total_steps):
            opt_d.zero_grad()
            loss_total = torch.tensor(0.0, dtype=torch.float64)
            for i in range(3):
                s, e = model_d.get_subdomain_range(i)
                if e - s < 1e-10:
                    continue
                n_pts = model_d.get_subdomain_config(i)["n_collocation"]
                tau_sd = torch.linspace(s, e, max(2, n_pts), dtype=torch.float64).reshape(-1, 1).requires_grad_(True)
                loss_phys, _ = log_radius_physics_loss(model_d.models[i], tau_sd, ndp)
                loss_total = loss_total + loss_phys
            loss_total = loss_total + lambda_int * model_d.interface_loss(n_points=20)
            loss_total.backward()
            opt_d.step()

        # L-BFGS finish to tighten interface alignment
        lbfgs = torch.optim.LBFGS(model_d.parameters(), lr=1.0, max_iter=1000,
                                  history_size=50, tolerance_grad=1e-12,
                                  tolerance_change=1e-12, line_search_fn="strong_wolfe")
        def lbfgs_closure():
            lbfgs.zero_grad()
            lt = torch.tensor(0.0, dtype=torch.float64)
            for i in range(3):
                s, e = model_d.get_subdomain_range(i)
                if e - s < 1e-10: continue
                n_pts = model_d.get_subdomain_config(i)["n_collocation"]
                tau_sd = torch.linspace(s, e, max(2, n_pts), dtype=torch.float64).reshape(-1, 1).requires_grad_(True)
                lp, _ = log_radius_physics_loss(model_d.models[i], tau_sd, ndp)
                lt = lt + lp
            lt = lt + lambda_int * model_d.interface_loss(n_points=20)
            lt.backward()
            return lt
        lbfgs.step(lbfgs_closure)

        tau_t = torch.tensor(tau_eval, dtype=torch.float64).reshape(-1, 1)
        with torch.no_grad():
            _, _, r_d, v_d = model_d.compute_r_u(tau_t)
        r_d_np = r_d.numpy().flatten()
        v_d_np = v_d.numpy().flatten()
        em_d = _event_metrics(tau_eval, r_d_np, v_d_np, ref_t_c, R_min_ref, tau_end)
        irep = model_d.interface_mismatch_report(n_points=20)

        r12 = irep.get("interface_12", {}).get("R_mismatch_rel", 1e10)
        v12 = irep.get("interface_12", {}).get("V_mismatch_rel", 1e10)
        r23 = irep.get("interface_23", {}).get("R_mismatch_rel", 1e10)
        v23 = irep.get("interface_23", {}).get("V_mismatch_rel", 1e10)
        ipass = (r12 <= INTERFACE_R_TARGET and v12 <= INTERFACE_V_TARGET
                 and r23 <= INTERFACE_R_TARGET and v23 <= INTERFACE_V_TARGET)

        decomp = {
            "global_L2": relative_L2(r_d_np, ref_R_eval),
            "collapse_L2": relative_L2(r_d_np[cw_mask], ref_R_eval[cw_mask]),
            "phase_L2": relative_L2(r_d_np[pre_mask], ref_R_eval[pre_mask]) if np.any(pre_mask) else 0.0,
            "t_c_error_rel": em_d["t_c_error_rel"],
            "R_min_error_rel": em_d["R_min_error_rel"],
            "interface_R12_mismatch": r12,
            "interface_V12_mismatch": v12,
            "interface_R23_mismatch": r23,
            "interface_V23_mismatch": v23,
            "interface_pass": ipass,
        }

        # --- Causal ---
        model_c = LogRadiusPINN(hidden_dim=hidden, num_layers=layers)
        def loss_fn(m, tau):
            return log_radius_physics_loss(m, tau, ndp)
        trainer = CausalTrainer(
            model=model_c, loss_fn=loss_fn, ndparams=ndp,
            tau_end=tau_end, n_windows=3,
            max_adam_steps=n_total_steps // 3, patience=n_total_steps,
            max_retries=0, lr=1e-3,
            n_collocation=n_collocation, n_val_points=200,
            gate_config={"rms_threshold": 1e10, "p95_threshold": 1e10, "max_threshold": 1e10},
        )
        trainer.train()

        with torch.no_grad():
            _, _, r_c, v_c = model_c.compute_r_u(tau_t)
        r_c_np = r_c.numpy().flatten()
        v_c_np = v_c.numpy().flatten()
        em_c = _event_metrics(tau_eval, r_c_np, v_c_np, ref_t_c, R_min_ref, tau_end)
        causal = {
            "global_L2": relative_L2(r_c_np, ref_R_eval),
            "collapse_L2": relative_L2(r_c_np[cw_mask], ref_R_eval[cw_mask]),
            "phase_L2": relative_L2(r_c_np[pre_mask], ref_R_eval[pre_mask]) if np.any(pre_mask) else 0.0,
            "t_c_error_rel": em_c["t_c_error_rel"],
            "R_min_error_rel": em_c["R_min_error_rel"],
        }
        all_results["seeds"][str(seed)] = {"decomposition": decomp, "causal": causal}

    # --- Summary ---
    n_ipass = sum(1 for s in all_results["seeds"].values() if s["decomposition"]["interface_pass"])
    all_results["summary"] = {
        "n_seeds": n_seeds,
        "interface_pass_count": n_ipass,
        "interface_target_R": INTERFACE_R_TARGET,
        "interface_target_V": INTERFACE_V_TARGET,
        "gate_4_of_5": n_ipass >= 4,
    }

    a6 = Path(REPO_ROOT) / "results" / "ablation" / "A6_decomp"
    a6.mkdir(parents=True, exist_ok=True)
    with open(a6 / "comparison_5seeds.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    # Summary text
    lines = [
        "# Decomposition vs Causal - 5 seeds (T014)\n",
        f"## Setup\n- Case: C1 (tau < {tau_end:.2f})\n"
        f"- Total steps: {n_total_steps}\n- Capacity: {hidden}/{layers}\n"
        f"- Boundaries: t_12={boundaries[0]:.3f}, t_23={boundaries[1]:.3f}\n"
        f"- Interface loss weight: {lambda_int}\n",
        "## Interface Mismatch (target R<=1e-5, V<=1e-4)\n",
        "| Seed | R12 | V12 | R23 | V23 | Pass |\n"
        "|------|-----|-----|-----|-----|------|\n",
    ]
    for sk, sd in all_results["seeds"].items():
        d = sd["decomposition"]
        p = "YES" if d["interface_pass"] else "NO"
        lines.append(
            f"| {sk} | {d['interface_R12_mismatch']:.2e} | {d['interface_V12_mismatch']:.2e} "
            f"| {d['interface_R23_mismatch']:.2e} | {d['interface_V23_mismatch']:.2e} | {p} |\n"
        )
    lines.append(
        f"\n**Gate 4/5: {'YES (>=4)' if n_ipass >= 4 else f'NO ({n_ipass}/5)'}**\n"
    )
    lines.append("\n## Global & Collapse Metrics (median)\n")
    lines.append("| Method | Global L2 | Collapse L2 | Phase L2 | t_c err | R_min err |\n"
                 "|--------|-----------|-------------|----------|---------|-----------|\n")
    for method in ("decomposition", "causal"):
        vals = {k: [all_results["seeds"][s][method][k] for s in all_results["seeds"]]
                for k in ("global_L2", "collapse_L2", "phase_L2", "t_c_error_rel", "R_min_error_rel")}
        med = {k: float(np.median(v)) for k, v in vals.items()}
        lines.append(
            f"| {method} | {med['global_L2']:.4e} | {med['collapse_L2']:.4e} "
            f"| {med['phase_L2']:.4e} | {med['t_c_error_rel']:.2e} | {med['R_min_error_rel']:.2e} |\n"
        )

    text = "".join(lines)
    with open(a6 / "summary.md", "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
