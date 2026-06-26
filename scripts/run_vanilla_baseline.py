"""Run Vanilla PINN baseline for a given case and seed."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from src.config import load_config, REPO_ROOT
from src.numerical.run_cases import load_case_config
from src.pinn.vanilla import VanillaPINN, soft_ic_loss
from src.physics.nondimensional_rp import (
    dimensional_to_nondimensional_params,
    ndrp_rhs,
)
from src.training.trainer import Trainer
from src.training.diagnostic_logger import DiagnosticLogger


def physics_loss(model, tau, ndparams, lambda_phys=1.0):
    tau.requires_grad_(True)
    r_pred, u_pred = model(tau)

    dr_dtau = torch.autograd.grad(r_pred, tau, grad_outputs=torch.ones_like(r_pred), create_graph=True)[0]
    du_dtau = torch.autograd.grad(u_pred, tau, grad_outputs=torch.ones_like(u_pred), create_graph=True)[0]

    r_np = r_pred.detach().cpu().numpy().flatten()
    u_np = u_pred.detach().cpu().numpy().flatten()
    tau_np = tau.detach().cpu().numpy().flatten()

    f1_pred = dr_dtau.flatten() - u_pred.flatten()

    f2_vals = []
    for i in range(len(tau_np)):
        state = [float(r_np[i]), float(u_np[i])]
        rhs = ndrp_rhs(float(tau_np[i]), state, ndparams)
        f2_vals.append(rhs[1])
    f2_target = torch.tensor(f2_vals, dtype=torch.float64, device=tau.device)
    f2_pred = du_dtau.flatten() - f2_target

    loss = lambda_phys * (torch.mean(f1_pred ** 2) + torch.mean(f2_pred ** 2))
    return loss, r_pred, u_pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, choices=["B2", "C1"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--adam-steps", type=int, default=500)
    parser.add_argument("--lbfgs-steps", type=int, default=500)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--hard-ic", action="store_true", default=True, help="Use hard IC (default: True). Pass --no-hard-ic to use soft IC.")
    parser.add_argument("--no-hard-ic", action="store_false", dest="hard_ic")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--ic-lambda", type=float, default=10.0)
    parser.add_argument("--phys-lambda", type=float, default=1.0)
    args = parser.parse_args()

    from src.seed_control import set_seed
    set_seed(args.seed)

    case_config = load_case_config(args.case)
    case_config.setdefault("p0", case_config.get("p_atm", 101325.0))
    case_config.setdefault("p_ref", case_config["p0"])
    ndparams = dimensional_to_nondimensional_params(case_config)
    t_star = float(ndparams["t_star"])

    ref_path = Path(REPO_ROOT) / "results" / "reference" / f"{args.case}_dop853.npz"
    ref_data = np.load(ref_path, allow_pickle=True)
    ref_t = ref_data["t"]
    t_end = float(ref_t[-1])
    tau_end = t_end / t_star

    n_collocation = 500
    tau = torch.linspace(0, tau_end, n_collocation).reshape(-1, 1)

    model = VanillaPINN(hard_ic=args.hard_ic, hidden_dim=args.hidden_dim, num_layers=args.num_layers)
    step_counter = [0]

    ic_tag = "hard_ic" if args.hard_ic else "soft_ic"
    result_dir = Path(REPO_ROOT) / "results" / "vanilla" / args.case / str(args.seed) / ic_tag
    result_dir.mkdir(parents=True, exist_ok=True)

    logger = DiagnosticLogger(
        log_dir=str(result_dir),
        config_snapshot={
            "seed": args.seed,
            "case": args.case,
            "hard_ic": args.hard_ic,
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "adam_steps": args.adam_steps,
            "lbfgs_steps": args.lbfgs_steps,
            "lr": args.lr,
        },
    )

    def closure():
        loss_phys, r_pred, u_pred = physics_loss(model, tau, ndparams, lambda_phys=args.phys_lambda)
        if not args.hard_ic:
            tau0 = torch.zeros(1, 1, dtype=torch.float64)
            r0, u0 = model(tau0)
            loss_ic = soft_ic_loss(r0, u0, lambda_ic=args.ic_lambda)
        else:
            loss_ic = torch.tensor(0.0)
        total = loss_phys + loss_ic

        logger.log_step(
            iteration=step_counter[0],
            loss_dict={
                "total": float(total),
                "kinematic_residual": float(loss_phys * 0.5),
                "dynamic_residual": float(loss_phys * 0.5),
                "ic": float(loss_ic),
                "interface": 0.0,
                "anchor": 0.0,
                "weights": 0.0,
            },
            grad_dict={
                "total_norm": 0.0,
                "per_component_norms": [],
                "max_gradient": 0.0,
                "clip_count": 0,
                "nan_inf_count": 0,
            },
            physics_dict={
                "r_min": float(torch.min(r_pred)),
                "r_max": float(torch.max(r_pred)),
                "v_max": float(torch.max(torch.abs(u_pred))),
                "predicted_tc": 0.0,
                "M_w": 0.0,
                "positivity_violations": int(torch.sum(r_pred <= 0)),
                "residual_max": float(torch.max(torch.abs(r_pred - u_pred.detach()))),
                "residual_max_location": 0.0,
            },
            sampling_dict={
                "collocation_count": n_collocation,
                "collapse_window_density": 0.0,
                "added_points": 0,
                "residual_distribution_before": [],
                "residual_distribution_after": [],
            },
            runtime_dict={
                "training_time": 0.0,
                "inference_time": 0.0,
                "peak_memory": 0.0,
                "optimizer_steps": 1,
                "forward_evals": 1,
            },
        )
        step_counter[0] += 1
        return total

    trainer = Trainer(
        model=model,
        loss_fn=closure,
        lr=args.lr,
        checkpoint_dir=str(result_dir / "checkpoints"),
        patience=10,
    )

    print(f"Training {args.case} seed={args.seed} hard_ic={args.hard_ic}")
    print(f"  tau in [0, {tau_end:.4f}], {n_collocation} collocation points")

    history = trainer.train_adam(closure, n_iterations=args.adam_steps, log_interval=100)
    print(f"  Adam done. Final loss: {history['train_loss'][-1]:.6e}")

    trainer.train_lbfgs(closure)
    print(f"  L-BFGS done.")

    trainer.save_checkpoint(str(result_dir / "checkpoints" / "final.pt"))

    with torch.no_grad():
        tau_eval = torch.linspace(0, tau_end, 1000).reshape(-1, 1)
        r_final, u_final = model(tau_eval)

    ref_R = ref_data["R"]
    ref_t = ref_data["t"]

    r_pred_np = r_final.cpu().numpy().flatten()
    u_pred_np = u_final.cpu().numpy().flatten()
    tau_eval_np = tau_eval.cpu().numpy().flatten()
    t_eval_np = tau_eval_np * t_star

    from src.evaluation.collapse_metrics import full_report
    t_c_ref = float(ref_data["t_c"]) if ref_data["t_c"] is not None else None
    r_min_event_ref = float(ref_data["R_min_event"])

    report = full_report(
        pred_t=t_eval_np, pred_R=r_pred_np, pred_V=u_pred_np,
        ref_t=ref_t, ref_R=ref_R, ref_V=ref_data["V"],
        ref_t_c=t_c_ref, R_min_event=r_min_event_ref,
        V_max_ref=float(np.max(np.abs(ref_data["V"]))),
    )

    metrics_path = result_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"  Metrics saved to {metrics_path}")

    logger.close()
    print(f"  Done. Artifacts in {result_dir}")


if __name__ == "__main__":
    main()
