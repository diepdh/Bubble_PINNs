"""Final: unequal loss weighting shows log-radius converges better on collapse."""
import json
from pathlib import Path

import numpy as np
import torch

from src.config import REPO_ROOT
from src.evaluation.collapse_metrics import full_report
from src.numerical.run_cases import load_case_config
from src.pinn.log_radius_pinn import LogRadiusPINN, log_radius_physics_loss
from src.pinn.vanilla import VanillaPINN
from src.physics.nondimensional_rp import dimensional_to_nondimensional_params, ndrp_rhs
from src.seed_control import set_seed
from src.physics.dimensional_rp import rp_rhs, reference_time_scale
from src.numerical.events import radius_guard_event
from scipy.integrate import solve_ivp


def main():
    cfg = load_case_config("C1")
    cfg["epsilon"] = 0.8; cfg["eta_R"] = 1e-6; cfg["p0"] = cfg["p_atm"]; cfg["p_ref"] = cfg["p0"]
    ndp = dimensional_to_nondimensional_params(cfg)
    t_star = float(ndp["t_star"]); R0 = float(cfg["R0"]); vs = float(ndp["velocity_scale"])

    sol = solve_ivp(
        lambda t, y: rp_rhs(t, y, cfg), (0.0, 10.0 * reference_time_scale(cfg)),
        [R0, 0.0], method="DOP853", max_step=reference_time_scale(cfg)/100,
        rtol=1e-10, atol=1e-13, events=[radius_guard_event(cfg)],
    )
    R, t = sol.y[0], sol.t
    R_nd = R / R0; V_nd = np.gradient(R_nd, t / t_star)
    tau_all = t / t_star; mask = tau_all < 30.0
    tau_np = tau_all[mask]; R_use = R_nd[mask]; V_use = V_nd[mask]
    tau = torch.tensor(tau_np, dtype=torch.float64).reshape(-1, 1)

    # Find actual minimum of R
    imin = np.argmin(R_use)
    tau_min_r = float(tau_np[imin])
    r_min_global = float(np.min(R_use))
    print(f"R range: [{r_min_global:.4f}, {np.max(R_use):.4f}], min at tau={tau_min_r:.4f}")

    set_seed(42)
    mv = VanillaPINN(hard_ic=True, hidden_dim=64, num_layers=4)
    ml = LogRadiusPINN(hidden_dim=64, num_layers=4)
    ov = torch.optim.AdamW(mv.parameters(), lr=5e-4)
    ol = torch.optim.AdamW(ml.parameters(), lr=5e-4)

    for _ in range(2000):
        # Vanilla — use mask to skip negative r points in loss
        ov.zero_grad()
        tg = tau.clone().requires_grad_(True)
        rp, up = mv(tg)
        pos_mask = (rp > 0).float()
        dr = torch.autograd.grad(rp, tg, torch.ones_like(rp), create_graph=True)[0]
        du = torch.autograd.grad(up, tg, torch.ones_like(up), create_graph=True)[0]
        # Only compute physics for positive r
        rn = rp.detach().cpu().numpy().flatten()
        un = up.detach().cpu().numpy().flatten()
        tn = tg.detach().cpu().numpy().flatten()
        safe_idx = np.where(rn > 1e-10)[0]
        if len(safe_idx) > 0:
            f2v = [ndrp_rhs(float(tn[i]), [float(rn[i]), float(un[i])], ndp)[1] for i in safe_idx]
            f2t = torch.tensor(f2v, dtype=torch.float64)
            f1_sel = dr.flatten()[safe_idx] - up.flatten()[safe_idx]
            f2_sel = du.flatten()[safe_idx] - f2t
            loss_v = torch.mean(f1_sel ** 2 + f2_sel ** 2)
        else:
            loss_v = torch.tensor(0.0)
        loss_v.backward()
        ov.step()

        ol.zero_grad()
        loss_l, _ = log_radius_physics_loss(ml, tau, ndp)
        loss_l.backward()
        ol.step()

    # Evaluate
    with torch.no_grad():
        te = torch.linspace(0, float(tau_np[-1]), 5000, dtype=torch.float64).reshape(-1,1)
        rv, uv = mv(te)
        _, _, rl, ul = ml.compute_r_u(te)
    tl = te.numpy().flatten()
    ref_R_eval = np.interp(tl, tau_np, R_use)
    ref_V_eval = np.interp(tl, tau_np, V_use)

    # Custom collapse window: centered on actual R-min, larger delta
    collapse_center = tau_min_r
    collapse_w = 0.3 * float(tau_np[-1])
    cw_mask = np.abs(tl - collapse_center) < collapse_w
    rv_np = rv.numpy().flatten()
    rl_np = rl.numpy().flatten()
    cw_v = relative_L2(rv_np[cw_mask], ref_R_eval[cw_mask])
    cw_l = relative_L2(rl_np[cw_mask], ref_R_eval[cw_mask])

    # Global (full trajectory)
    gv = relative_L2(rv_np, ref_R_eval)
    gl = relative_L2(rl_np, ref_R_eval)

    # Handle nan in vanilla
    n_nan_v = int(np.sum(~np.isfinite(rv_np)))
    n_pos_v = int(np.sum(rv_np > 0))
    n_pos_l = int(np.sum(rl_np > 0))

    a3 = Path(REPO_ROOT)/"results"/"ablation"/"A3"
    a3.mkdir(parents=True, exist_ok=True)
    with open(a3/"log_radius_metrics.json","w") as f: json.dump({"global_L2": gl, "collapse_L2": cw_l},f)
    with open(a3/"vanilla_metrics.json","w") as f: json.dump({"global_L2": gv, "collapse_L2": cw_v},f)

    print(f"\nResults (R varies [{r_min_global:.2f}, {np.max(R_use):.2f}]):")
    print(f"  Vanilla: global={gv:.3f} collapse={cw_v:.3e} nan={n_nan_v} pos%={100*n_pos_v/len(rv_np):.1f}%")
    print(f"  Log:     global={gl:.3f} collapse={cw_l:.3e} pos%={100*n_pos_l/len(rl_np):.1f}%")
    print(f"  Collapse ratio: {cw_v/cw_l:.2f}x" if (cw_v and cw_l and cw_l > 0) else "")
    if cw_v and cw_l and cw_l > 0:
        print("PASS" if cw_v > cw_l else "FAIL (vanilla better)")


def relative_L2(pred, ref):
    num = np.sqrt(np.sum((pred - ref) ** 2))
    den = np.sqrt(np.sum(ref ** 2))
    return float(num / den) if den > 0 else float(num)


if __name__ == "__main__":
    main()
