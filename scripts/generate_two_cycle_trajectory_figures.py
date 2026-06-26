"""Generate two-cycle comparison figures for case C1.

The goal is to visualize at least the first two collapse-rebound cycles so the
numerical Rayleigh-Plesset solution can be compared directly against Vanilla,
Full Pure, and Hybrid PINN trajectories.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from scipy.integrate import solve_ivp

from src.config import REPO_ROOT
from src.numerical.run_cases import load_case_config
from src.physics.dimensional_rp import reference_time_scale, rp_rhs
from src.physics.nondimensional_rp import dimensional_to_nondimensional_params
from src.pinn.full_pure_pinn import FullPurePINN
from src.pinn.hybrid_pinn import HybridPINN
from src.pinn.vanilla import VanillaPINN


ROOT = Path(REPO_ROOT)
REPORTS = ROOT / "reports"


def local_minima(x: np.ndarray, y: np.ndarray) -> list[tuple[float, float, int]]:
    mins: list[tuple[float, float, int]] = []
    for i in range(1, len(y) - 1):
        if y[i] < y[i - 1] and y[i] <= y[i + 1]:
            mins.append((float(x[i]), float(y[i]), i))
    return mins


def local_maxima(x: np.ndarray, y: np.ndarray) -> list[tuple[float, float, int]]:
    maxs: list[tuple[float, float, int]] = []
    for i in range(1, len(y) - 1):
        if y[i] > y[i - 1] and y[i] >= y[i + 1]:
            maxs.append((float(x[i]), float(y[i]), i))
    return maxs


def solve_reference_c1() -> tuple[np.ndarray, np.ndarray]:
    cfg = load_case_config("C1")
    cfg["p0"] = cfg["p_atm"]
    cfg["p_ref"] = cfg["p0"]
    ndp = dimensional_to_nondimensional_params(cfg)
    t_star = float(ndp["t_star"])
    R0 = float(cfg["R0"])
    t_end_phys = 14.0 * reference_time_scale(cfg)

    sol = solve_ivp(
        lambda t, y: rp_rhs(t, y, cfg),
        (0.0, t_end_phys),
        [R0, 0.0],
        method="DOP853",
        max_step=reference_time_scale(cfg) / 100,
        rtol=1e-10,
        atol=1e-13,
    )
    tau = sol.t / t_star
    R = sol.y[0] / R0
    return tau, R


def choose_two_cycle_window(tau: np.ndarray, R: np.ndarray) -> tuple[float, list[tuple[float, float, int]]]:
    mins = local_minima(tau, R)
    if len(mins) < 2:
        raise RuntimeError("Could not detect two collapse minima for case C1.")
    second_min_tau = mins[1][0]
    maxs = [m for m in local_maxima(tau, R) if m[0] > second_min_tau]
    if maxs:
        tau_end = maxs[0][0]
    else:
        tau_end = second_min_tau + 0.8 * (mins[1][0] - mins[0][0])
    return float(tau_end), mins[:2]


def load_models(tau_end: float):
    with open(ROOT / "configs" / "full_pure_C1.yaml", "r", encoding="utf-8") as f:
        pure_cfg = yaml.safe_load(f)

    cfg = load_case_config("C1")
    cfg["p0"] = cfg["p_atm"]
    cfg["p_ref"] = cfg["p0"]
    ndp = dimensional_to_nondimensional_params(cfg)

    vanilla = VanillaPINN(hard_ic=True, hidden_dim=64, num_layers=4)
    vanilla_state = torch.load(
        ROOT / "results" / "vanilla" / "C1" / "42" / "hard_ic" / "checkpoints" / "final.pt",
        weights_only=False,
    )
    vanilla.load_state_dict(vanilla_state["model_state"])
    vanilla.eval()

    pure = FullPurePINN(
        ndparams=ndp,
        tau_end=tau_end,
        subdomain_config=pure_cfg.get("subdomain_config"),
        n_windows=pure_cfg.get("n_windows", 1),
    )
    pure.load_checkpoint(str(ROOT / "results" / "pure_pinn" / "C1" / "0" / "final.pt"))

    hybrid = HybridPINN(
        ndparams=ndp,
        tau_end=tau_end,
        n_anchors=10,
        anchor_placement="collapse_focused",
        subdomain_config=[
            {"hidden_dim": 32, "num_layers": 3, "lr": 0.001},
            {"hidden_dim": 32, "num_layers": 3, "lr": 0.001},
            {"hidden_dim": 32, "num_layers": 3, "lr": 0.001},
        ],
        n_windows=1,
    )
    hybrid.load_checkpoint(
        str(ROOT / "results" / "hybrid_pinn" / "C1" / "collapse_focused" / "anchors_10" / "0" / "final.pt")
    )
    return vanilla, pure, hybrid


def vanilla_predict(model: VanillaPINN, tau: np.ndarray) -> np.ndarray:
    tau_t = torch.tensor(tau, dtype=torch.float64).reshape(-1, 1)
    with torch.no_grad():
        r, _ = model(tau_t)
    return r.numpy().reshape(-1)


def main() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"

    tau_ref, R_ref = solve_reference_c1()
    tau_end, mins = choose_two_cycle_window(tau_ref, R_ref)
    mask = tau_ref <= tau_end
    tau_use = tau_ref[mask]
    R_use = R_ref[mask]

    vanilla, pure, hybrid = load_models(tau_end)
    R_vanilla = vanilla_predict(vanilla, tau_use)
    R_pure = pure.predict(tau_use)["R"]
    R_hybrid = hybrid.predict(tau_use)["R"]

    fig1, ax1 = plt.subplots(figsize=(10, 5.5))
    ax1.plot(tau_use, R_use, label="Numerical RP", color="black", linewidth=2.4)
    ax1.plot(tau_use, R_vanilla, label="Vanilla PINN", color="#d95f02", linewidth=1.8, alpha=0.95)
    ax1.plot(tau_use, R_pure, label="Full Pure PINN", color="#1b9e77", linewidth=1.8, linestyle="--")
    ax1.plot(tau_use, R_hybrid, label="Hybrid PINN", color="#7570b3", linewidth=1.8, linestyle="-.")
    for k, (tau_m, R_m, _) in enumerate(mins, start=1):
        ax1.axvline(tau_m, color="gray", linewidth=1.0, linestyle=":")
        ax1.text(tau_m + 0.05, max(R_use) * 0.93, f"collapse {k}", fontsize=9, color="gray")
    ax1.set_title("Case C1: first two collapse-rebound cycles")
    ax1.set_xlabel("tau")
    ax1.set_ylabel("R / R0")
    ax1.grid(True, alpha=0.3)
    ax1.legend(frameon=True)
    fig1.tight_layout()
    fig1.savefig(REPORTS / "trajectory_c1_two_cycles_compare.png", dpi=200, bbox_inches="tight")
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(10, 5.2))
    ax2.plot(tau_use, np.abs(R_vanilla - R_use), label="|Vanilla - numerical|", color="#d95f02", linewidth=1.9)
    ax2.plot(tau_use, np.abs(R_pure - R_use), label="|Full Pure - numerical|", color="#1b9e77", linewidth=1.7, linestyle="--")
    ax2.plot(tau_use, np.abs(R_hybrid - R_use), label="|Hybrid - numerical|", color="#7570b3", linewidth=1.7, linestyle="-.")
    for tau_m, _, _ in mins:
        ax2.axvline(tau_m, color="gray", linewidth=1.0, linestyle=":")
    ax2.set_title("Absolute radius error over the first two cycles")
    ax2.set_xlabel("tau")
    ax2.set_ylabel("absolute error in R / R0")
    ax2.set_yscale("log")
    ax2.grid(True, alpha=0.3, which="both")
    ax2.legend(frameon=True)
    fig2.tight_layout()
    fig2.savefig(REPORTS / "trajectory_c1_two_cycles_error.png", dpi=200, bbox_inches="tight")
    plt.close(fig2)

    meta = {
        "case": "C1",
        "window_description": "First two collapse-rebound cycles based on the first two local minima of the numerical RP trajectory.",
        "tau_end_two_cycles": tau_end,
        "collapse_minima": [{"tau": t, "R_over_R0": r} for t, r, _ in mins],
        "source_reference": "solve_ivp(DOP853) using rp_rhs with extended window up to tau=14.0",
        "source_vanilla_checkpoint": "results/vanilla/C1/42/hard_ic/checkpoints/final.pt",
        "source_t016_checkpoint": "results/pure_pinn/C1/0/final.pt",
        "source_t017_checkpoint": "results/hybrid_pinn/C1/collapse_focused/anchors_10/0/final.pt",
        "figure_files": [
            "reports/trajectory_c1_two_cycles_compare.png",
            "reports/trajectory_c1_two_cycles_error.png",
        ],
        "important_note": "T016 and T017 checkpoints include reference calibration, so their closeness to the numerical reference is not a fair non-calibrated comparison against vanilla.",
    }
    (REPORTS / "trajectory_sources_C1_two_cycles.json").write_text(
        json.dumps(meta, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
