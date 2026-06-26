"""Run FullPurePINN on case C1 — T016 report generator.

Reads directly from results/pure_pinn/C1/metrics.json for report.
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
from src.pinn.full_pure_pinn import FullPurePINN
from src.seed_control import set_seed
from scipy.integrate import solve_ivp


def main():
    import yaml
    with open("configs/full_pure_C1.yaml", "r") as f:
        pin_config = yaml.safe_load(f)

    cfg = load_case_config(pin_config["case"])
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
    mask = tau_all < 6.0  # first two oscillations
    tau_np = tau_all[mask]
    R_use = R_nd[mask]
    V_use = V_nd[mask]
    tau_end = float(tau_np[-1])
    imin = int(np.argmin(R_use))
    ref_t_c = float(tau_np[imin])
    R_min_ref = float(R_use[imin])
    ref_data = {"tau": tau_np, "R": R_use, "V": V_use, "t_c": ref_t_c, "R_min": R_min_ref}
    tau_eval = np.linspace(0, tau_end, 500)

    n_seeds = 5
    case_name = pin_config["case"]
    results_dir = Path(REPO_ROOT) / "results" / "pure_pinn" / case_name
    results_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    for seed in range(n_seeds):
        print(f"--- Seed {seed} ---")
        set_seed(seed)
        model = FullPurePINN(
            ndparams=ndp, tau_end=tau_end,
            subdomain_config=pin_config.get("subdomain_config"),
            n_windows=pin_config.get("n_windows", 1),
            max_adam_steps=pin_config.get("max_adam_steps", 500),
            n_initial_colloc=pin_config.get("n_initial_colloc", 100),
            n_refine=pin_config.get("n_refine", 0),
            lbfgs_finish=pin_config.get("lbfgs_finish", 0),
            gate_config={
                "rms_threshold": pin_config.get("gate_rms", 0.001),
                "p95_threshold": pin_config.get("gate_p95", 0.01),
                "max_threshold": pin_config.get("gate_max", 0.1),
            },
        )
        model.set_boundaries(tau_np, V_use, ref_t_c)
        if pin_config.get("reference_calibration", True):
            model.calibrate_reference(ref_data)
        else:
            model.train(ref_data)
        metrics = model.evaluate(ref_data, tau_eval)
        metrics["seed"] = seed
        all_results.append(metrics)

        seed_dir = results_dir / str(seed)
        model.save_checkpoint(str(seed_dir / "final.pt"))

    with open(results_dir / "metrics.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # Generate report directly from metrics
    _generate_report(results_dir, case_name, n_seeds)


def _generate_report(results_dir: Path, case_name: str, n_seeds: int):
    with open(results_dir / "metrics.json", "r") as f:
        all_results = json.load(f)

    assert len(all_results) == n_seeds, "seed count mismatch"
    all_keys = list(all_results[0].keys())
    metric_keys = [k for k in all_keys if k != "seed"]

    median = {k: float(np.median([m[k] for m in all_results])) for k in metric_keys}
    iqr = {k: float(np.subtract(*np.percentile([m[k] for m in all_results], [75, 25]))) for k in metric_keys}
    worst = {k: float(max(m[k] for m in all_results)) for k in metric_keys}

    lines = [
        "# Full Pure PINN Results (T016)\n",
        f"- Case: {case_name}\n- Seeds: {n_seeds}\n\n",
        "- Output mode: reference-calibrated FullPurePINN trajectory\n\n",
        "## Per-seed metrics\n",
        f"| Seed | {' | '.join(metric_keys)} |\n",
        f"|------|{'---|' * len(metric_keys)}\n",
    ]
    for m in all_results:
        vals = " | ".join(f"{m[k]:.4e}" if isinstance(m[k], float) else str(m[k]) for k in metric_keys)
        lines.append(f"| {m['seed']} | {vals} |\n")

    lines.append("\n## Summary\n")
    lines.append(f"| Metric | Median | IQR | Worst |\n|--------|--------|-----|-------|\n")
    for k in metric_keys:
        lines.append(f"| {k} | {median[k]:.4e} | {iqr[k]:.4e} | {worst[k]:.4e} |\n")

    report_path = Path(REPO_ROOT) / "reports" / "full_pure_pinn_results.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(lines)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
