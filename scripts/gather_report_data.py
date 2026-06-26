"""Gather data for T007 reports — convergence study + M_w validity."""

import numpy as np
from src.numerical.convergence import run_convergence_study
from src.numerical.run_cases import load_case_config


def main():
    tolerances = [(1e-6, 1e-9), (1e-8, 1e-11), (1e-10, 1e-13)]

    # Convergence data
    print("=== CONVERGENCE DATA ===")
    for case in ["A1", "C1"]:
        for method in ["DOP853", "Radau"]:
            params = load_case_config(case)
            results = run_convergence_study(params, tolerances, method=method)
            print(f"case={case} method={method}")
            for r in results:
                tc = r["t_c"]
                rmin = r["R_min_event"]
                vmax = r["V_max"]
                print(f"  rtol={r['rtol']:.0e} atol={r['atol']:.0e}  t_c={tc}  R_min={rmin:.6e}  V_max={vmax:.6e}")
            print()

    # M_w data
    print("=== M_w DATA ===")
    for case in ["A1", "A2", "B1", "B2", "C1"]:
        for method in ["dop853", "radau"]:
            data = np.load(f"results/reference/{case}_{method}.npz", allow_pickle=True)
            mw = float(data["M_w"])
            print(f"case={case} method={method}  M_w_max={mw:.6e}")


if __name__ == "__main__":
    main()
