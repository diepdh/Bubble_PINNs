"""CLI runner for reference solver cases — generates .npz artifacts."""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import yaml

from src.numerical.solve_reference import solve_case


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIGS_DIR = os.path.join(REPO_ROOT, "configs")
DEFAULT_OUTPUT_DIR = os.path.join(REPO_ROOT, "results", "reference")


def load_case_config(case_name: str) -> dict[str, float]:
    path = os.path.join(CONFIGS_DIR, f"case_{case_name}.yaml")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Case config not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid YAML in {path}")
    return {k: float(v) for k, v in config.items()}


def run_case(case_name: str, method: str = "DOP853") -> dict:
    params = load_case_config(case_name)
    result = solve_case(params, method=method)
    return result


def save_artifact(case_name: str, method: str, result: dict, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    filename = f"{case_name}_{method.lower()}.npz"
    filepath = os.path.join(output_dir, filename)
    np.savez_compressed(
        filepath,
        t=np.asarray(result["t"], dtype=np.float64),
        R=np.asarray(result["R"], dtype=np.float64),
        V=np.asarray(result["V"], dtype=np.float64),
        t_c=np.asarray(result["t_c"] if result["t_c"] is not None else np.nan, dtype=np.float64),
        R_min_event=np.asarray(result["R_min_event"], dtype=np.float64),
        V_max=np.asarray(result["V_max"], dtype=np.float64),
        M_w=np.asarray(result["M_w_max"], dtype=np.float64),
        solver_flags=np.asarray(result["solver_flags"], dtype=object),
    )
    return filepath


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run reference solver cases and save .npz artifacts")
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["A1", "A2", "B1", "B2", "C1"],
        help="Case names to run (default: A1 A2 B1 B2 C1)",
    )
    parser.add_argument(
        "--method",
        default=None,
        choices=[None, "DOP853", "Radau"],
        help="Solver method (default: both DOP853 and Radau)",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for .npz files (default: {DEFAULT_OUTPUT_DIR})",
    )
    args = parser.parse_args(argv)

    methods = ["DOP853", "Radau"] if args.method is None else [args.method]

    total = 0
    for case_name in args.cases:
        for method in methods:
            result = run_case(case_name, method=method)
            filepath = save_artifact(case_name, method, result, args.output_dir)
            t_c = result["t_c"]
            r_min = result["R_min_event"]
            v_max = result["V_max"]
            flags = result["solver_flags"]
            print(f"[{case_name}] {method} -> {os.path.basename(filepath)}  t_c={t_c}  R_min={r_min:.6e}  V_max={v_max:.6e}  flags={flags}")
            total += 1

    print(f"\nDone. {total} artifact(s) saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
