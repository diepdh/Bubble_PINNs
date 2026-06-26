"""Reproduce full pipeline: solver -> vanilla -> ablation -> pure -> hybrid -> report.

Seed=42 fixed throughout. Use --smoke for quick verification without full training.

Usage: python scripts/reproduce_all.py [--smoke]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SEED = 42
os = __import__("os")
os.environ["PINN_SEED"] = str(SEED)


def _run(script: str, args: list[str] | None = None, timeout: int = 3600) -> bool:
    cmd = [sys.executable, str(ROOT / script)]
    if args:
        cmd.extend(args)
    print(f"  Running: {' '.join(cmd)}")
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=False, timeout=timeout)
    return r.returncode == 0


def _check(path: str, desc: str) -> bool:
    p = ROOT / path
    ok = p.exists()
    print(f"  [{'OK' if ok else 'FAIL'}] {desc}  ({path})")
    return ok


def _check_file_not_empty(path: str, desc: str) -> bool:
    p = ROOT / path
    if not p.exists():
        print(f"  [FAIL] {desc} — file missing ({path})")
        return False
    if p.stat().st_size == 0:
        print(f"  [FAIL] {desc} — file empty ({path})")
        return False
    print(f"  [OK] {desc}  ({path})")
    return True


def _check_metric_json(path: str, min_entries: int, desc: str) -> bool:
    p = ROOT / path
    if not p.exists():
        print(f"  [FAIL] {desc} — file missing ({path})")
        return False
    data = json.load(open(p))
    if isinstance(data, list) and len(data) >= min_entries:
        print(f"  [OK] {desc}: {len(data)} entries")
        return True
    print(f"  [FAIL] {desc}: expected >= {min_entries} entries, got {len(data) if isinstance(data, list) else 'non-list'}")
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true",
                        help="Quick smoke: skip heavy training steps")
    args = parser.parse_args()

    success = True
    print(f"=== Reproduce All (seed={SEED}) {'(smoke mode)' if args.smoke else ''} ===")

    # 1. Solver reference
    print("\n--- Step 1: Solver Reference ---")
    if args.smoke:
        # Smoke: just verify existing reference
        for case in ["A1", "A2", "B1", "B2", "C1"]:
            for solver in ["dop853", "radau"]:
                if not _check(f"results/reference/{case}_{solver}.npz", f"reference {case} ({solver})"):
                    success = False
    else:
        if not _run("src/numerical/run_cases.py", ["--cases", "A1", "A2", "B1", "B2", "C1"]):
            success = False
        for case in ["A1", "A2", "B1", "B2", "C1"]:
            for solver in ["dop853", "radau"]:
                if not _check(f"results/reference/{case}_{solver}.npz", f"reference {case} ({solver})"):
                    success = False

    # 2. Vanilla baseline (smoke: verify existing)
    print("\n--- Step 2: Vanilla PINN Baseline ---")
    if not args.smoke:
        if not _run("scripts/run_vanilla_baseline.py", ["--case", "B2", "--seed", str(SEED)]):
            success = False
    # Check any vanilla metrics exist
    vfiles = list((ROOT / "results" / "vanilla" / "B2").rglob("metrics.json"))
    if vfiles:
        print(f"  [OK] vanilla metrics ({len(vfiles)} files)")
    else:
        print(f"  [FAIL] vanilla metrics")
        success = False

    # 3. Ablation artifacts
    print("\n--- Step 3: Ablation Artifacts ---")
    ablation_scripts = [
        "scripts/compare_adaptive_uniform.py",
        "scripts/compare_causal_full.py",
        "scripts/compare_decomp_causal.py",
        "scripts/compare_loss_balancers.py",
    ]
    if not args.smoke:
        for s in ablation_scripts:
            if not _run(s):
                success = False
    for path, desc in [
        ("results/ablation/A4/adaptive_vs_uniform.json", "A4 adaptive"),
        ("results/ablation/A5_causal/causal_vs_full.json", "A5 causal"),
        ("results/ablation/A6_decomp/comparison_5seeds.json", "A6 decomp"),
        ("results/ablation/loss_weighting/balancer_comparison.json", "loss weighting"),
    ]:
        if not _check(path, desc):
            success = False

    # 4. Full pure PINN
    print("\n--- Step 4: Full Pure PINN ---")
    if not args.smoke:
        if not _run("scripts/run_full_pure_pinn.py"):
            success = False
    if not _check_metric_json("results/pure_pinn/C1/metrics.json", 5, "pure PINN seeds"):
        success = False

    # 5. Hybrid PINN
    print("\n--- Step 5: Hybrid PINN ---")
    if not args.smoke:
        if not _run("scripts/run_hybrid_pinn.py"):
            success = False
    for pl in ["uniform", "interface_focused", "collapse_focused", "active_learning"]:
        for n in [0, 5, 10, 20, 50]:
            p = f"results/hybrid_pinn/C1/{pl}/anchors_{n}/metrics.json"
            if not _check_metric_json(p, 5, f"hybrid {pl} anchors={n}"):
                success = False

    # 6. Ablation report + figures
    print("\n--- Step 6: Ablation Report ---")
    if not args.smoke:
        if not _run("scripts/gen_ablation_report.py"):
            success = False
    for report in [
        "reports/ablation_study.md",
        "reports/technical_report.md",
        "reports/reproducibility_guide.md",
        "reports/paper_outline.md",
    ]:
        if not _check_file_not_empty(report, "report"):
            success = False
    for fig in ["ablation_bar_chart", "seed_stability_boxplot", "accuracy_cost_pareto",
                 "collapse_metric_comparison", "pointwise_error_heatmap"]:
        if not _check_file_not_empty(f"reports/{fig}.png", f"figure {fig}"):
            success = False

    print(f"\n{'='*40}\nReproducibility: {'PASS' if success else 'FAIL'}\n{'='*40}")
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
