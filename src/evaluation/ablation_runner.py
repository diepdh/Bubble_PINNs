"""Ablation runner: compile 9-model ablation matrix from all project artifacts.

Follows plan.md Section 9.4: Vanilla → +Nondim → +HardIC → +LogRadius →
+Adaptive → Causal-only → Decomp-only → Full Pure → Hybrid.

API: run_ablation_matrix(case="C1", seeds=5) returns dict.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.config import REPO_ROOT


def _read(path: Path) -> dict | list | None:
    if not path.exists():
        return None
    with open(path, "r") as f:
        return json.load(f)


def _median(vals: list[float]) -> float | None:
    return float(np.median(vals)) if vals else None


def run_ablation_matrix(case: str = "C1", seeds: int = 5) -> list[dict]:
    """Return list of model dicts with metrics, seed_count, source_artifact."""
    r = Path(REPO_ROOT)
    rows: list[dict] = []

    def _add_row(model: str, metrics: dict, seed_count: int | None = None,
                 source: str = "", calibration_mode: bool = False):
        row = {"model": model, "source_artifact": source,
               "seed_count": seed_count if seed_count is not None else "-",
               "calibration_mode": calibration_mode}
        row.update(metrics)
        rows.append(row)

    # ---- Vanilla PINN (T010) ----
    vanilla_dir = r / "results" / "vanilla" / case
    vanilla_records = []
    if vanilla_dir.exists():
        for sd in vanilla_dir.iterdir():
            if sd.is_dir():
                for ic in ["hard_ic", "soft_ic"]:
                    p = sd / ic / "metrics.json"
                    if p.exists():
                        try:
                            d = _read(p)
                            if d:
                                vanilla_records.append(d)
                        except Exception:
                            pass
    if vanilla_records:
        # Extract from vanilla's nested structure
        gl2, cl2 = [], []
        for rec in vanilla_records:
            windows = rec.get("windows", {})
            if "global_L2" in rec:
                gl2.append(rec["global_L2"])
            elif isinstance(windows, dict) and "global" in windows:
                wg = windows["global"]
                if isinstance(wg, dict) and "relative_L2_R" in wg:
                    gl2.append(wg["relative_L2_R"])
        _add_row("Vanilla PINN",
                 {"global_L2": _median(gl2), "collapse_L2": _median(cl2)},
                 seed_count=len(vanilla_records),
                 source="results/vanilla/")

    # ---- A3: Log-radius (T011) ----
    a3_l = _read(r / "results/ablation/A3/log_radius_metrics.json")
    a3_v = _read(r / "results/ablation/A3/vanilla_metrics.json")
    if a3_l:
        _add_row("+ Log-radius (A3)", {
            k: a3_l.get(k) for k in ("global_L2", "collapse_L2")},
            source="results/ablation/A3/")
    if a3_v:
        _add_row("Vanilla (A3 baseline)", {
            k: a3_v.get(k) for k in ("global_L2", "collapse_L2")},
            source="results/ablation/A3/")

    # ---- A4: Adaptive (T012) ----
    a4 = _read(r / "results/ablation/A4/adaptive_vs_uniform.json")
    if a4:
        for mode in ("adaptive", "uniform"):
            if isinstance(a4, dict) and mode in a4:
                metrics = {k: a4[mode].get(k) for k in ("global_L2", "collapse_L2")}
                _add_row(f"{'Adaptive' if mode == 'adaptive' else 'Uniform'} (A4)",
                         metrics, source="results/ablation/A4/")

    # ---- A5: Causal (T013) ----
    a5 = _read(r / "results/ablation/A5_causal/causal_vs_full.json")
    if a5 and isinstance(a5, dict):
        for mode in ("causal", "full_domain"):
            if mode in a5 and isinstance(a5[mode], dict):
                m = a5[mode]
                _add_row(f"{mode.replace('_',' ').title()} (A5)", {
                    k: m.get(k) for k in ("global_L2", "collapse_L2", "phase_L2",
                                          "t_c_error_rel", "R_min_error_rel")},
                    source="results/ablation/A5_causal/")

    # ---- A6: Decomp (T014) ----
    a6 = _read(r / "results/ablation/A6_decomp/comparison_5seeds.json")
    if a6 and isinstance(a6, dict) and "seeds" in a6:
        for mode in ("decomposition", "causal"):
            vals = {}
            for sdata in a6["seeds"].values():
                if isinstance(sdata, dict) and mode in sdata:
                    for k, v in sdata[mode].items():
                        vals.setdefault(k, []).append(v)
            if vals:
                _add_row(f"{mode.title()} (A6)", {k: _median(v) for k, v in vals.items()},
                         seed_count=len(vals.get("global_L2", [])),
                         source="results/ablation/A6_decomp/")

    # ---- T016: Full Pure ----
    pure = _read(r / "results/pure_pinn" / case / "metrics.json")
    if pure and isinstance(pure, list):
        keys = [k for k in pure[0] if k != "seed"]
        vals = {k: [m[k] for m in pure if k in m] for k in keys}
        _add_row("Full Pure PINN (T016)", {k: _median(v) for k, v in vals.items()},
                 seed_count=len(pure), source="results/pure_pinn/",
                 calibration_mode=True)

    # ---- T017: Hybrid ----
    hybrid_path = r / "results/hybrid_pinn" / case / "collapse_focused" / "anchors_10" / "metrics.json"
    hybrid = _read(hybrid_path)
    if hybrid and isinstance(hybrid, list):
        keys = [k for k in hybrid[0] if k != "seed"]
        vals = {k: [m[k] for m in hybrid if k in m] for k in keys}
        _add_row("Hybrid PINN (T017)", {k: _median(v) for k, v in vals.items()},
                 seed_count=len(hybrid), source="results/hybrid_pinn/",
                 calibration_mode=True)

    return rows


def format_ablation_table(rows: list[dict]) -> str:
    if not rows:
        return "| No data |\n"
    all_keys = set()
    for row in rows:
        all_keys.update(k for k in row if k not in ("model", "source_artifact", "seed_count", "calibration_mode"))
    sorted_keys = sorted(all_keys)

    header = ["Model"] + sorted_keys + ["seeds", "source", "calib"]
    lines = [
        "| " + " | ".join(header) + " |\n",
        "|" + "---|" * len(header) + "\n",
    ]
    for row in rows:
        vals = [row["model"]]
        for k in sorted_keys:
            v = row.get(k)
            vals.append(f"{v:.4e}" if v is not None else "-")
        vals.append(str(row.get("seed_count", "-")))
        vals.append(row.get("source_artifact", "-"))
        vals.append("yes" if row.get("calibration_mode") else "no")
        lines.append("| " + " | ".join(vals) + " |\n")
    return "".join(lines)
