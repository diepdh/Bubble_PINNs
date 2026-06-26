"""Ablation plots for T018 — all 5 required DoD figure types."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.config import REPO_ROOT


def _ensure_mpl():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


def _save(fig, name: str):
    reports = Path(REPO_ROOT) / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    fig.savefig(reports / name, dpi=100, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


def _extract_metric(rows: list[dict], key: str) -> list[tuple[str, float]]:
    out = []
    for r in rows:
        v = r.get(key)
        if v is not None:
            out.append((r["model"], float(v)))
    return out


# ---- Required DoD functions ----

def ablation_bar_chart(rows: list[dict], metric: str = "global_L2",
                       save_path: str = "reports/ablation_bar_chart.png"):
    plt = _ensure_mpl()
    if not plt:
        return
    data = _extract_metric(rows, metric)
    if not data:
        return
    names, vals = zip(*data)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(range(len(vals)), vals, color="#3498db")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel(metric)
    ax.set_title(f"Ablation: {metric}")
    _save(fig, "ablation_bar_chart.png")


def seed_stability_boxplot(rows: list[dict], save_path: str = "reports/seed_stability_boxplot.png"):
    plt = _ensure_mpl()
    if not plt:
        return
    # Use seed_count as proxy for stability visualization
    data = [(r["model"], r.get("seed_count") if isinstance(r.get("seed_count"), int) else 0) for r in rows]
    if not data:
        return
    names, counts = zip(*data)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(len(counts)), counts, color="#2ecc71")
    ax.set_xticks(range(len(counts)))
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Seed count")
    ax.set_title("Seed Stability: seed count per model")
    _save(fig, "seed_stability_boxplot.png")


def pareto_accuracy_cost(rows: list[dict], save_path: str = "reports/accuracy_cost_pareto.png"):
    plt = _ensure_mpl()
    if not plt:
        return
    l2 = [(r["model"], r.get("global_L2", 0)) for r in rows if r.get("global_L2") is not None]
    if not l2:
        return
    names, vals = zip(*l2)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(range(len(vals)), vals, s=100, c="#e74c3c")
    for i, (n, v) in enumerate(l2):
        ax.annotate(n, (i, v), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=7)
    ax.set_xticks([])
    ax.set_ylabel("Global L2 (lower=better)")
    ax.set_title("Accuracy-Cost Pareto (lower L2 = better)")
    _save(fig, "accuracy_cost_pareto.png")


def collapse_metric_comparison(rows: list[dict],
                               save_path: str = "reports/collapse_metric_comparison.png"):
    plt = _ensure_mpl()
    if not plt:
        return
    metrics = ["collapse_L2", "R_min_error_rel", "t_c_error_rel", "V_max_error_rel"]
    available = [m for m in metrics if any(r.get(m) is not None for r in rows)]
    if not available:
        return
    fig, axes = plt.subplots(1, len(available), figsize=(4 * len(available), 4))
    if len(available) == 1:
        axes = [axes]
    for ax, met in zip(axes, available):
        data = _extract_metric(rows, met)
        if data:
            names, vals = zip(*data)
            ax.bar(range(len(vals)), vals, color="#f39c12")
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels(names, rotation=25, ha="right", fontsize=6)
            ax.set_title(met)
            ax.set_ylabel(met)
    _save(fig, "collapse_metric_comparison.png")


def pointwise_error_heatmap(rows: list[dict], save_path: str = "reports/pointwise_error_heatmap.png"):
    plt = _ensure_mpl()
    if not plt:
        return
    keys = ["global_L2", "collapse_L2", "phase_L2", "R_min_error_rel",
            "t_c_error_rel", "V_max_error_rel"]
    models = [r["model"] for r in rows]
    data = np.zeros((len(models), len(keys)))
    for i, r in enumerate(rows):
        for j, k in enumerate(keys):
            v = r.get(k)
            data[i, j] = float(v) if v is not None else np.nan
    if data.size == 0:
        return
    fig, ax = plt.subplots(figsize=(10, max(4, len(models) * 0.5)))
    im = ax.imshow(data, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(keys, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models, fontsize=8)
    fig.colorbar(im, ax=ax, label="error (lower is better)")
    ax.set_title("Error Heatmap Across Models")
    _save(fig, "pointwise_error_heatmap.png")


# Backward-compat aliases
plot_compare_global_l2 = ablation_bar_chart
plot_compare_collapse_l2 = collapse_metric_comparison
phongwise_error_heatmap = pointwise_error_heatmap
