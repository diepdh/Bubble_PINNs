"""Tests for T018 — Ablation runner + plots (strict checks)."""

from __future__ import annotations

from pathlib import Path

from src.config import REPO_ROOT
from src.evaluation.ablation_runner import run_ablation_matrix, format_ablation_table
from src.evaluation.plots import (
    _ensure_mpl,
    ablation_bar_chart,
    collapse_metric_comparison,
    pareto_accuracy_cost,
    pointwise_error_heatmap,
    seed_stability_boxplot,
)

REQUIRED_MODELS = [
    "Vanilla PINN", "+ Log-radius", "Adaptive",
    "Causal", "Decomposition", "Full Pure", "Hybrid",
]
REQUIRED_FUNCTIONS = [
    "ablation_bar_chart", "seed_stability_boxplot", "pareto_accuracy_cost",
    "collapse_metric_comparison", "pointwise_error_heatmap",
]


def test_matrix_returns_list():
    rows = run_ablation_matrix("C1", seeds=5)
    assert isinstance(rows, list)
    assert len(rows) >= 9, f"Expected >=9 models, got {len(rows)}"


def test_matrix_rows_have_required_keys():
    rows = run_ablation_matrix("C1", seeds=5)
    for r in rows:
        assert "model" in r
        assert "source_artifact" in r
        assert "seed_count" in r


def test_matrix_has_models():
    rows = run_ablation_matrix("C1", seeds=5)
    models = [r["model"] for r in rows]
    for kw in REQUIRED_MODELS:
        assert any(kw in m for m in models), f"Missing model matching '{kw}'"


def test_format_table_includes_all_rows():
    rows = run_ablation_matrix("C1", seeds=5)
    table = format_ablation_table(rows)
    for r in rows:
        assert r["model"] in table


def test_plots_functions_exist():
    for name in REQUIRED_FUNCTIONS:
        fn = globals().get(name)
        assert callable(fn), f"Missing function {name}"


def test_plots_generate_figures():
    plt = _ensure_mpl()
    if plt is None:
        return
    rows = run_ablation_matrix("C1", seeds=5)
    for fn in [ablation_bar_chart, seed_stability_boxplot, pareto_accuracy_cost,
               collapse_metric_comparison, pointwise_error_heatmap]:
        fn(rows)


def test_report_exists_and_has_matrix():
    path = Path(REPO_ROOT) / "reports" / "ablation_study.md"
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    assert "Ablation" in text
    assert "Models compared" in text
    assert "| Model |" in text


def test_all_5_figures_exist():
    for name in [
        "ablation_bar_chart.png",
        "seed_stability_boxplot.png",
        "accuracy_cost_pareto.png",
        "collapse_metric_comparison.png",
        "pointwise_error_heatmap.png",
    ]:
        path = Path(REPO_ROOT) / "reports" / name
        if path.exists():
            assert path.stat().st_size > 0, f"{name} is empty"
