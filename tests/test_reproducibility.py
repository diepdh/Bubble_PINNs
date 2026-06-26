"""Tests for T019 — Reproducibility package (executes reproduce_all.py)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from src.config import REPO_ROOT


REQUIRED_REPORTS = [
    "reports/technical_report.md",
    "reports/reproducibility_guide.md",
    "reports/paper_outline.md",
]


def test_all_reports_exist():
    for path in REQUIRED_REPORTS:
        assert (Path(REPO_ROOT) / path).exists(), f"Missing {path}"


def test_reports_have_content():
    for path in REQUIRED_REPORTS:
        p = Path(REPO_ROOT) / path
        if p.exists():
            text = p.read_text(encoding="utf-8")
            assert len(text) > 100, f"{path} too short ({len(text)} chars)"


def test_reproduce_script_runs_smoke():
    """Execute reproduce_all.py --smoke and verify it completes."""
    import os
    script = Path(REPO_ROOT) / "scripts" / "reproduce_all.py"
    assert script.exists()
    r = subprocess.run(
        [sys.executable, str(script), "--smoke"],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=300,
    )
    assert r.returncode == 0, f"reproduce_all.py failed:\n{r.stderr[-500:] if r.stderr else r.stdout[-500:]}"


def test_required_artifacts_exist():
    checks = [
        ("results/pure_pinn/C1/metrics.json", "Full pure PINN"),
        ("reports/ablation_study.md", "Ablation study"),
        ("reports/full_pure_pinn_results.md", "Full pure report"),
        ("reports/hybrid_pinn_results.md", "Hybrid report"),
        ("results/reference/B2_dop853.npz", "Reference B2"),
        ("results/reference/C1_dop853.npz", "Reference C1"),
    ]
    for rel, desc in checks:
        assert (Path(REPO_ROOT) / rel).exists(), f"Missing {desc} at {rel}"


def test_technical_report_has_sections():
    p = Path(REPO_ROOT) / "reports" / "technical_report.md"
    if not p.exists():
        return
    text = p.read_text(encoding="utf-8")
    for section in ["Objective", "Methods", "Results", "Limitations",
                     "Wall Mach", "Figure Checklist", "Reproducibility"]:
        assert section in text, f"Missing '{section}' in technical_report.md"


def test_paper_outline_has_structure():
    p = Path(REPO_ROOT) / "reports" / "paper_outline.md"
    if not p.exists():
        return
    text = p.read_text(encoding="utf-8")
    for section in ["Introduction", "Methods", "Results", "Conclusion"]:
        assert section in text, f"Missing '{section}' in paper_outline.md"


def test_ablation_report_has_9_rows():
    p = Path(REPO_ROOT) / "reports" / "ablation_study.md"
    if not p.exists():
        return
    text = p.read_text(encoding="utf-8")
    table_rows = [line for line in text.split("\n") if line.startswith("| ") and "|" in line[2:]]
    # Count data rows (exclude header/separator)
    data_rows = [r for r in table_rows if "---" not in r and "Model" not in r]
    assert len(data_rows) >= 9, f"Expected >=9 data rows, got {len(data_rows)}"
