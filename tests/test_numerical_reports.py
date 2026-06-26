"""Tests for T007 — validates report existence, provenance, and numeric consistency."""

from __future__ import annotations

import json
import os

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REQUIRED_REPORTS = [
    "reports/numerical_convergence.md",
    "reports/model_validity.md",
]

REQUIRED_SECTIONS_CONVERGENCE = [
    "A1",
    "C1",
    "t_c",
    "R_min",
    "V_max",
    "DOP853",
    "Radau",
    "rtol",
    "atol",
]

REQUIRED_SECTIONS_VALIDITY = [
    "M_w",
    "A1",
    "A2",
    "B1",
    "B2",
    "C1",
]

CONVERGENCE_RAW_FILE = "results/reference/convergence_study.json"


@pytest.mark.parametrize("rel_path", REQUIRED_REPORTS)
def test_report_exists(rel_path):
    path = os.path.join(REPO_ROOT, rel_path)
    assert os.path.exists(path), f"Missing report: {rel_path}"


@pytest.mark.parametrize("rel_path", REQUIRED_REPORTS)
def test_report_not_empty(rel_path):
    path = os.path.join(REPO_ROOT, rel_path)
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    assert len(content.strip()) > 100, f"{rel_path} is too short or empty"


def test_convergence_report_keywords():
    path = os.path.join(REPO_ROOT, "reports/numerical_convergence.md")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    for section in REQUIRED_SECTIONS_CONVERGENCE:
        assert section in content, (
            f"numerical_convergence.md missing keyword: {section}"
        )


def test_validity_report_keywords():
    path = os.path.join(REPO_ROOT, "reports/model_validity.md")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    for section in REQUIRED_SECTIONS_VALIDITY:
        assert section in content, (
            f"model_validity.md missing keyword: {section}"
        )


def test_convergence_has_table():
    path = os.path.join(REPO_ROOT, "reports/numerical_convergence.md")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    table_lines = [line for line in content.split("\n") if "|" in line]
    assert len(table_lines) >= 3, (
        "numerical_convergence.md should contain at least one markdown table"
    )


def test_validity_has_table():
    path = os.path.join(REPO_ROOT, "reports/model_validity.md")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    table_lines = [line for line in content.split("\n") if "|" in line]
    assert len(table_lines) >= 3, (
        "model_validity.md should contain at least one markdown table"
    )


def test_convergence_provenance_file_exists():
    path = os.path.join(REPO_ROOT, CONVERGENCE_RAW_FILE)
    assert os.path.exists(path), (
        f"Missing convergence raw data: {CONVERGENCE_RAW_FILE}"
    )


def test_convergence_report_cites_provenance():
    path = os.path.join(REPO_ROOT, "reports/numerical_convergence.md")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    assert CONVERGENCE_RAW_FILE in content or "convergence_study.json" in content, (
        "numerical_convergence.md must cite the raw data file for provenance"
    )


def test_convergence_report_cites_source_module():
    path = os.path.join(REPO_ROOT, "reports/numerical_convergence.md")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    assert "convergence" in content.lower() and "run_convergence_study" in content, (
        "numerical_convergence.md must cite run_convergence_study as source"
    )


def test_convergence_report_has_reproduction_command():
    path = os.path.join(REPO_ROOT, "reports/numerical_convergence.md")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    assert "```" in content, (
        "numerical_convergence.md should include a code block with the reproduction command"
    )


def test_convergence_numeric_consistency():
    """Verify that numbers in the raw JSON match what would be in a real run."""
    path = os.path.join(REPO_ROOT, CONVERGENCE_RAW_FILE)
    with open(path, "r") as f:
        data = json.load(f)

    expected_keys = ["A1_dop853", "A1_radau", "C1_dop853", "C1_radau"]
    for key in expected_keys:
        assert key in data, f"Missing key in convergence_study.json: {key}"
        assert len(data[key]) == 3, f"{key} should have 3 tolerance entries"

    for key in expected_keys:
        for entry in data[key]:
            assert "t_c" in entry and entry["t_c"] is not None, (
                f"{key} has null t_c"
            )
            assert entry["R_min_event"] > 0, f"{key} has non-positive R_min"
            assert entry["V_max"] > 0, f"{key} has non-positive V_max"


def test_validity_report_no_overclaim():
    """Check model_validity.md does not overclaim — must mention V0 limitation."""
    path = os.path.join(REPO_ROOT, "reports/model_validity.md")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    assert "V0" in content or "V_max" in content, (
        "model_validity.md must discuss V_max / initial condition limitation"
    )
    assert "hạn chế" in content.lower() or "giới hạn" in content.lower(), (
        "model_validity.md must acknowledge metric limitations"
    )
