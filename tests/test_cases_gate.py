"""Gate test for T006 — validates real reference artifacts."""

from __future__ import annotations

import os

import numpy as np
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_DIR = os.path.join(REPO_ROOT, "results", "reference")

ALL_CASES = ["A1", "A2", "B1", "B2", "C1"]
REQUIRED_KEYS = {"t", "R", "V", "t_c", "R_min_event", "V_max", "M_w"}
LIGHT_CASES = {"A1", "A2", "B1", "B2"}  # epsilon < 0.1


@pytest.fixture(scope="session")
def ref_dir():
    assert os.path.isdir(REF_DIR), f"Reference directory not found: {REF_DIR}"
    return REF_DIR


@pytest.mark.parametrize("case", ALL_CASES)
@pytest.mark.parametrize("method", ["dop853", "radau"])
def test_artifact_exists(case, method, ref_dir):
    path = os.path.join(ref_dir, f"{case}_{method}.npz")
    assert os.path.exists(path), f"Missing artifact: {case}_{method}.npz"


@pytest.mark.parametrize("case", ALL_CASES)
@pytest.mark.parametrize("method", ["dop853", "radau"])
def test_artifact_keys(case, method, ref_dir):
    path = os.path.join(ref_dir, f"{case}_{method}.npz")
    data = np.load(path, allow_pickle=True)
    missing = REQUIRED_KEYS - set(data.keys())
    assert not missing, f"{case}_{method}.npz missing keys: {missing}"


@pytest.mark.parametrize("case", ALL_CASES)
@pytest.mark.parametrize("method", ["dop853", "radau"])
def test_artifact_nonempty(case, method, ref_dir):
    path = os.path.join(ref_dir, f"{case}_{method}.npz")
    data = np.load(path, allow_pickle=True)
    assert len(data["t"]) > 0, f"{case}_{method}.npz has empty t array"
    assert len(data["R"]) > 0, f"{case}_{method}.npz has empty R array"


@pytest.mark.parametrize("case", ALL_CASES)
def test_artifact_positive_radius(case, ref_dir):
    for method in ["dop853", "radau"]:
        path = os.path.join(ref_dir, f"{case}_{method}.npz")
        data = np.load(path, allow_pickle=True)
        assert np.all(data["R"] > 0), f"{case}_{method}.npz has non-positive R values"


@pytest.mark.parametrize("case", ALL_CASES)
def test_artifact_event_metrics(case, ref_dir):
    for method in ["dop853", "radau"]:
        path = os.path.join(ref_dir, f"{case}_{method}.npz")
        data = np.load(path, allow_pickle=True)
        t_c = float(data["t_c"])
        r_min = float(data["R_min_event"])
        assert t_c > 0, f"{case}_{method}.npz t_c must be positive, got {t_c}"
        assert r_min > 0, f"{case}_{method}.npz R_min_event must be positive, got {r_min}"


def test_cross_validation_light_cases(ref_dir):
    """relative t_c diff ≤ 1e-5 for A1/A2/B1/B2."""
    for case in LIGHT_CASES:
        dop = np.load(os.path.join(ref_dir, f"{case}_dop853.npz"), allow_pickle=True)
        rad = np.load(os.path.join(ref_dir, f"{case}_radau.npz"), allow_pickle=True)
        tc_dop = float(dop["t_c"])
        tc_rad = float(rad["t_c"])
        max_val = max(abs(tc_dop), abs(tc_rad))
        rel_diff = abs(tc_dop - tc_rad) / max_val if max_val > 0 else 0.0
        assert rel_diff <= 1e-5, (
            f"{case}: relative t_c diff = {rel_diff:.2e} (threshold 1e-5)"
        )


def test_cross_validation_c1(ref_dir):
    """relative t_c diff ≤ 1e-4 for C1."""
    dop = np.load(os.path.join(ref_dir, "C1_dop853.npz"), allow_pickle=True)
    rad = np.load(os.path.join(ref_dir, "C1_radau.npz"), allow_pickle=True)
    tc_dop = float(dop["t_c"])
    tc_rad = float(rad["t_c"])
    max_val = max(abs(tc_dop), abs(tc_rad))
    rel_diff = abs(tc_dop - tc_rad) / max_val if max_val > 0 else 0.0
    assert rel_diff <= 1e-4, (
        f"C1: relative t_c diff = {rel_diff:.2e} (threshold 1e-4)"
    )


def test_no_radius_guard_triggered(ref_dir):
    """No case should have RADIUS_GUARD_TRIGGERED in reference artifacts."""
    for case in ALL_CASES:
        for method in ["dop853", "radau"]:
            path = os.path.join(ref_dir, f"{case}_{method}.npz")
            data = np.load(path, allow_pickle=True)
            flags = data.get("solver_flags")
            if flags is not None and len(flags) > 0:
                for flag in flags:
                    assert "RADIUS_GUARD" not in str(flag), (
                        f"{case}_{method}.npz has RADIUS_GUARD_TRIGGERED"
                    )
