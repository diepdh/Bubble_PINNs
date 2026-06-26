"""Tests for T008 — evaluation metrics module."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import (
    MAE,
    RMSE,
    NRMSE,
    max_pointwise_error,
    relative_L2,
)
from src.evaluation.collapse_metrics import (
    check_spurious_oscillations,
    compute_Rmin_error,
    compute_t_c_error,
    compute_Vmax_error,
    full_report,
)
from src.evaluation.windows import (
    get_collapse_window,
    get_global_window,
    get_pre_collapse_window,
    get_rebound_window,
)


# ─── Windows tests ─────────────────────────────────────────


def test_global_window_all_true():
    t = np.linspace(0, 1, 100)
    mask = get_global_window(t)
    assert mask.dtype == bool
    assert np.all(mask)
    assert mask.shape == t.shape


def test_collapse_window_size():
    t = np.linspace(0, 1, 1000)
    t_c = 0.5
    mask = get_collapse_window(t, t_c, delta_fraction=0.1)
    half = 0.1 * t_c
    expected = np.abs(t - t_c) <= half
    assert np.array_equal(mask, expected)


def test_collapse_window_no_overlap_with_rebound():
    t = np.linspace(0, 1, 1000)
    t_c = 0.5
    collapse = get_collapse_window(t, t_c, delta_fraction=0.1)
    rebound = get_rebound_window(t, t_c, delta_fraction=0.1)
    overlap = collapse & rebound
    assert np.sum(overlap) == 0, "collapse and rebound windows must not overlap"


def test_pre_collapse_all_before():
    t = np.linspace(0, 1, 100)
    t_c = 0.5
    mask = get_pre_collapse_window(t, t_c)
    assert np.all(mask[:50])
    assert not np.any(mask[50:])


def test_rebound_after_collapse():
    t = np.linspace(0, 1, 100)
    t_c = 0.5
    mask = get_rebound_window(t, t_c, delta_fraction=0.1)
    rebound_start = t_c * 1.1
    assert np.all(mask[t >= rebound_start])
    assert not np.any(mask[t < rebound_start])


def test_collapse_window_none_tc():
    t = np.linspace(0, 1, 100)
    mask = get_collapse_window(t, None)
    assert np.sum(mask) == 0


# ─── Metrics tests ─────────────────────────────────────────


def test_metrics_zero_when_pred_equals_ref():
    x = np.random.rand(100)
    assert relative_L2(x, x) == 0.0
    assert MAE(x, x) == 0.0
    assert RMSE(x, x) == 0.0
    assert max_pointwise_error(x, x) == 0.0


def test_nrmse_zero_when_pred_equals_ref():
    x = np.linspace(0, 1, 50)
    assert NRMSE(x, x) == 0.0


def test_relative_L2_positive():
    pred = np.array([1.0, 2.0, 3.0])
    ref = np.array([0.0, 0.0, 0.0])
    assert relative_L2(pred, ref) > 0.0


def test_MAE_positive():
    pred = np.array([1.0, 2.0])
    ref = np.array([0.0, 0.0])
    assert MAE(pred, ref) > 0.0


# ─── Collapse metrics tests ────────────────────────────────


def test_t_c_error_zero():
    err = compute_t_c_error(0.5, 0.5)
    assert err["absolute_error"] == 0.0
    assert err["relative_error"] == 0.0


def test_t_c_error_none():
    err = compute_t_c_error(None, 0.5)
    assert err["absolute_error"] is None


def test_Rmin_error_zero():
    err = compute_Rmin_error(1e-5, 1e-5)
    assert err["absolute_error"] == 0.0
    assert err["relative_error"] == 0.0


def test_Vmax_error_zero():
    err = compute_Vmax_error(10.0, 10.0)
    assert err["absolute_error"] == 0.0
    assert err["relative_error"] == 0.0


def test_check_spurious_oscillations_detects():
    t = np.linspace(0, 1, 2000)
    t_c = 0.5
    window = get_collapse_window(t, t_c, delta_fraction=0.2)
    R_oscillating = np.sin(200 * t)  # ~31.8 cycles -> nhiều zero-crossings
    result = check_spurious_oscillations(R_oscillating, t, t_c, window, n_crossings_threshold=5)
    assert result["has_spurious_oscillations"]


def test_check_spurious_oscillations_clean():
    t = np.linspace(0, 1, 500)
    t_c = 0.5
    window = get_collapse_window(t, t_c, delta_fraction=0.2)
    R_smooth = np.exp(-10 * (t - t_c) ** 2)  # không dao động
    result = check_spurious_oscillations(R_smooth, t, t_c, window, n_crossings_threshold=5)
    assert not result["has_spurious_oscillations"]


# ─── full_report integration test ──────────────────────────


def test_full_report_pred_equals_ref():
    t = np.linspace(0, 1, 500)
    R = 1.0 + 0.1 * np.sin(2 * np.pi * t)
    V = 0.1 * np.cos(2 * np.pi * t)
    t_c = 0.5
    R_min_event = float(np.min(R))

    report = full_report(t, R, V, t, R, V, ref_t_c=t_c, R_min_event=R_min_event, V_max_ref=float(np.max(np.abs(V))))

    # All windows present
    for wname in ["global", "collapse", "pre_collapse", "rebound"]:
        assert wname in report["windows"], f"missing window: {wname}"

    # Global window errors should be zero
    gw = report["windows"]["global"]
    assert gw["relative_L2_R"] == 0.0
    assert gw["MAE_R"] == 0.0
    assert gw["RMSE_R"] == 0.0
    assert gw["max_pointwise_R"] == 0.0

    # Event errors zero
    assert report["events"]["t_c_error"]["absolute_error"] == 0.0
    assert report["events"]["R_min_error"]["absolute_error"] == 0.0
    assert report["events"]["V_max_error"]["absolute_error"] == 0.0


def test_full_report_keys():
    t = np.linspace(0, 1, 100)
    R = np.ones_like(t)
    V = np.zeros_like(t)
    report = full_report(t, R, V, t, R, V, ref_t_c=0.5, R_min_event=1.0, V_max_ref=0.0)
    assert "windows" in report
    assert "events" in report
    assert report["events"]["spurious_oscillations"] is not None


def test_full_report_t_c_error_detects_mismatch():
    """t_c_error > 0 when pred_t_c != ref_t_c."""
    t = np.linspace(0, 1, 500)
    R = np.ones_like(t)
    V = np.zeros_like(t)
    report = full_report(
        t, R, V, t, R, V,
        ref_t_c=0.5,
        pred_t_c=0.6,
        R_min_event=1.0,
    )
    assert report["events"]["t_c_error"]["absolute_error"] > 0.0
    assert report["events"]["t_c_error"]["relative_error"] > 0.0


def test_full_report_vmax_error_not_zero_when_ref_is_zero():
    """V_max_error must not be forced to zero when V_max_ref == 0.0."""
    t = np.linspace(0, 1, 100)
    R = np.ones_like(t)
    V_pred = np.ones_like(t) * 5.0
    V_ref = np.ones_like(t) * 0.0
    report = full_report(
        t, R, V_pred, t, R, V_ref,
        ref_t_c=0.5,
        R_min_event=1.0,
        V_max_ref=0.0,
    )
    assert report["events"]["V_max_error"]["absolute_error"] == 5.0
    assert report["events"]["V_max_error"]["relative_error"] == float("inf")


def test_full_report_collapse_window_no_nan():
    """Collapse window should not return NaN when all values are valid."""
    t = np.linspace(0, 1, 100)
    R = 1.0 - 0.5 * t
    V = -0.5 * np.ones_like(t)
    report = full_report(t, R, V, t, R, V, ref_t_c=0.5, R_min_event=0.75, V_max_ref=0.5)
    cw = report["windows"]["collapse"]
    for key, val in cw.items():
        if key == "n_points":
            continue
        if val is not None:
            assert np.isfinite(val), f"collapse window {key} is not finite"
