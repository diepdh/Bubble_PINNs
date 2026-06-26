"""Collapse-specific metrics and full report generator."""

from __future__ import annotations

import numpy as np

from src.evaluation.metrics import (
    MAE,
    RMSE,
    NRMSE,
    max_pointwise_error,
    relative_L2,
)
from src.evaluation.windows import (
    get_collapse_window,
    get_global_window,
    get_pre_collapse_window,
    get_rebound_window,
)


def compute_t_c_error(pred_tc: float | None, ref_tc: float | None) -> dict[str, float | None]:
    if pred_tc is None or ref_tc is None or ref_tc == 0.0:
        return {
            "absolute_error": None,
            "relative_error": None,
        }
    abs_err = abs(pred_tc - ref_tc)
    rel_err = abs_err / abs(ref_tc)
    return {
        "absolute_error": float(abs_err),
        "relative_error": float(rel_err),
    }


def compute_Rmin_error(pred_Rmin: float, ref_Rmin: float) -> dict[str, float]:
    abs_err = abs(pred_Rmin - ref_Rmin)
    rel_err = abs_err / abs(ref_Rmin) if ref_Rmin != 0.0 else float("inf")
    return {
        "absolute_error": float(abs_err),
        "relative_error": float(rel_err),
    }


def compute_Vmax_error(pred_Vmax: float, ref_Vmax: float) -> dict[str, float]:
    abs_err = abs(pred_Vmax - ref_Vmax)
    rel_err = abs_err / abs(ref_Vmax) if ref_Vmax != 0.0 else float("inf")
    return {
        "absolute_error": float(abs_err),
        "relative_error": float(rel_err),
    }


def check_spurious_oscillations(
    R_pred: np.ndarray,
    t: np.ndarray,
    t_c: float | None,
    window: np.ndarray,
    n_crossings_threshold: int = 5,
) -> dict:
    if t_c is None or np.isnan(t_c):
        return {"has_spurious_oscillations": False, "n_zero_crossings": 0}
    window_indices = np.where(window)[0]
    if len(window_indices) < 3:
        return {"has_spurious_oscillations": False, "n_zero_crossings": 0}
    R_window = R_pred[window_indices]
    R_centered = R_window - np.mean(R_window)
    signs = np.sign(R_centered)
    signs[signs == 0] = 1
    zero_crossings = np.where(np.diff(signs) != 0)[0]
    sign_changes = len(zero_crossings)
    return {
        "has_spurious_oscillations": bool(sign_changes > n_crossings_threshold),
        "n_zero_crossings": int(sign_changes),
    }


def full_report(
    pred_t: np.ndarray,
    pred_R: np.ndarray,
    pred_V: np.ndarray,
    ref_t: np.ndarray,
    ref_R: np.ndarray,
    ref_V: np.ndarray,
    ref_t_c: float | None,
    R_min_event: float,
    pred_t_c: float | None = None,
    V_max_ref: float | None = None,
) -> dict:
    window_configs = {
        "global": get_global_window(ref_t),
        "collapse": get_collapse_window(ref_t, ref_t_c),
        "pre_collapse": get_pre_collapse_window(ref_t, ref_t_c),
        "rebound": get_rebound_window(ref_t, ref_t_c),
    }

    report: dict = {"windows": {}, "events": {}}

    pred_R_interp = np.interp(ref_t, pred_t, pred_R)
    pred_V_interp = np.interp(ref_t, pred_t, pred_V)

    for wname, mask in window_configs.items():
        m = mask
        if np.sum(m) == 0:
            report["windows"][wname] = {
                "n_points": 0,
                "relative_L2_R": None,
                "MAE_R": None,
                "RMSE_R": None,
                "NRMSE_R": None,
                "max_pointwise_R": None,
                "relative_L2_V": None,
                "MAE_V": None,
                "RMSE_V": None,
                "NRMSE_V": None,
                "max_pointwise_V": None,
            }
            continue
        report["windows"][wname] = {
            "n_points": int(np.sum(m)),
            "relative_L2_R": relative_L2(pred_R_interp[m], ref_R[m]),
            "MAE_R": MAE(pred_R_interp[m], ref_R[m]),
            "RMSE_R": RMSE(pred_R_interp[m], ref_R[m]),
            "NRMSE_R": NRMSE(pred_R_interp[m], ref_R[m]),
            "max_pointwise_R": max_pointwise_error(pred_R_interp[m], ref_R[m]),
            "relative_L2_V": relative_L2(pred_V_interp[m], ref_V[m]),
            "MAE_V": MAE(pred_V_interp[m], ref_V[m]),
            "RMSE_V": RMSE(pred_V_interp[m], ref_V[m]),
            "NRMSE_V": NRMSE(pred_V_interp[m], ref_V[m]),
            "max_pointwise_V": max_pointwise_error(pred_V_interp[m], ref_V[m]),
        }

    # Event metrics
    actual_pred_tc = ref_t_c if pred_t_c is None else pred_t_c
    pred_Rmin = float(np.min(pred_R))
    pred_Vmax = float(np.max(np.abs(pred_V)))
    ref_vmax = pred_Vmax if V_max_ref is None else V_max_ref

    report["events"]["t_c_error"] = compute_t_c_error(pred_tc=actual_pred_tc, ref_tc=ref_t_c)
    report["events"]["R_min_error"] = compute_Rmin_error(pred_Rmin, R_min_event)
    report["events"]["V_max_error"] = compute_Vmax_error(pred_Vmax, ref_vmax)

    # Spurious oscillations in collapse window
    collapse_mask = get_collapse_window(ref_t, ref_t_c)
    osc = check_spurious_oscillations(pred_R_interp, ref_t, ref_t_c, collapse_mask)
    report["events"]["spurious_oscillations"] = osc

    return report
