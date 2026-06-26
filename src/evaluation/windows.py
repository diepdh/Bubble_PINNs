"""Window index masks for evaluation."""

from __future__ import annotations

import numpy as np


def get_global_window(t: np.ndarray) -> np.ndarray:
    return np.ones_like(t, dtype=bool)


def get_collapse_window(
    t: np.ndarray,
    t_c: float | None,
    delta_fraction: float = 0.1,
) -> np.ndarray:
    if t_c is None or np.isnan(t_c):
        return np.zeros_like(t, dtype=bool)
    half_width = delta_fraction * np.abs(t_c)
    return np.abs(t - t_c) <= half_width


def get_pre_collapse_window(
    t: np.ndarray,
    t_c: float | None,
) -> np.ndarray:
    if t_c is None or np.isnan(t_c):
        return np.zeros_like(t, dtype=bool)
    return t < t_c


def get_rebound_window(
    t: np.ndarray,
    t_c: float | None,
    delta_fraction: float = 0.1,
) -> np.ndarray:
    if t_c is None or np.isnan(t_c):
        return np.zeros_like(t, dtype=bool)
    collapse_end = t_c * (1.0 + delta_fraction)
    return t >= collapse_end
