"""Global error metrics for evaluation."""

from __future__ import annotations

import numpy as np


def relative_L2(pred: np.ndarray, ref: np.ndarray) -> float:
    num = np.sqrt(np.sum((pred - ref) ** 2))
    den = np.sqrt(np.sum(ref**2))
    if den == 0.0:
        return float(num)
    return float(num / den)


def MAE(pred: np.ndarray, ref: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - ref)))


def RMSE(pred: np.ndarray, ref: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - ref) ** 2)))


def NRMSE(pred: np.ndarray, ref: np.ndarray) -> float:
    den = float(np.max(ref) - np.min(ref))
    if den == 0.0:
        return float(np.sqrt(np.mean((pred - ref) ** 2)))
    return float(np.sqrt(np.mean((pred - ref) ** 2))) / den


def max_pointwise_error(pred: np.ndarray, ref: np.ndarray) -> float:
    return float(np.max(np.abs(pred - ref)))
