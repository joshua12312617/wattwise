"""Small statistics and metrics implemented with numpy (no ML library needed)."""

from __future__ import annotations

import numpy as np


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute percentage error (percent, 0–100 scale)."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    denominator = np.maximum(np.abs(y), 1e-6)
    return float(np.mean(np.abs((y - p) / denominator)) * 100.0)


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def autocorrelation(x: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample autocorrelation function for lags 0..max_lag."""
    x = np.asarray(x, dtype=float)
    centered = x - x.mean()
    denominator = float(np.dot(centered, centered))
    values = []
    for lag in range(max_lag + 1):
        if lag == 0:
            values.append(1.0)
        elif denominator > 0:
            values.append(
                float(np.dot(centered[lag:], centered[: len(centered) - lag]) / denominator)
            )
        else:
            values.append(0.0)
    return np.arange(max_lag + 1), np.array(values)
