"""Model comparison with walk-forward validation — no shuffled CV allowed.

Two strong, honest baselines (persistence and seasonal naive) need no
training at all, and ridge/OLS regression is implemented from scratch with
the normal equations.  scikit-learn's tree ensembles join the comparison when
installed.  Every model is scored on identical expanding validation windows.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import config
from .evaluate import recursive_forecast
from .features import walk_forward_folds
from .stats import mae, mape, rmse

try:  # optional dependency
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import LinearRegression

    HAS_SKLEARN = True
except ImportError:  # pragma: no cover - exercised only without sklearn
    HAS_SKLEARN = False


class RidgeRegression:
    """Ridge regression via the normal equations, with internal standardization.

    Standardizing inside the model keeps the Gram matrix well-conditioned
    regardless of the wildly different feature scales in this problem
    (temperature ~25, squared temperature ~700, demand lags ~10,000).
    """

    def __init__(self, alpha: float = 10.0) -> None:
        self.alpha = alpha
        self.weights: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeRegression":
        X = np.asarray(X, dtype=float)
        self.x_mean = X.mean(axis=0)
        self.x_std = X.std(axis=0)
        self.x_std[self.x_std < 1e-12] = 1.0
        z = (X - self.x_mean) / self.x_std
        design = np.column_stack([np.ones(len(z)), z])
        gram = design.T @ design
        gram[np.diag_indices_from(gram)] += self.alpha
        try:
            self.weights = np.linalg.solve(gram, design.T @ np.asarray(y, dtype=float))
        except np.linalg.LinAlgError:
            self.weights = np.linalg.lstsq(gram, design.T @ y, rcond=None)[0]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        z = (np.asarray(X, dtype=float) - self.x_mean) / self.x_std
        design = np.column_stack([np.ones(len(z)), z])
        return design @ self.weights


def build_model_registry() -> dict[str, object]:
    registry: dict[str, object] = {
        "ridge (numpy)": lambda: RidgeRegression(alpha=10.0),
        "ols (numpy)": lambda: RidgeRegression(alpha=0.0),
    }
    if HAS_SKLEARN:
        registry.update(
            {
                "linear regression (sklearn)": LinearRegression,
                "random forest (sklearn)": lambda: RandomForestRegressor(
                    n_estimators=200, max_depth=12, min_samples_leaf=5,
                    random_state=42, n_jobs=-1,
                ),
                "gradient boosting (sklearn)": lambda: GradientBoostingRegressor(
                    n_estimators=200, learning_rate=0.05, max_depth=3,
                    random_state=42,
                ),
            }
        )
    return registry


def _score(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {"rmse": rmse(y, pred), "mae": mae(y, pred), "mape": mape(y, pred)}


def _series_positions(timestamps: pd.DatetimeIndex, clean_index: pd.DatetimeIndex) -> np.ndarray:
    """Hour positions of ``timestamps`` within the full cleaned series."""
    return np.round(
        (timestamps - clean_index[0]) / pd.Timedelta(hours=1)
    ).astype(int)


def compare_models(
    train_frame: pd.DataFrame,
    clean_df: pd.DataFrame,
    folds: int = config.WALK_FORWARD_FOLDS,
) -> tuple[pd.DataFrame, str]:
    """Walk-forward comparison on the training portion of the timeline.

    Baselines are scored on the same validation windows from the raw series;
    models are refit per window.  Returns ``(summary, champion_name)``.
    """
    feature_names = [c for c in train_frame.columns if c != config.TARGET]
    demand_series = clean_df[config.TARGET].to_numpy()
    rows: list[dict] = []

    for name, factory in build_model_registry().items():
        predictions, targets = [], []
        recursive_errors: list[float] = []
        started = time.perf_counter()
        for train_fold, val_fold in walk_forward_folds(train_frame, folds):
            model = factory()
            model.fit(train_fold[feature_names].to_numpy(), train_fold[config.TARGET].to_numpy())
            predictions.append(model.predict(val_fold[feature_names].to_numpy()))
            targets.append(val_fold[config.TARGET].to_numpy())
            # Simulated real-time check: refit on the fold, then forecast
            # recursively into the validation window from the fold's last hour.
            start = val_fold.index[0]
            history = clean_df.loc[: start - pd.Timedelta(hours=1)]
            horizon = min(config.FORECAST_HORIZON, len(val_fold))
            records = recursive_forecast(model, clean_df, history, feature_names, horizon)
            recursive_errors.extend(
                record["actual"] - record["predicted"] for record in records
            )
        pred = np.concatenate(predictions)
        true = np.concatenate(targets)
        rows.append(
            {
                "model": name,
                "fit_seconds": (time.perf_counter() - started) / folds,
                "recursive_rmse": rmse(np.zeros(len(recursive_errors)),
                                       np.array(recursive_errors)),
                **_score(true, pred),
            }
        )

    # Baselines: no training, evaluated on identical windows via the series.
    for name, lag in (("persistence (yesterday hour)", 1),
                      ("seasonal naive (last week)", 168)):
        predictions, targets = [], []
        for _, val_fold in walk_forward_folds(train_frame, folds):
            positions = _series_positions(val_fold.index, clean_df.index)
            predictions.append(demand_series[np.maximum(positions - lag, 0)])
            targets.append(demand_series[np.maximum(positions, 0)])
        rows.append(
            {"model": name, "fit_seconds": 0.0, "recursive_rmse": float("nan"),
             **_score(np.concatenate(targets), np.concatenate(predictions))}
        )

    # The champion is chosen by *recursive* day-ahead performance: a model
    # that is great one step ahead can be unstable when it feeds its own
    # predictions back as history.
    summary = pd.DataFrame(rows).sort_values(
        "recursive_rmse", na_position="last"
    ).reset_index(drop=True)
    champion = str(summary.iloc[0]["model"])
    return summary, champion


def fit_champion(name: str, X: np.ndarray, y: np.ndarray) -> object:
    model = build_model_registry()[name]()
    model.fit(X, y)
    return model
