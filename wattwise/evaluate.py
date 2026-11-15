"""Evaluation: recursive 24-hour forecasting, error-by-horizon, importance.

The headline evaluation is a *recursive day-ahead forecast*: starting from the
last known hour, the model predicts one hour at a time and feeds its own
predictions back as history for the next step — the way a forecast would
actually be used.  Error is reported per horizon because uncertainty grows
with distance, and a single headline number would hide that.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .features import build_features_frame, predict_row
from .stats import mae, mape, rmse


def recursive_forecast(
    model: object,
    clean_df: pd.DataFrame,
    history: pd.DataFrame,
    feature_names: list[str],
    horizon: int = config.FORECAST_HORIZON,
) -> list[dict]:
    """Forecast ``horizon`` hours ahead starting after ``history`` ends.

    An operational guardrail keeps the chain stable: predictions are confined
    to a ±40% band around the trailing weekly mean, and violations fall back
    to the weekly mean itself.  This mirrors the sanity limits real
    forecasting systems apply before acting on a model's output — chained
    one-step models occasionally diverge for a single step and then recover.
    """
    start = history.index[-1] + pd.Timedelta(hours=1)
    working = history.copy()
    records = []
    for step in range(horizon):
        timestamp = start + pd.Timedelta(hours=step)
        actual = clean_df.loc[timestamp, config.TARGET]
        temperature = clean_df.loc[timestamp, config.TEMP]
        row = predict_row(working, timestamp, float(temperature), feature_names)
        prediction = float(np.asarray(model.predict(row.reshape(1, -1)))[0])

        guarded = False
        if len(working) >= 168:
            window = working[config.TARGET].tail(168)
            anchor = float(window.mean())
            # Make the fallback hour-aware: the typical level for this clock
            # hour over the last seven days, relative to the weekly mean.
            hourly_means = window.groupby(working.index[-168:].hour).mean()
            if timestamp.hour in hourly_means.index:
                anchor = anchor * float(hourly_means[timestamp.hour] / window.mean())
            if prediction > 1.4 * anchor or prediction < 0.6 * anchor:
                prediction = anchor
                guarded = True

        records.append({"timestamp": timestamp, "actual": float(actual),
                        "predicted": prediction, "horizon": step + 1,
                        "guarded": guarded})
        working = pd.concat(
            [
                working,
                pd.DataFrame(
                    {config.TARGET: [prediction], config.TEMP: [temperature]},
                    index=pd.DatetimeIndex([timestamp], name=config.INDEX_NAME),
                ),
            ]
        )
    return records


def horizon_errors(records: list[dict]) -> pd.DataFrame:
    """RMSE/MAE/MAPE per forecast horizon from recursive records."""
    frame = pd.DataFrame(records)
    rows = []
    for horizon, group in frame.groupby("horizon"):
        rows.append(
            {
                "horizon": horizon,
                "rmse": rmse(group["actual"], group["predicted"]),
                "mae": mae(group["actual"], group["predicted"]),
                "mape": mape(group["actual"], group["predicted"]),
            }
        )
    return pd.DataFrame(rows)


def evaluate_champion(
    model: object,
    clean_df: pd.DataFrame,
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    feature_names: list[str],
) -> dict:
    """One-step test metrics plus a multi-day recursive day-ahead forecast.

    Recursive forecasts are launched from seven daily start points in the
    holdout, so each horizon averages errors over the *same clock hours*
    across days — a smooth, honest picture of how error grows with distance.
    """
    X_test = test_frame[feature_names].to_numpy()
    y_test = test_frame[config.TARGET].to_numpy()
    one_step = np.asarray(model.predict(X_test))

    starts = test_frame.index[-168::24]  # seven daily start points
    all_records: list[dict] = []
    zoom_records: list[dict] = []
    chain_index = test_frame.index[-168:]
    for start in starts:
        history = clean_df.loc[: start - pd.Timedelta(hours=1)]
        records = recursive_forecast(model, clean_df, history, feature_names)
        all_records.extend(records)
        zoom_records = records  # keep the final chain for the zoom figure
    errors = horizon_errors(all_records)
    guard_activations = int(sum(record["guarded"] for record in all_records))

    # Apples-to-apples: the one-step model evaluated on the same 168 hours
    # as the recursive chains, so the compounding cost is measured cleanly.
    chain_frame = test_frame.loc[chain_index]
    chain_one_step = np.asarray(model.predict(chain_frame[feature_names].to_numpy()))
    chain_actual = chain_frame[config.TARGET].to_numpy()
    chain_one_step_rmse = rmse(chain_actual, chain_one_step)

    importance = feature_importance(model, train_frame, feature_names)
    return {
        "test_rmse": rmse(y_test, one_step),
        "test_mae": mae(y_test, one_step),
        "test_mape": mape(y_test, one_step),
        "test_r2": 1.0 - float(np.sum((y_test - one_step) ** 2)) /
                   float(np.sum((y_test - y_test.mean()) ** 2)),
        "one_step_prediction": one_step,
        "one_step_actual": y_test,
        "test_index": test_frame.index,
        "records": zoom_records,
        "horizon_errors": errors,
        "guard_activations": guard_activations,
        "chain_one_step_rmse": chain_one_step_rmse,
        "importance": importance,
    }


def feature_importance(
    model: object, frame: pd.DataFrame, feature_names: list[str]
) -> pd.DataFrame:
    """Tree-based importances when available, else |correlation| with target."""
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_)
        if len(importances) == len(feature_names):
            values = importances
            method = "model importance"
        else:
            values, method = _correlation_importance(frame, feature_names)
    else:
        values, method = _correlation_importance(frame, feature_names)
    table = pd.DataFrame({"feature": feature_names, "importance": values,
                          "method": method})
    return table.sort_values("importance", ascending=False).reset_index(drop=True)


def _correlation_importance(
    frame: pd.DataFrame, feature_names: list[str]
) -> tuple[np.ndarray, str]:
    values = [
        abs(np.corrcoef(frame[name], frame[config.TARGET])[0, 1])
        for name in feature_names
    ]
    return np.array(values), "|correlation|"
