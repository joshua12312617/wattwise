"""Feature engineering for hourly demand forecasting.

The feature set combines the three classical ingredients for energy
forecasting:

* **Calendar features** — hour, weekday, weekend, holiday, month
* **Fourier harmonics** — smooth periodic bases for the daily, weekly, and
  yearly cycles (better behaved than raw integers for linear models)
* **Lags and rolling statistics** — recent demand history plus temperature
  (whose future values come from a weather forecast)

Splits are strictly chronological: the test set is the *last* 20% of the
timeline, and walk-forward validation windows always train on the past and
validate on the future.  Random shuffling would leak the future into the
past — the single most common time-series mistake.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def _fourier(phase: np.ndarray, orders: int, prefix: str) -> pd.DataFrame:
    columns = {}
    for order in range(1, orders + 1):
        columns[f"{prefix}sin_{order}"] = np.sin(2 * np.pi * order * phase)
        columns[f"{prefix}cos_{order}"] = np.cos(2 * np.pi * order * phase)
    return pd.DataFrame(columns)


def build_features_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Build the full feature matrix plus the target, indexed by timestamp."""
    frame = pd.DataFrame(index=df.index)
    hour = df.index.hour.to_numpy()
    dow = df.index.day_of_week.to_numpy()
    doy = df.index.day_of_year.to_numpy()
    month = df.index.month.to_numpy()

    frame["hour_of_day"] = hour
    frame["day_of_week"] = dow
    frame["month"] = month
    frame["is_weekend"] = (dow >= 5).astype(int)
    frame["is_holiday"] = np.array(
        [(ts.month, ts.day) in config.HOLIDAYS for ts in df.index], dtype=int
    )

    frame = pd.concat(
        [
            frame,
            _fourier(doy / 365.25, config.YEARLY_FOURIER_ORDERS, "year_").set_axis(
                df.index, axis=0
            ),
            _fourier(dow / 7.0, config.WEEKLY_FOURIER_ORDERS, "week_").set_axis(
                df.index, axis=0
            ),
            _fourier(hour / 24.0, config.DAILY_FOURIER_ORDERS, "day_").set_axis(
                df.index, axis=0
            ),
        ],
        axis=1,
    )

    temperature = df[config.TEMP]
    frame["temperature"] = temperature
    frame["cooling_degrees"] = np.maximum(temperature - 24.0, 0.0)
    frame["heating_degrees"] = np.maximum(13.0 - temperature, 0.0)
    frame["temperature_sq"] = temperature**2
    frame["temperature_lag_24h"] = temperature.shift(24)

    demand = df[config.TARGET]
    for lag in config.LAG_HOURS:
        frame[f"lag_{lag}h"] = demand.shift(lag)
    frame["mean_24h"] = demand.shift(1).rolling(24, min_periods=12).mean()
    frame["mean_168h"] = demand.shift(1).rolling(168, min_periods=84).mean()
    frame["std_24h"] = demand.shift(1).rolling(24, min_periods=12).std()
    frame[config.TARGET] = demand

    # Drop rows with invalid *features* only: a placeholder row whose demand is
    # unknown (recursive forecasting) still yields a valid feature vector.
    feature_columns = [column for column in frame.columns if column != config.TARGET]
    return frame.dropna(subset=feature_columns)


def chronological_split(
    frame: pd.DataFrame, test_fraction: float = config.TEST_FRACTION
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a feature frame chronologically into train and test."""
    split_at = int(len(frame) * (1.0 - test_fraction))
    return frame.iloc[:split_at], frame.iloc[split_at:]


def walk_forward_folds(
    frame: pd.DataFrame, folds: int = config.WALK_FORWARD_FOLDS
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Expanding-window validation folds; every validation set is in the future."""
    n = len(frame)
    result = []
    for fold in range(1, folds + 1):
        train_end = int(n * (0.6 + 0.35 * fold / folds))
        val_end = min(train_end + int(n * 0.05), n)
        if val_end <= train_end:
            continue
        result.append((frame.iloc[:train_end], frame.iloc[train_end:val_end]))
    return result


def predict_row(history: pd.DataFrame, timestamp: pd.Timestamp, temperature: float,
                names: list[str]) -> np.ndarray:
    """One feature row for recursive forecasting.

    Appends a placeholder row whose demand is unknown (NaN) and rebuilds the
    features.  Lags and rolling statistics only reference the *past*, so the
    row for ``timestamp`` is fully computable from history + the weather
    forecast.
    """
    placeholder = pd.DataFrame(
        {config.TARGET: [np.nan], config.TEMP: [temperature]},
        index=pd.DatetimeIndex([timestamp], name=config.INDEX_NAME),
    )
    extended = pd.concat([history, placeholder])
    frame = build_features_frame(extended)
    if timestamp not in frame.index:
        raise ValueError(f"feature row missing for {timestamp}")
    return frame.loc[timestamp, names].to_numpy(dtype=float)
