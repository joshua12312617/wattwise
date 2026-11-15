"""Generate a realistic (but synthetic) hourly electricity demand series.

The data-generating process is fully specified so the pipeline can be judged
against known ground truth, exactly as in a controlled experiment:

    demand(t) = [ base_load(t) + cooling(t) + heating(t) ]
                * weekly_multiplier * holiday_multiplier
                * daily_profile(hour) * lognormal_noise

* base_load: gentle yearly growth plus an annual sinusoid
* cooling/heating: nonlinear degree-hour terms in the temperature
* weekly: weekends are ~15% lower, Fridays slightly lower
* daily: a double-peak profile (morning ~8h, evening ~19h)
* holidays: a fixed calendar of dates depresses demand to 85%

Temperature follows an annual cycle plus weather noise and is treated as an
external covariate — in production its future values come from a weather
forecast, which is exactly the setup the forecasting stage assumes.

Defects injected on purpose, to exercise the cleaning stage:

* ~25 random sensor outages of 1–5 hours (rows removed entirely)
* 25 isolated NaN demand values
* 3 duplicated timestamps
* 15 data-entry spikes of 6–15× the local level
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config

# Mean-normalized-ish hourly profile with morning and evening peaks.
DAILY_PROFILE = np.array([
    0.62, 0.58, 0.56, 0.55, 0.57, 0.64, 0.78, 0.95, 1.08, 1.12, 1.06, 0.99,
    0.94, 0.91, 0.92, 0.95, 0.98, 1.03, 1.10, 1.16, 1.14, 1.04, 0.90, 0.74,
])


def generate_demand(
    n_hours: int = config.DEFAULT_N_HOURS,
    seed: int = config.DEFAULT_SEED,
    start: str = config.DEFAULT_START,
) -> pd.DataFrame:
    """Generate ``n_hours`` of hourly demand with realistic defects."""
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, periods=n_hours, freq="h", name=config.INDEX_NAME)
    hours = np.arange(n_hours)
    days = hours / 24.0
    hour_of_day = index.hour.to_numpy()
    day_of_week = index.day_of_week.to_numpy()
    day_of_year = index.day_of_year.to_numpy()

    # ------------------------------------------------------------- temperature
    temperature = (
        27.0
        + 7.0 * np.sin(2 * np.pi * (day_of_year - 105) / 365.25)
        + rng.normal(0.0, 1.8, n_hours)
    )

    # ------------------------------------------------------------------- load
    base_load = (
        9000.0
        + 350.0 * days / 365.25
        + 500.0 * np.sin(2 * np.pi * day_of_year / 365.25 + 0.8)
    )
    cooling = 85.0 * np.maximum(temperature - 24.0, 0.0) ** 1.5
    heating = 150.0 * np.maximum(13.0 - temperature, 0.0) ** 1.3

    weekly = np.ones(n_hours)
    weekly[day_of_week >= 5] = 0.85  # weekend dip
    weekly[day_of_week == 4] = 0.97  # Friday dip

    holiday_mask = np.array(
        [(ts.month, ts.day) in config.HOLIDAYS for ts in index], dtype=float
    )
    holiday = np.where(holiday_mask == 1.0, config.HOLIDAY_MULTIPLIER, 1.0)

    demand = (
        (base_load + cooling + heating)
        * weekly
        * holiday
        * DAILY_PROFILE[hour_of_day]
        * rng.lognormal(0.0, 0.05, n_hours)
    )

    df = pd.DataFrame(
        {config.TARGET: np.round(demand, 1), config.TEMP: np.round(temperature, 2)},
        index=index,
    )

    # ---------------------------------------------------------- sensor outages
    outage_population = np.arange(240, n_hours - 240)
    outage_starts = rng.choice(
        outage_population, size=min(25, len(outage_population)), replace=False
    )
    keep = np.ones(n_hours, dtype=bool)
    for start_hour in outage_starts:
        length = int(rng.integers(1, 6))
        keep[start_hour : start_hour + length] = False
    df = df.loc[keep]

    # ------------------------------------------------------------ NaN readings
    nan_idx = rng.choice(df.index, size=25, replace=False)
    df.loc[nan_idx, config.TARGET] = np.nan

    # ------------------------------------------------------------ entry spikes
    spike_candidates = df.index[df[config.TARGET].notna()]
    spike_idx = rng.choice(spike_candidates, size=15, replace=False)
    spike_values = df.loc[spike_idx, config.TARGET] * rng.uniform(6.0, 15.0, 15)
    df.loc[spike_idx, config.TARGET] = np.round(spike_values, 1)

    # ------------------------------------------------------ duplicate timestamps
    duplicate_idx = rng.choice(df.index, size=3, replace=False)
    df = pd.concat([df, df.loc[duplicate_idx]]).sort_index()

    return df


def save_raw(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
