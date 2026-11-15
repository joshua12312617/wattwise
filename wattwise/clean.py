"""Time-series cleaning: duplicate timestamps, gap filling, spike clamping.

Every decision is recorded in a :class:`CleaningReport`.  The spike detector
is a rolling median/MAD rule — robust to the very outliers it is hunting,
unlike mean/std rules which the outliers themselves distort.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config


@dataclass
class CleaningReport:
    rows_before: int = 0
    rows_after: int = 0
    duplicates_removed: int = 0
    gap_hours_filled: int = 0
    values_interpolated: int = 0
    edge_values_filled: int = 0
    spikes_clamped: int = 0
    columns_modified: list[str] = field(default_factory=list)

    def to_text(self) -> str:
        lines = [
            "=" * 70,
            "CLEANING REPORT",
            "=" * 70,
            f"Rows:           {self.rows_before:,} -> {self.rows_after:,}",
            f"Duplicates:     {self.duplicates_removed} duplicate timestamps removed",
            f"Gaps:           {self.gap_hours_filled} missing hours restored",
            f"Interpolated:   {self.values_interpolated} values (linear in time, "
            f"max {config.MAX_INTERPOLATE_HOURS}h)",
            f"Edge fill:      {self.edge_values_filled} values (forward/backward)",
            f"Spikes:         {self.spikes_clamped} values clamped by the rolling "
            f"median/MAD rule",
            "=" * 70,
        ]
        return "\n".join(lines)


def profile_series(df: pd.DataFrame) -> str:
    """A readable first look at the raw series."""
    lines = [
        "=" * 70,
        "RAW SERIES PROFILE",
        "=" * 70,
        f"Rows:          {len(df):,}",
        f"Range:         {df.index.min()} -> {df.index.max()}",
        f"Duplicates:    {int(df.index.duplicated().sum())} duplicate timestamps",
        f"Missing:       {int(df[config.TARGET].isna().sum())} demand values, "
        f"{int(df[config.TEMP].isna().sum())} temperature values",
    ]
    gaps = int((df.index.max() - df.index.min()) / pd.Timedelta(hours=1)) + 1 - len(df)
    lines.append(f"Gap hours:     {max(gaps, 0)} (expected vs. observed rows)")
    lines += [
        f"Demand range:  {df[config.TARGET].min():,.1f} - {df[config.TARGET].max():,.1f} MW",
        f"Temperature:   {df[config.TEMP].min():.1f} - {df[config.TEMP].max():.1f} C",
        "=" * 70,
    ]
    return "\n".join(lines)


def clean_series(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Restore a clean, regular hourly series and return ``(cleaned, report)``."""
    report = CleaningReport(rows_before=len(raw))
    df = raw.copy()

    # 1. Remove duplicate timestamps (by index, not row equality — two
    #    readings at the same hour are the same event).
    before = len(df)
    df = df[~df.index.duplicated(keep="first")]
    report.duplicates_removed = before - len(df)

    # 2. Rebuild the uninterrupted hourly grid; missing hours become NaN.
    rows_before_reindex = len(df)
    full_index = pd.date_range(df.index.min(), df.index.max(), freq="h",
                               name=config.INDEX_NAME)
    df = df.reindex(full_index)
    report.gap_hours_filled = len(full_index) - rows_before_reindex
    report.values_interpolated = int(df[config.TARGET].isna().sum())

    # 3. Bridge short gaps linearly in time; backfill what remains.
    for column in (config.TARGET, config.TEMP):
        df[column] = df[column].interpolate(method="time", limit=config.MAX_INTERPOLATE_HOURS)
        remaining = df[column].isna()
        if remaining.any():
            report.edge_values_filled += int(remaining.sum())
            df[column] = df[column].ffill().bfill()

    # 4. Clamp data-entry spikes with a rolling median/MAD rule.  Detected
    #    outliers are replaced by the robust local level (the rolling median):
    #    clamping to median + k*MAD would still leave an inflated reading.
    rolling_median = df[config.TARGET].rolling(24, center=True, min_periods=12).median()
    rolling_mad = (df[config.TARGET] - rolling_median).abs().rolling(
        24, center=True, min_periods=12
    ).median()
    deviation = df[config.TARGET] - rolling_median
    flagged = deviation > config.SPIKE_MAD_MULTIPLIER * 1.4826 * rolling_mad
    report.spikes_clamped = int(flagged.sum())
    if flagged.any():
        df[config.TARGET] = df[config.TARGET].where(~flagged, rolling_median)
    df["spike_flagged"] = flagged.astype(int)

    report.rows_after = len(df)
    return df, report
