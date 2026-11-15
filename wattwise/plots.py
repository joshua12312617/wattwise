"""Publication-style figures built with matplotlib + seaborn (Agg backend)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import config
from .stats import autocorrelation

PALETTE = ["#5b8c5a", "#d9822b", "#3e7c9e", "#b5678f", "#8a7fb5", "#c2a143"]


def apply_theme() -> None:
    sns.set_theme(style="whitegrid", palette=PALETTE)
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )


def save_figure(fig: plt.Figure, path: Path, name: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}")
    return path


def fig_overview(df: pd.DataFrame, split_at: pd.Timestamp, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(df.index, df[config.TARGET], linewidth=0.5, color=PALETTE[2],
            label="hourly demand")
    ax.axvline(split_at, color=PALETTE[1], linestyle="--", linewidth=1.5)
    ax.text(split_at, ax.get_ylim()[1] * 0.96, "  test split", color=PALETTE[1],
            fontsize=9)
    ax.set_xlabel("")
    ax.set_ylabel("demand (MW)")
    ax.set_title("Two years of hourly demand with the chronological test split")
    return save_figure(fig, path, "fig_01_overview.png")


def fig_weekly_heatmap(df: pd.DataFrame, path: Path) -> Path:
    profile = (
        df.assign(hour_of_day=df.index.hour, day_of_week=df.index.day_of_week)
        .pivot_table(index="day_of_week", columns="hour_of_day",
                     values=config.TARGET, aggfunc="mean")
    )
    profile.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    sns.heatmap(profile, cmap="YlGnBu", ax=ax, cbar_kws={"label": "mean demand (MW)"})
    ax.set_title("Weekly demand profile (day of week × hour of day)")
    ax.set_xlabel("hour of day")
    return save_figure(fig, path, "fig_02_weekly_heatmap.png")


def fig_decomposition(df: pd.DataFrame, path: Path) -> Path:
    demand = df[config.TARGET]
    trend = demand.rolling(24 * 7, center=True, min_periods=12).mean()
    detrended = demand - trend
    seasonal = detrended.groupby([df.index.day_of_week, df.index.hour]).transform("mean")
    residual = demand - trend - seasonal
    panels = [("observed", demand), ("trend (weekly MA)", trend),
              ("weekly seasonality", seasonal), ("residual", residual)]
    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    for ax, (title, series) in zip(axes, panels):
        ax.plot(df.index, series, linewidth=0.4, color=PALETTE[0])
        ax.set_title(title, loc="left", fontsize=10)
    fig.suptitle("Seasonal decomposition (weekly moving average)",
                 fontweight="bold", y=0.99)
    return save_figure(fig, path, "fig_03_decomposition.png")


def fig_autocorrelation(df: pd.DataFrame, path: Path, max_lag: int = 336) -> Path:
    lags, values = autocorrelation(df[config.TARGET].to_numpy(), max_lag)
    band = 1.96 / np.sqrt(len(df))
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.bar(lags[1:], values[1:], width=0.8, color=PALETTE[2])
    ax.axhline(band, color=PALETTE[1], linestyle="--", linewidth=1)
    ax.axhline(-band, color=PALETTE[1], linestyle="--", linewidth=1)
    ax.set_xlabel("lag (hours)")
    ax.set_ylabel("autocorrelation")
    ax.set_title("Autocorrelation — strong daily (24h) and weekly (168h) cycles")
    return save_figure(fig, path, "fig_04_autocorrelation.png")


def fig_temperature(df: pd.DataFrame, path: Path) -> Path:
    sample = df.sample(min(4000, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.scatter(sample[config.TEMP], sample[config.TARGET], s=8, alpha=0.35,
               color=PALETTE[2])
    bins = pd.cut(df[config.TEMP], 20)
    binned = df.groupby(bins, observed=True)[config.TARGET].mean()
    centers = [interval.mid for interval in binned.index]
    ax.plot(centers, binned.values, color=PALETTE[1], linewidth=2.5,
            label="binned mean")
    ax.set_xlabel("temperature (°C)")
    ax.set_ylabel("demand (MW)")
    ax.set_title("Temperature response — cooling load above ~24 °C")
    ax.legend()
    return save_figure(fig, path, "fig_05_temperature.png")


def fig_model_comparison(comparison: pd.DataFrame, path: Path) -> Path:
    plot = comparison.dropna(subset=["recursive_rmse"]).sort_values(
        "recursive_rmse", ascending=False
    )
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    colors = [PALETTE[1] if "persistence" in m or "seasonal" in m else PALETTE[0]
              for m in plot["model"]]
    ax.barh(plot["model"], plot["recursive_rmse"], color=colors)
    for y, row in enumerate(plot.itertuples()):
        ax.text(row.recursive_rmse + 4, y, f"{row.recursive_rmse:,.0f} MW",
                va="center", fontsize=8)
    ax.set_xlabel("recursive day-ahead RMSE (MW)")
    ax.set_title("Model comparison — recursive day-ahead validation")
    return save_figure(fig, path, "fig_06_model_comparison.png")


def fig_forecast_zoom(records: list[dict], context: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(11, 4.6))
    start = pd.Timestamp(records[0]["timestamp"]) - pd.Timedelta(hours=24 * 6)
    window = context.loc[start:]
    ax.plot(window.index, window[config.TARGET], linewidth=0.7, color=PALETTE[2],
            label="actual")
    times = [r["timestamp"] for r in records]
    predicted = [r["predicted"] for r in records]
    ax.plot(times, predicted, marker="o", markersize=3, linewidth=1.2,
            color=PALETTE[1], label="recursive 24h forecast")
    ax.axvline(times[0], color="#8a948b", linestyle="--", linewidth=1)
    ax.set_ylabel("demand (MW)")
    ax.set_title("Day-ahead recursive forecast vs actual (forecast starts at the dashed line)")
    ax.legend()
    return save_figure(fig, path, "fig_07_forecast_zoom.png")


def fig_horizon_errors(errors: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.plot(errors["horizon"], errors["rmse"], marker="o", color=PALETTE[2],
            linewidth=2, label="RMSE")
    ax.plot(errors["horizon"], errors["mae"], marker="s", color=PALETTE[1],
            linewidth=2, label="MAE")
    ax.set_xlabel("forecast horizon (hours)")
    ax.set_ylabel("error (MW)")
    ax.set_title("Error grows with the forecast horizon")
    ax.legend()
    return save_figure(fig, path, "fig_08_horizon_errors.png")


def fig_residuals(actual: np.ndarray, predicted: np.ndarray, index: pd.DatetimeIndex,
                  path: Path) -> Path:
    residuals = actual - predicted
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    sns.histplot(residuals, kde=True, ax=axes[0], color=PALETTE[0])
    axes[0].set_title("Residual distribution (one-step)")
    box = pd.DataFrame({"hour": index.hour, "residual": residuals})
    sns.boxplot(data=box, x="hour", y="residual", ax=axes[1], color=PALETTE[0],
                fliersize=1)
    axes[1].axhline(0, color=PALETTE[1], linewidth=1)
    axes[1].set_title("Residuals by hour of day")
    axes[1].set_xlabel("hour")
    return save_figure(fig, path, "fig_09_residuals.png")


def fig_scatter_prediction(actual: np.ndarray, predicted: np.ndarray, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    ax.scatter(actual, predicted, s=8, alpha=0.3, color=PALETTE[2])
    low, high = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
    ax.plot([low, high], [low, high], color=PALETTE[1], linewidth=1.5,
            label="perfect prediction")
    ax.set_xlabel("actual demand (MW)")
    ax.set_ylabel("predicted demand (MW)")
    ax.set_title("One-step predictions on the holdout")
    ax.legend()
    return save_figure(fig, path, "fig_10_scatter_prediction.png")


def fig_importance(importance: pd.DataFrame, path: Path, top: int = 15) -> Path:
    plot = importance.head(top).sort_values("importance")
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.barh(plot["feature"], plot["importance"], color=PALETTE[4])
    for y, row in enumerate(plot.itertuples()):
        ax.text(row.importance + plot["importance"].max() * 0.01, y,
                f"{row.importance:.3f}", va="center", fontsize=8)
    ax.set_xlabel("importance")
    ax.set_title(f"Feature importance ({plot['method'].iloc[0]})")
    ax.set_xlim(0, plot["importance"].max() * 1.15)
    return save_figure(fig, path, "fig_11_importance.png")
