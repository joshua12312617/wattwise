# WattWise

**A reproducible, end-to-end electricity demand forecasting study** — from a
messy synthetic hourly series with known ground truth to walk-forward model
comparison and a recursive day-ahead forecast.

Built with **pandas · numpy · matplotlib · seaborn** (plus **scikit-learn**
when installed). The ridge/OLS regressors and every metric are implemented
from scratch with numpy, and the evaluation is time-series-honest:
chronological splits, expanding walk-forward validation, and champion
selection by *recursive* day-ahead performance — no shuffled cross-validation
leaking the future into the past.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-20%20passing-brightgreen)](tests/)

---

## The idea

Forecasting tutorials usually download a tidy series and fit a model. WattWise
starts from a fully specified **data-generating process**
([`wattwise/datagen.py`](wattwise/datagen.py)):

```
demand(t) = [ base_load(t) + cooling(t) + heating(t) ]
            * weekly_multiplier * holiday_multiplier
            * daily_profile(hour) * lognormal_noise
```

with an annual growth trend, seasonal sinusoids, a double-peak daily profile,
nonlinear cooling/heating degree-hours, a holiday calendar, and a temperature
covariate whose future values come from a "weather forecast" — exactly the
setup a real day-ahead forecaster faces. Defects are injected on purpose:
sensor outages (rows removed), NaN readings, duplicate timestamps, and
data-entry spikes of 6–15× that the cleaner must find and repair.

## Quick start

```sh
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt   # Windows
# source .venv/bin/python -m pip install -r requirements.txt   # macOS/Linux

.venv\Scripts\python -m wattwise pipeline --hours 17520
# then open outputs/report.html in a browser
```

Nine stages — `generate`, `profile`, `clean`, `eda`, `features`, `models`,
`evaluate`, `report`, or `pipeline` for all of them. Every stage accepts
`--data-dir`, `--outputs`, and `--seed`.

## What the pipeline produces

```text
outputs/
├── 01_profile.txt              raw-series audit (gaps, duplicates, ranges)
├── 02_cleaning_report.txt      every repair decision, with counts
├── 04_model_comparison.csv     walk-forward results incl. recursive RMSE
├── 05_horizon_errors.csv       RMSE/MAE/MAPE per forecast horizon (1–24h)
├── fig_01 … fig_11 .png        publication-style figures (matplotlib + seaborn)
├── summary.txt                 headline numbers
└── report.html                 the whole study in one shareable file
```

## Real results (17,520 hourly rows = two years, seed 42)

**Cleaning audit:** 3 duplicate timestamps removed · 77 missing hours restored
on a regular grid · 102 values interpolated (linear in time, max 6h) ·
15 spikes detected by a rolling median/MAD rule and replaced with the robust
local level.

**Model comparison (walk-forward, expanding windows):**

| Model | Recursive RMSE (MW) | One-step RMSE (MW) |
|---|---|---|
| ols (numpy) | **612.3** | 546.4 |
| linear regression (sklearn) | 612.3 | 546.4 |
| ridge (numpy) | 616.1 | 553.1 |
| random forest (sklearn) | 632.2 | 635.6 |
| gradient boosting (sklearn) | 655.5 | 595.2 |
| seasonal naive (last week) | — | 974.7 |
| persistence (yesterday hour) | — | 1291.0 |

The **champion is chosen by recursive day-ahead error**, not one-step accuracy:
the simplest linear model wins because the process is linear in its features —
and the naive baselines show how strong "same hour last week" already is.

**Holdout (last 20% of the timeline, never used in training):** one-step RMSE
497.7 MW · MAPE 4.63% · R² 0.948.

**Day-ahead:** the recursive 24-hour forecast (which feeds its own predictions
back as history) is evaluated over seven daily chains. On the same 168
evaluation hours, one-step costs 472.6 MW and the recursive chain 483.4 MW —
a **+2.3% compounding penalty**, the honest price of forecasting a full day
ahead.

## Features worth talking about in an interview

- **No shuffled CV:** expanding walk-forward windows always validate in the
  future; the test split is the last 20% of the timeline.
- **Champion selection by recursive performance:** a model that is great one
  step ahead can diverge when chained — the comparison measures both and picks
  by the one that matters operationally.
- **Recursive day-ahead forecast with a guardrail:** predictions outside a
  ±40% band around the hour-aware trailing weekly level fall back to that
  level, mirroring sanity limits in real dispatch systems.
- **Error by horizon:** RMSE is reported per horizon (1–24h) rather than as a
  single misleading headline number.
- **Fourier features** for daily/weekly/yearly cycles plus lag and rolling
  statistics, and a temperature covariate with nonlinear cooling/heating terms.
- **From-scratch linear algebra:** ridge/OLS via the normal equations with
  internal standardization (the raw feature scales span 5 orders of
  magnitude), plus RMSE/MAE/MAPE/ACF implemented in numpy.
- **Robust cleaning:** duplicate timestamps, gap interpolation with a time
  limit, and a rolling median/MAD spike detector that outliers cannot distort.
- **Reproducibility:** fixed seed, deterministic stages, every artifact saved.

## Project structure

```text
wattwise/
├── config.py        paths, constants, holiday calendar, thresholds
├── datagen.py       the fully specified data-generating process + defects
├── clean.py         duplicate timestamps → grid repair → interpolation → spikes
├── stats.py         MAE/RMSE/MAPE/R² and the autocorrelation function (numpy)
├── features.py      Fourier harmonics, lags, rolling stats, chronological split
├── models.py        numpy ridge/OLS + optional sklearn models + walk-forward CV
├── evaluate.py      recursive day-ahead forecast, guardrail, horizon errors
├── plots.py         the figure theme and all 11 charts
├── report.py        self-contained HTML report with embedded figures
└── cli.py           the nine pipeline commands
tests/               20 tests: DGP, cleaning, features, models, pipeline
```

## Development

```sh
.venv\Scripts\python -m unittest discover -s tests -v
```

The suite covers the injected defects, autocorrelation of the daily cycle,
chronological-split and fold invariants, ridge-beats-persistence, and a full
end-to-end pipeline run asserting every artifact appears.

## Using it on real data

Drop any hourly CSV with columns `timestamp` (parseable datetime),
`demand_mw`, and `temperature_c` into `data/raw_demand.csv` and run
`wattwise clean` onward — every stage after generation works unchanged.

## Limitations

- The dataset is synthetic: results illustrate *methodology*, not any real
  grid.
- The recursive forecast is single-step-chained; production systems also use
  direct multi-horizon models, ensemble forecasts, and external calendar data.
- Effects are engineered into the DGP, which is exactly what lets the pipeline
  be judged honestly — it must recover signals it knows exist.

## License

MIT — see [LICENSE](LICENSE).
