# WattWise

How much accuracy do you lose when you forecast a full day of electricity demand before seeing the next reading? WattWise compares one-hour predictions with 24-hour forecasts that feed earlier predictions back into the model. It uses synthetic hourly demand and temperature data and produces a self-contained HTML report.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## Run the study

Use Python 3.10 or newer. From the repository root, create a virtual environment and activate it using the commands for your shell.

**macOS or Linux**

```sh
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the full set of models and generate two years of hourly data.

```sh
python -m pip install -e ".[full]"
python -m wattwise pipeline --hours 17520 --seed 42
```

Open **`outputs/report.html`** for the study and 11 figures, or **`outputs/summary.txt`** for the headline metrics. For a quicker run with the NumPy models and baselines, use `python -m pip install -e .` in a fresh environment without scikit-learn.

> **Using your own data?**
>
> `pipeline` starts by generating a new `data/raw_demand.csv`. To preserve an existing input file, use the individual stages below.

## How forecasting works

1. [Generate](wattwise/datagen.py) a series with demand peaks, seasonal cycles, holidays and temperature effects. Add sensor outages, duplicates and spikes.
2. [Clean](wattwise/clean.py) the hourly grid. In the seed-42 example, the cleaner removes three duplicate timestamps, restores 77 missing hours, fills 102 missing demand readings and replaces 15 spikes.
3. [Build features](wattwise/features.py) from the calendar, temperature, demand lags and rolling statistics. The longest lag uses 168 hours of history. The chronological split reserves the last 20% of usable rows for testing.
4. [Compare models](wattwise/models.py) across four expanding training windows. Each fold scores one-step predictions across its validation window and a recursive forecast over its first 24 hours. The lowest recursive root mean squared error (RMSE) determines which fitted model goes to the holdout.
5. [Evaluate](wattwise/evaluate.py) one-step forecasts across the holdout and run seven daily 24-hour forecasts during its final week. In a recursive run, predictions outside ±40% of the trailing week's mean for that clock hour fall back to that mean.

![Hourly electricity demand over the last week with the final 24-hour recursive forecast overlaid in orange](docs/day-ahead.png)

*The dashed line marks the start of the final forecast. The orange line follows the morning rise, then falls short of the evening peak. This chart shows one of the seven forecast days.*

Look for `outputs/fig_07_forecast_zoom.png` after the run. To see whether a particular hour is difficult across all seven days, check the corresponding horizon in `outputs/05_horizon_errors.csv`. Horizon 1 is the first predicted hour of each daily run.

## Results from the example run

Lower RMSE is better. The table shows validation errors in megawatts with Python 3.12, NumPy 2.3.5 and scikit-learn 1.8.0. Different package versions can change the results.

| Model | Recursive RMSE (MW) | One-step RMSE (MW) |
| --- | ---: | ---: |
| Ordinary least squares (NumPy) | **612.3** | 546.4 |
| Linear regression (scikit-learn) | **612.3** | 546.4 |
| Ridge (NumPy) | 616.1 | 553.1 |
| Random forest (scikit-learn) | 632.5 | 635.6 |
| Gradient boosting (scikit-learn) | 655.5 | 595.2 |
| Same hour last week | — | 974.7 |
| Previous hour | — | 1,291.0 |

The two linear fits tie at the displayed precision. The run selected NumPy ordinary least squares. The two baselines only receive one-step scores. The label `persistence (yesterday hour)` in the output refers to a **one-hour lag** in the [implementation](wattwise/models.py).

### Compare the same hours

Across all 3,471 holdout hours, one-step RMSE was **497.7 MW**. To compare one-step and day-ahead predictions, restrict both to the final 168 hours.

| Metric for that week | RMSE (MW) |
| --- | ---: |
| One-step, pooled across 168 hours | 472.6 |
| Recursive, pooled across 168 hours | 507.9 |
| Recursive, mean of the 24 separate horizon RMSEs | 483.4 |

The summary prints the last value for day-ahead error. Averaging RMSEs gives a different answer from pooling squared errors before taking the square root. Each horizon has seven observations here, so the following calculation recovers the pooled recursive RMSE from the saved CSV.

```python
import pandas as pd

errors = pd.read_csv("outputs/05_horizon_errors.csv")
pooled_rmse = (errors["rmse"].pow(2).mean()) ** 0.5
print(f"{pooled_rmse:.1f} MW")
```

In this run, the pooled recursive error was about **7.5% higher**. This is a synthetic example. The comparison assumes temperatures for the forecast hours are known. Cleaning also uses interpolation and centered windows across the full series. A real-time evaluation would need weather forecasts available at each start time and repairs based only on observations available then.

## Use a compatible hourly CSV

Place a copy in `data/raw_demand.csv` with the header below. Use chronological, consistently spaced timestamps, numeric megawatts and degrees Celsius. Include enough history for the weekly lag, validation windows and a full week of holdout forecasts.

```csv
timestamp,demand_mw,temperature_c
2023-01-01 00:00:00,4335.2,20.71
2023-01-01 01:00:00,3903.5,18.29
```

Review the [holiday calendar and thresholds](wattwise/config.py) for your location. Run the following stages from the repository root.

```sh
python -m wattwise profile
python -m wattwise clean
python -m wattwise eda
python -m wattwise features
python -m wattwise models
python -m wattwise evaluate
python -m wattwise report
```

Inspect `outputs/01_profile.txt` and `outputs/02_cleaning_report.txt` before fitting models. Results are in `outputs/04_model_comparison.csv` and `outputs/05_horizon_errors.csv`. To keep experiments separate, use the same `--data-dir` and `--outputs` paths for every stage of a run.

## Tests and license

Run `python -m unittest discover -s tests -v` for [tests](tests/) of data repair, lag construction, chronological splits, model comparison and the end-to-end report.

[MIT](LICENSE)
