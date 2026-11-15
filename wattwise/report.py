"""Assemble the final self-contained HTML report with embedded figures."""

from __future__ import annotations

import base64
import html as html_lib
from pathlib import Path

import pandas as pd

from . import __version__, config
from .clean import CleaningReport

_CSS = """
:root { --ink:#26302a; --muted:#6b756d; --line:#e4e8e2; --bg:#f6f7f4;
        --card:#ffffff; --green:#5b8c5a; --orange:#d9822b; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
       font:15px/1.6 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
.wrap { max-width:1000px; margin:0 auto; padding:42px 24px 80px; }
.hero { border-bottom:1px solid var(--line); padding-bottom:22px; margin-bottom:26px; }
.hero h1 { font-size:30px; letter-spacing:-.6px; margin:0 0 6px; }
.hero .meta { color:var(--muted); font-size:13px; }
.cards { display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin:26px 0 8px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 18px; }
.card .value { font-size:24px; font-weight:700; letter-spacing:-.5px; }
.card .label { color:var(--muted); font-size:12px; margin-top:2px; }
h2 { font-size:20px; margin:40px 0 12px; letter-spacing:-.3px; }
figure { margin:0 0 18px; }
figure img { width:100%; border:1px solid var(--line); border-radius:12px; background:#fff; }
figcaption { color:var(--muted); font-size:12px; margin-top:6px; }
table { border-collapse:collapse; width:100%; font-size:13px; background:var(--card); }
th, td { text-align:left; padding:7px 10px; border-bottom:1px solid var(--line); }
th { color:var(--muted); font-weight:600; font-size:11px; text-transform:uppercase; letter-spacing:.6px; }
td.num, th.num { text-align:right; font-variant-numeric:tabular-nums; }
.note { background:#eef3ec; border:1px solid #dbe6d9; border-radius:10px; padding:12px 16px;
        font-size:13px; color:#3c5742; margin:14px 0; }
footer { margin-top:46px; color:#9aa19b; font-size:12px;
         border-top:1px solid var(--line); padding-top:14px; }
@media (max-width:720px) { .cards { grid-template-columns:repeat(2,1fr); } }
"""

_FIGURES = [
    ("fig_01_overview.png", "The full two-year series. The dashed line marks the chronological test split — the last 20% of the timeline is never used for training."),
    ("fig_02_weekly_heatmap.png", "Mean demand by day of week and hour of day: the classic double peak (morning and evening) with a weekend dip."),
    ("fig_03_decomposition.png", "Seasonal decomposition with a weekly moving-average trend. The residual is what remains after trend and weekly seasonality — ideally noise."),
    ("fig_04_autocorrelation.png", "Autocorrelation function: spikes at 24h and 168h confirm the daily and weekly cycles the Fourier features encode."),
    ("fig_05_temperature.png", "Temperature response: cooling load accelerates nonlinearly above ~24 °C, which is why cooling-degree features are included."),
    ("fig_06_model_comparison.png", "Recursive day-ahead comparison — the champion is the model with the lowest error when chaining its own predictions for 24 hours. Baselines appear in the table below."),
    ("fig_07_forecast_zoom.png", "The champion's recursive 24-hour forecast starting at the dashed line, feeding its own predictions back hour by hour."),
    ("fig_08_horizon_errors.png", "Error grows with the forecast horizon — the honest way to report forecasting accuracy."),
    ("fig_09_residuals.png", "Residual diagnostics: roughly symmetric distribution, and no strong hour-of-day bias."),
    ("fig_10_scatter_prediction.png", "One-step predictions vs actuals on the holdout — tight around the diagonal."),
    ("fig_11_importance.png", "Feature importance: recent demand lags and temperature dominate."),
]


def _esc(value: object) -> str:
    return html_lib.escape(str(value), quote=True)


def _card(value: str, label: str) -> str:
    return f'<div class="card"><div class="value">{_esc(value)}</div><div class="label">{_esc(label)}</div></div>'


def _table(frame: pd.DataFrame, numeric: set[int] | None = None) -> str:
    numeric = numeric or set()
    head = "".join(
        f'<th class="{"num" if i in numeric else ""}">{_esc(col)}</th>'
        for i, col in enumerate(frame.columns)
    )
    body = []
    for _, row in frame.iterrows():
        cells = "".join(
            f'<td class="{"num" if i in numeric else ""}">{_esc(value)}</td>'
            for i, value in enumerate(row)
        )
        body.append(f"<tr>{cells}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def _embed_image(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def build_report(
    output_dir: Path,
    *,
    comparison: pd.DataFrame,
    champion_name: str,
    evaluation: dict,
    cleaning_report: CleaningReport,
) -> Path:
    """Write ``report.html`` into ``output_dir`` and return its path."""
    figures_html = []
    for filename, caption in _FIGURES:
        image_path = output_dir / filename
        if image_path.exists():
            figures_html.append(
                f'<figure><img src="{_embed_image(image_path)}" alt="{_esc(filename)}">'
                f"<figcaption>{_esc(caption)}</figcaption></figure>"
            )

    errors = evaluation["horizon_errors"]
    day_ahead_rmse = float(errors["rmse"].mean())
    chain_one_step = evaluation["chain_one_step_rmse"]
    compounding_cost = (day_ahead_rmse / chain_one_step - 1.0) * 100
    persistence_rmse = comparison.loc[
        comparison["model"].str.startswith("persistence"), "rmse"
    ].iloc[0]
    improvement = (1 - evaluation["test_rmse"] / persistence_rmse) * 100

    cards = (
        _card(f"{evaluation['test_rmse']:,.0f} MW", "holdout RMSE (one-step)")
        + _card(f"{evaluation['test_mape']:.1f}%", "holdout MAPE")
        + _card(f"{day_ahead_rmse:,.0f} MW", "day-ahead RMSE (recursive h1–24)")
        + _card(f"+{compounding_cost:.0f}%", "compounding vs one-step")
    )

    comparison_display = comparison[
        ["model", "recursive_rmse", "rmse", "mae", "mape", "fit_seconds"]
    ].copy()
    numeric_cols = {1, 2, 3, 4, 5}
    horizon_display = errors[["horizon", "rmse", "mae", "mape"]].copy()

    top_features = evaluation["importance"].head(5)
    features_list = ", ".join(
        f"{row.feature} ({row.importance:.3f})" for row in top_features.itertuples()
    )

    report = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>WattWise report</title>
<style>{_CSS}</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <h1>WattWise — electricity demand forecasting</h1>
    <div class="meta">Reproducible end-to-end time-series study: synthetic hourly
      demand with known ground truth → cleaning → decomposition → Fourier/lag
      features → walk-forward model comparison → recursive day-ahead forecast ·
      wattwise v{_esc(__version__)}</div>
  </div>

  <div class="cards">{cards}</div>

  <div class="note">Champion model: <strong>{_esc(champion_name)}</strong>.
  The champion is selected by <em>recursive day-ahead</em> performance: a model
  that is excellent one step ahead can become unstable when it feeds its own
  predictions back as history hour after hour. On the same 168 evaluation
  hours, one-step costs {_esc(f"{chain_one_step:,.0f}")} MW and the recursive
  chain {_esc(f"{day_ahead_rmse:,.0f}")} MW — a
  {_esc(f"{compounding_cost:.0f}")}% compounding penalty that is the honest
  price of forecasting a full day ahead. The five strongest features are
  {features_list}.</div>

  <h2>1 · The series</h2>
  {figures_html[0] if len(figures_html) > 0 else ""}
  {figures_html[1] if len(figures_html) > 1 else ""}

  <h2>2 · Structure</h2>
  {figures_html[2] if len(figures_html) > 2 else ""}
  {figures_html[3] if len(figures_html) > 3 else ""}
  {figures_html[4] if len(figures_html) > 4 else ""}

  <h2>3 · Model comparison (walk-forward, expanding windows)</h2>
  {_table(comparison_display, numeric=numeric_cols)}
  {figures_html[5] if len(figures_html) > 5 else ""}

  <h2>4 · The day-ahead forecast</h2>
  <div class="note">The recursive forecast applies an operational guardrail: predictions
  outside a ±40% band around the hour-aware trailing weekly level fall back to
  that level. Across the seven evaluation chains it activated
  {_esc(evaluation.get('guard_activations', 0))} times — chained one-step
  models occasionally diverge for a single step, and real forecasting systems
  apply exactly this kind of sanity limit before acting on model output.</div>
  {figures_html[6] if len(figures_html) > 6 else ""}
  {figures_html[7] if len(figures_html) > 7 else ""}
  <h2>5 · Error by horizon</h2>
  {_table(horizon_display, numeric={1, 2, 3})}

  <h2>6 · Diagnostics</h2>
  {figures_html[8] if len(figures_html) > 8 else ""}
  {figures_html[9] if len(figures_html) > 9 else ""}
  {figures_html[10] if len(figures_html) > 10 else ""}

  <h2>7 · Cleaning audit</h2>
  <pre style="background:var(--card);border:1px solid var(--line);border-radius:12px;
              padding:16px;font-size:12px;overflow-x:auto;">{_esc(cleaning_report.to_text())}</pre>

  <footer>Generated by WattWise {_esc(__version__)} · figures: matplotlib + seaborn ·
  metrics and ridge regression: numpy from first principles · tree ensembles:
  scikit-learn when available</footer>
</div>
</body>
</html>
"""
    target = output_dir / config.REPORT_FILE
    target.write_text(report, encoding="utf-8")
    return target
