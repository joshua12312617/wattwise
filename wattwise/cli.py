"""Command-line interface: run the whole study or one stage at a time."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from . import __version__, config
from .clean import clean_series, profile_series
from .datagen import generate_demand, save_raw
from .evaluate import evaluate_champion
from .features import build_features_frame, chronological_split
from .models import compare_models, fit_champion
from .plots import (
    apply_theme,
    fig_autocorrelation,
    fig_decomposition,
    fig_forecast_zoom,
    fig_horizon_errors,
    fig_importance,
    fig_model_comparison,
    fig_overview,
    fig_residuals,
    fig_scatter_prediction,
    fig_temperature,
    fig_weekly_heatmap,
)
from .report import build_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wattwise",
        description="WattWise — a reproducible, end-to-end electricity demand forecasting study.",
    )
    parser.add_argument("--version", action="version", version=f"wattwise {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", type=Path, default=config.DEFAULT_DATA_DIR,
                        help="directory for the dataset (default: ./data)")
    common.add_argument("--outputs", type=Path, default=config.DEFAULT_OUTPUT_DIR,
                        help="directory for figures, tables, and reports (default: ./outputs)")
    common.add_argument("--seed", type=int, default=config.DEFAULT_SEED,
                        help="random seed (default: 42)")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    generate = sub.add_parser("generate", parents=[common], help="generate the synthetic series")
    generate.add_argument("--hours", type=int, default=config.DEFAULT_N_HOURS,
                          help="number of hourly rows (default: 17520)")

    sub.add_parser("profile", parents=[common], help="profile the raw series")
    sub.add_parser("clean", parents=[common], help="clean the raw series")
    sub.add_parser("eda", parents=[common], help="exploratory figures")
    sub.add_parser("features", parents=[common], help="engineer features and split chronologically")
    sub.add_parser("models", parents=[common], help="compare models with walk-forward validation")
    sub.add_parser("evaluate", parents=[common], help="evaluate the champion on the holdout")
    sub.add_parser("report", parents=[common], help="assemble the HTML report")
    pipeline = sub.add_parser("pipeline", parents=[common], help="run every stage end to end")
    pipeline.add_argument("--hours", type=int, default=config.DEFAULT_N_HOURS,
                          help="number of hourly rows to generate (default: 17520)")
    return parser


def _paths(args: argparse.Namespace) -> tuple[Path, Path]:
    return args.data_dir, args.outputs


def _load_raw(data_dir: Path) -> pd.DataFrame:
    raw_path = data_dir / config.RAW_FILE
    if not raw_path.exists():
        print(f"Missing {raw_path} — run `wattwise generate` first.", file=sys.stderr)
        raise SystemExit(3)
    return pd.read_csv(raw_path, index_col=config.INDEX_NAME, parse_dates=True)


def _load_clean(data_dir: Path) -> pd.DataFrame:
    clean_path = data_dir / config.CLEAN_FILE
    if not clean_path.exists():
        print(f"Missing {clean_path} — run `wattwise clean` first.", file=sys.stderr)
        raise SystemExit(3)
    return pd.read_csv(clean_path, index_col=config.INDEX_NAME, parse_dates=True)


def _load_comparison(outputs: Path) -> tuple[pd.DataFrame, str]:
    path = outputs / config.MODEL_COMPARISON_FILE
    if not path.exists():
        print(f"Missing {path} — run `wattwise models` first.", file=sys.stderr)
        raise SystemExit(3)
    comparison = pd.read_csv(path)
    return comparison, str(comparison.iloc[0]["model"])


def cmd_generate(args: argparse.Namespace) -> int:
    data_dir, _ = _paths(args)
    df = generate_demand(n_hours=args.hours, seed=args.seed)
    save_raw(df, data_dir / config.RAW_FILE)
    print(f"Generated {len(df):,} raw rows -> {data_dir / config.RAW_FILE}")
    return 0


def cmd_profile(args: argparse.Namespace) -> int:
    data_dir, outputs = _paths(args)
    text = profile_series(_load_raw(data_dir))
    outputs.mkdir(parents=True, exist_ok=True)
    (outputs / config.PROFILE_FILE).write_text(text, encoding="utf-8")
    print(text)
    return 0


def cmd_clean(args: argparse.Namespace) -> int:
    data_dir, outputs = _paths(args)
    cleaned, report = clean_series(_load_raw(data_dir))
    cleaned.to_csv(data_dir / config.CLEAN_FILE)
    outputs.mkdir(parents=True, exist_ok=True)
    (outputs / config.CLEANING_REPORT_FILE).write_text(report.to_text(), encoding="utf-8")
    print(report.to_text())
    return 0


def cmd_eda(args: argparse.Namespace) -> int:
    data_dir, outputs = _paths(args)
    df = _load_clean(data_dir)
    outputs.mkdir(parents=True, exist_ok=True)
    apply_theme()
    split_at = df.index[int(len(df) * (1 - config.TEST_FRACTION))]
    fig_overview(df, split_at, outputs / "fig_01_overview.png")
    fig_weekly_heatmap(df, outputs / "fig_02_weekly_heatmap.png")
    fig_decomposition(df, outputs / "fig_03_decomposition.png")
    fig_autocorrelation(df, outputs / "fig_04_autocorrelation.png")
    fig_temperature(df, outputs / "fig_05_temperature.png")
    print("Exploratory analysis complete.")
    return 0


def _feature_frame_and_names(clean_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    frame = build_features_frame(clean_df)
    train_frame, test_frame = chronological_split(frame)
    names = [column for column in frame.columns if column != config.TARGET]
    return frame, train_frame, test_frame, names


def cmd_features(args: argparse.Namespace) -> int:
    data_dir, _ = _paths(args)
    clean_df = _load_clean(data_dir)
    frame, train_frame, test_frame, _ = _feature_frame_and_names(clean_df)
    frame.to_csv(data_dir / config.FEATURES_FILE)
    print(f"Engineered {len(frame.columns) - 1} features; "
          f"train {len(train_frame):,} / test {len(test_frame):,} rows "
          f"(chronological split).")
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    data_dir, outputs = _paths(args)
    clean_df = _load_clean(data_dir)
    _, train_frame, _, _ = _feature_frame_and_names(clean_df)
    comparison, champion = compare_models(train_frame, clean_df)
    outputs.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(outputs / config.MODEL_COMPARISON_FILE, index=False)
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nChampion: {champion}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    data_dir, outputs = _paths(args)
    clean_df = _load_clean(data_dir)
    _, train_frame, test_frame, names = _feature_frame_and_names(clean_df)
    _, champion_name = _load_comparison(outputs)
    model = fit_champion(champion_name, train_frame[names].to_numpy(),
                         train_frame[config.TARGET].to_numpy())
    evaluation = evaluate_champion(model, clean_df, train_frame, test_frame, names)

    apply_theme()
    fig_model_comparison(pd.read_csv(outputs / config.MODEL_COMPARISON_FILE),
                         outputs / "fig_06_model_comparison.png")
    fig_forecast_zoom(evaluation["records"], clean_df, outputs / "fig_07_forecast_zoom.png")
    fig_horizon_errors(evaluation["horizon_errors"], outputs / "fig_08_horizon_errors.png")
    fig_residuals(evaluation["one_step_actual"], evaluation["one_step_prediction"],
                  evaluation["test_index"], outputs / "fig_09_residuals.png")
    fig_scatter_prediction(evaluation["one_step_actual"], evaluation["one_step_prediction"],
                           outputs / "fig_10_scatter_prediction.png")
    fig_importance(evaluation["importance"], outputs / "fig_11_importance.png")

    evaluation["horizon_errors"].to_csv(outputs / config.HORIZON_ERRORS_FILE, index=False)
    summary_lines = [
        "=" * 70,
        "EVALUATION SUMMARY",
        "=" * 70,
        f"Model:            {champion_name}",
        f"Holdout RMSE:     {evaluation['test_rmse']:,.1f} MW",
        f"Holdout MAE:      {evaluation['test_mae']:,.1f} MW",
        f"Holdout MAPE:     {evaluation['test_mape']:.2f}%",
        f"Holdout R2:       {evaluation['test_r2']:.4f}",
        f"Day-ahead RMSE:   {evaluation['horizon_errors']['rmse'].mean():,.1f} MW "
        "(recursive, mean over horizons 1-24)",
        f"One-step RMSE:    {evaluation['chain_one_step_rmse']:,.1f} MW "
        "(same 168 evaluation hours)",
        "=" * 70,
    ]
    print("\n".join(summary_lines))
    (outputs / config.SUMMARY_FILE).write_text("\n".join(summary_lines), encoding="utf-8")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    data_dir, outputs = _paths(args)
    clean_df = _load_clean(data_dir)
    _, cleaning_report = clean_series(_load_raw(data_dir))
    comparison, champion_name = _load_comparison(outputs)

    # Rebuild the champion evaluation deterministically for a self-contained report.
    _, train_frame, test_frame, names = _feature_frame_and_names(clean_df)
    model = fit_champion(champion_name, train_frame[names].to_numpy(),
                         train_frame[config.TARGET].to_numpy())
    evaluation = evaluate_champion(model, clean_df, train_frame, test_frame, names)

    target = build_report(
        outputs,
        comparison=comparison,
        champion_name=champion_name,
        evaluation=evaluation,
        cleaning_report=cleaning_report,
    )
    print(f"Report written to {target}")
    return 0


def cmd_pipeline(args: argparse.Namespace) -> int:
    data_dir, outputs = _paths(args)
    data_dir.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    print("1/8 generating synthetic series ...")
    cmd_generate(args)
    print("\n2/8 profiling ...")
    cmd_profile(args)
    print("\n3/8 cleaning ...")
    cmd_clean(args)
    print("\n4/8 exploratory analysis ...")
    cmd_eda(args)
    print("\n5/8 feature engineering ...")
    cmd_features(args)
    print("\n6/8 model comparison (walk-forward) ...")
    cmd_models(args)
    print("\n7/8 champion evaluation ...")
    cmd_evaluate(args)
    print("\n8/8 assembling report ...")
    cmd_report(args)
    print(f"\nDone. Open {outputs / config.REPORT_FILE} in a browser.")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    commands = {
        "generate": cmd_generate,
        "profile": cmd_profile,
        "clean": cmd_clean,
        "eda": cmd_eda,
        "features": cmd_features,
        "models": cmd_models,
        "evaluate": cmd_evaluate,
        "report": cmd_report,
        "pipeline": cmd_pipeline,
    }
    return commands[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
