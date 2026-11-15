"""Central configuration for WattWise: paths, constants, and schemas."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_SEED = 42
DEFAULT_N_HOURS = 17520  # two years of hourly data
DEFAULT_START = "2023-01-01"

RAW_FILE = "raw_demand.csv"
CLEAN_FILE = "demand_clean.csv"
FEATURES_FILE = "features.csv"
PROFILE_FILE = "01_profile.txt"
CLEANING_REPORT_FILE = "02_cleaning_report.txt"
MODEL_COMPARISON_FILE = "04_model_comparison.csv"
HORIZON_ERRORS_FILE = "05_horizon_errors.csv"
SUMMARY_FILE = "summary.txt"
REPORT_FILE = "report.html"

TARGET = "demand_mw"
TEMP = "temperature_c"
INDEX_NAME = "timestamp"

# Fixed holiday dates (month, day) that depress demand.
HOLIDAYS = {
    (1, 1), (1, 2), (4, 9), (5, 1), (6, 12), (8, 26),
    (11, 1), (11, 30), (12, 24), (12, 25), (12, 31),
}
HOLIDAY_MULTIPLIER = 0.85

# Cleaning thresholds.
SPIKE_MAD_MULTIPLIER = 8.0  # flag when |x - median| exceeds this many MADs
MAX_INTERPOLATE_HOURS = 6  # gaps longer than this are not linearly bridged

# Forecasting setup.
TEST_FRACTION = 0.2  # chronologically last 20% is the holdout
FORECAST_HORIZON = 24  # recursive day-ahead forecast
WALK_FORWARD_FOLDS = 4

LAG_HOURS = (1, 2, 3, 24, 48, 168)
YEARLY_FOURIER_ORDERS = 3
WEEKLY_FOURIER_ORDERS = 3
DAILY_FOURIER_ORDERS = 4
