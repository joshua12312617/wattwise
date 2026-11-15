"""Tests for the time-series DGP and the cleaning pipeline."""

import unittest

import numpy as np
import pandas as pd

from wattwise import config
from wattwise.clean import clean_series, profile_series
from wattwise.datagen import generate_demand
from wattwise.stats import autocorrelation, mae, mape, rmse


class DataGenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = generate_demand(n_hours=3000, seed=42)

    def test_seed_is_deterministic(self):
        first = generate_demand(n_hours=500, seed=7)
        second = generate_demand(n_hours=500, seed=7)
        pd.testing.assert_frame_equal(first, second)

    def test_columns_and_index(self):
        self.assertEqual({config.TARGET, config.TEMP}, set(self.raw.columns))
        self.assertIsInstance(self.raw.index, pd.DatetimeIndex)

    def test_daily_seasonality_is_present(self):
        # Tested on the cleaned (regular-grid) series below: in the raw frame
        # the sensor gaps misalign the 24-hour lag, which is exactly the kind
        # of defect the cleaning stage exists to repair.
        cleaned, _ = clean_series(self.raw)
        _, values = autocorrelation(cleaned[config.TARGET].to_numpy(), 24)
        self.assertGreater(values[24], 0.5)

    def test_defects_are_present(self):
        self.assertGreater(int(self.raw.index.duplicated().sum()), 0)
        self.assertGreater(self.raw[config.TARGET].isna().sum(), 0)
        # sensor outages: index is not perfectly hourly
        full_hours = int(
            (self.raw.index.max() - self.raw.index.min()) / pd.Timedelta(hours=1)
        ) + 1
        self.assertGreater(full_hours, len(self.raw))
        # spikes push the maximum far above the 99th percentile
        self.assertGreater(
            self.raw[config.TARGET].max(),
            self.raw[config.TARGET].quantile(0.99) * 3,
        )

    def test_temperature_has_annual_cycle(self):
        sample = self.raw[config.TEMP].to_numpy()
        self.assertGreater(sample.max() - sample.min(), 5.0)


class CleanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = generate_demand(n_hours=3000, seed=42)
        cls.cleaned, cls.report = clean_series(cls.raw)

    def test_index_is_regular_hourly(self):
        differences = np.diff(self.cleaned.index).astype("timedelta64[h]").astype(int)
        self.assertTrue((differences == 1).all())
        self.assertEqual(0, int(self.cleaned.index.duplicated().sum()))

    def test_no_missing_values_remain(self):
        self.assertEqual(0, int(self.cleaned[config.TARGET].isna().sum()))
        self.assertEqual(0, int(self.cleaned[config.TEMP].isna().sum()))

    def test_report_counts_make_sense(self):
        self.assertEqual(3, self.report.duplicates_removed)
        self.assertGreater(self.report.gap_hours_filled, 10)
        self.assertGreaterEqual(self.report.values_interpolated,
                                self.report.gap_hours_filled)
        self.assertGreater(self.report.spikes_clamped, 0)

    def test_spikes_were_clamped(self):
        raw_max = self.raw[config.TARGET].max()
        cleaned_max = self.cleaned[config.TARGET].max()
        self.assertLess(cleaned_max, raw_max * 0.5)
        self.assertIn("spike_flagged", self.cleaned.columns)
        self.assertEqual(
            self.report.spikes_clamped,
            int(self.cleaned["spike_flagged"].sum()),
        )

    def test_cleaning_preserves_daily_cycle(self):
        _, values = autocorrelation(self.cleaned[config.TARGET].to_numpy(), 24)
        self.assertGreater(values[24], 0.5)


class StatsTests(unittest.TestCase):
    def test_mae_rmse_mape(self):
        y = np.array([100.0, 200.0])
        p = np.array([110.0, 190.0])
        self.assertAlmostEqual(10.0, mae(y, p))
        self.assertAlmostEqual(10.0, rmse(y, p))
        self.assertAlmostEqual(7.5, mape(y, p))

    def test_autocorrelation_at_zero_is_one(self):
        _, values = autocorrelation(np.arange(100.0), 5)
        self.assertAlmostEqual(1.0, values[0])


if __name__ == "__main__":
    unittest.main()
