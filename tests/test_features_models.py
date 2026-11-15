"""Tests for features, models, and walk-forward validation."""

import unittest

import numpy as np
import pandas as pd

from wattwise import config
from wattwise.clean import clean_series
from wattwise.datagen import generate_demand
from wattwise.features import (
    build_features_frame,
    chronological_split,
    predict_row,
    walk_forward_folds,
)
from wattwise.models import RidgeRegression, compare_models
from wattwise.stats import rmse


def cleaned_series(n_hours: int = 3000, seed: int = 42):
    raw = generate_demand(n_hours=n_hours, seed=seed)
    return clean_series(raw)[0]


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clean = cleaned_series()
        cls.frame = build_features_frame(cls.clean)

    def test_feature_columns_exist(self):
        columns = set(self.frame.columns)
        for expected in ("lag_1h", "lag_24h", "lag_168h", "mean_24h", "mean_168h",
                         "day_sin_1", "week_cos_1", "year_sin_1", "is_weekend",
                         "is_holiday", "temperature", "cooling_degrees"):
            self.assertIn(expected, columns)

    def test_no_nan_and_no_future_leak(self):
        self.assertEqual(0, int(self.frame.isna().sum().sum()))
        self.assertLess(self.frame.index[0], self.clean.index[200])

    def test_chronological_split_has_no_overlap(self):
        train, test = chronological_split(self.frame)
        self.assertLess(train.index.max(), test.index.min())
        self.assertAlmostEqual(len(test) / len(self.frame), 0.2, delta=0.01)

    def test_walk_forward_folds_are_future_only(self):
        folds = walk_forward_folds(self.frame, folds=3)
        self.assertEqual(3, len(folds))
        for train, validation in folds:
            self.assertLess(train.index.max(), validation.index.min())
            self.assertGreaterEqual(validation.index.min(), train.index.min())

    def test_predict_row_matches_batch_features(self):
        names = [c for c in self.frame.columns if c != config.TARGET]
        timestamp = self.frame.index[1500]
        row = predict_row(self.clean.loc[: timestamp - pd.Timedelta(hours=1)],
                          timestamp, float(self.clean.loc[timestamp, config.TEMP]),
                          names)
        expected = self.frame.loc[timestamp, names].to_numpy()
        np.testing.assert_allclose(row, expected, rtol=1e-9)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clean = cleaned_series()
        cls.frame = build_features_frame(cls.clean)
        cls.names = [c for c in cls.frame.columns if c != config.TARGET]
        cls.train, cls.test = chronological_split(cls.frame)

    def test_ridge_beats_persistence(self):
        model = RidgeRegression(alpha=10.0)
        model.fit(self.train[self.names].to_numpy(), self.train[config.TARGET].to_numpy())
        predictions = model.predict(self.test[self.names].to_numpy())
        model_rmse = rmse(self.test[config.TARGET].to_numpy(), predictions)
        persistence = self.test[config.TARGET].to_numpy()[1:]
        persistence_pred = self.test[config.TARGET].to_numpy()[:-1]
        persistence_rmse = rmse(persistence, persistence_pred)
        self.assertLess(model_rmse, persistence_rmse)

    def test_compare_models_returns_frame_with_baselines(self):
        comparison, champion = compare_models(self.train, self.clean)
        self.assertIn("model", comparison.columns)
        self.assertIn("rmse", comparison.columns)
        self.assertIn("recursive_rmse", comparison.columns)
        models = set(comparison["model"])
        self.assertIn("persistence (yesterday hour)", models)
        self.assertIn("seasonal naive (last week)", models)
        self.assertIn("ridge (numpy)", models)
        self.assertEqual(comparison.iloc[0]["model"], champion)
        self.assertTrue((comparison["rmse"] > 0).all())
        self.assertFalse(comparison["recursive_rmse"].iloc[0:3].isna().all())


if __name__ == "__main__":
    unittest.main()
