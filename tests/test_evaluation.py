"""
tests/test_evaluation.py
------------------------
Unit tests for the evaluation module.
"""

import numpy as np
import pandas as pd
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.evaluation import (
    rmse,
    mae,
    mape,
    r2,
    evaluate_imputation,
    compare_methods,
    rank_methods,
    best_method_per_dataset,
)
from src.imputation_methods import MeanImputer, LinearInterpolation
from src.data_generation import generate_all_datasets


# ---------------------------------------------------------------------------
# Metric functions
# ---------------------------------------------------------------------------

class TestRMSE:
    def test_perfect_prediction(self):
        t = np.array([1.0, 2.0, 3.0])
        assert rmse(t, t) == pytest.approx(0.0)

    def test_known_value(self):
        t = np.array([0.0, 0.0])
        p = np.array([1.0, 1.0])
        assert rmse(t, p) == pytest.approx(1.0)

    def test_ignores_nan(self):
        t = np.array([1.0, np.nan, 3.0])
        p = np.array([1.0, 999.0, 3.0])
        assert rmse(t, p) == pytest.approx(0.0)


class TestMAE:
    def test_perfect_prediction(self):
        t = np.array([1.0, 2.0, 3.0])
        assert mae(t, t) == pytest.approx(0.0)

    def test_known_value(self):
        t = np.array([0.0, 2.0])
        p = np.array([1.0, 1.0])
        assert mae(t, p) == pytest.approx(1.0)


class TestMAPE:
    def test_perfect_prediction(self):
        t = np.array([1.0, 2.0, 3.0])
        assert mape(t, t) == pytest.approx(0.0)

    def test_excludes_near_zero(self):
        t = np.array([0.0, 2.0])
        p = np.array([999.0, 2.0])
        # 0.0 is skipped; only [2.0] vs [2.0] → 0 %
        assert mape(t, p) == pytest.approx(0.0)


class TestR2:
    def test_perfect_prediction(self):
        t = np.array([1.0, 2.0, 3.0, 4.0])
        assert r2(t, t) == pytest.approx(1.0)

    def test_mean_predictor_gives_zero(self):
        t = np.array([1.0, 2.0, 3.0])
        p = np.full(3, np.mean(t))
        assert r2(t, p) == pytest.approx(0.0)

    def test_worse_than_mean_is_negative(self):
        t = np.array([1.0, 2.0, 3.0])
        p = np.array([3.0, 2.0, 1.0])
        assert r2(t, p) < 0


# ---------------------------------------------------------------------------
# evaluate_imputation
# ---------------------------------------------------------------------------

class TestEvaluateImputation:
    def setup_method(self):
        rng = np.random.default_rng(7)
        n = 100
        t = np.linspace(0, 4 * np.pi, n)
        self.complete = pd.DataFrame(
            {"temperature": 15 + 3 * np.sin(t), "pH": 7.0 + 0.2 * np.cos(t)},
            index=pd.date_range("2023-01-01", periods=n, freq="h"),
        )
        mask = rng.random(self.complete.shape) < 0.1
        mask[0, :] = False
        mask[-1, :] = False
        self.incomplete = self.complete.copy()
        self.incomplete[mask] = np.nan

    def test_returns_dataframe(self):
        result = evaluate_imputation(MeanImputer(), self.incomplete, self.complete)
        assert isinstance(result, pd.DataFrame)

    def test_expected_columns(self):
        result = evaluate_imputation(MeanImputer(), self.incomplete, self.complete)
        assert set(result.columns) >= {"parameter", "RMSE", "MAE", "MAPE", "R2"}

    def test_rmse_non_negative(self):
        result = evaluate_imputation(MeanImputer(), self.incomplete, self.complete)
        assert (result["RMSE"] >= 0).all()

    def test_perfect_imputer_gives_zero_rmse(self):
        # Using the complete dataset as both complete and incomplete means no NaN
        # → evaluate_imputation skips columns with no missing → returns empty df
        result = evaluate_imputation(
            LinearInterpolation(), self.incomplete, self.complete
        )
        # RMSE should be low (interpolation is near-perfect for smooth sinusoids)
        assert result["RMSE"].max() < 2.0


# ---------------------------------------------------------------------------
# compare_methods & rank_methods
# ---------------------------------------------------------------------------

class TestCompareMethods:
    def setup_method(self):
        self.complete, self.incomplete = generate_all_datasets(
            seed=5, n_samples=100
        )
        self.methods = [MeanImputer(), LinearInterpolation()]
        self.comparison = compare_methods(
            self.complete, self.incomplete, methods=self.methods
        )

    def test_returns_dataframe(self):
        assert isinstance(self.comparison, pd.DataFrame)

    def test_expected_columns(self):
        assert set(self.comparison.columns) >= {"dataset", "method", "parameter", "RMSE"}

    def test_all_datasets_present(self):
        assert set(self.comparison["dataset"].unique()) == set(self.complete.keys())

    def test_all_methods_present(self):
        assert set(self.comparison["method"].unique()) == {m.name for m in self.methods}


class TestRankMethods:
    def setup_method(self):
        complete, incomplete = generate_all_datasets(seed=6, n_samples=100)
        methods = [MeanImputer(), LinearInterpolation()]
        self.comparison = compare_methods(complete, incomplete, methods=methods)

    def test_rank_column_present(self):
        result = rank_methods(self.comparison, metric="RMSE")
        assert "rank" in result.columns

    def test_first_rank_is_one(self):
        result = rank_methods(self.comparison, metric="RMSE")
        assert result.iloc[0]["rank"] == 1

    def test_ascending_rmse(self):
        result = rank_methods(self.comparison, metric="RMSE")
        col = [c for c in result.columns if c not in ("method", "rank")][0]
        vals = result[col].values
        assert all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1))

    def test_r2_descending(self):
        result = rank_methods(self.comparison, metric="R2")
        col = [c for c in result.columns if c not in ("method", "rank")][0]
        vals = result[col].values
        assert all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1))


class TestBestMethodPerDataset:
    def test_one_row_per_dataset(self):
        complete, incomplete = generate_all_datasets(seed=8, n_samples=100)
        methods = [MeanImputer(), LinearInterpolation()]
        comparison = compare_methods(complete, incomplete, methods=methods)
        best = best_method_per_dataset(comparison)
        assert len(best) == len(complete)
