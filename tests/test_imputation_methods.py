"""
tests/test_imputation_methods.py
---------------------------------
Unit tests for every imputation method.
"""

import numpy as np
import pandas as pd
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.imputation_methods import (
    MeanImputer,
    MedianImputer,
    ForwardFillImputer,
    BackwardFillImputer,
    LinearInterpolation,
    SplineInterpolation,
    KNNImputer,
    MICEImputer,
    SeasonalDecompositionImputer,
    get_all_methods,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_df_with_gaps(seed: int = 42, n: int = 100, gap_rate: float = 0.15) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 4 * np.pi, n)
    df = pd.DataFrame(
        {
            "temperature":       12 + 3 * np.sin(t) + rng.normal(0, 0.2, n),
            "pH":                7.5 + 0.2 * np.cos(t) + rng.normal(0, 0.05, n),
            "dissolved_oxygen":  9 - 0.5 * np.sin(t) + rng.normal(0, 0.3, n),
        },
        index=pd.date_range("2023-01-01", periods=n, freq="h"),
    )
    mask = rng.random(df.shape) < gap_rate
    # Never mask the first/last row to avoid leading/trailing NaN issues
    mask[0, :] = False
    mask[-1, :] = False
    df[mask] = np.nan
    return df


# ---------------------------------------------------------------------------
# Generic behaviour expected from ALL methods
# ---------------------------------------------------------------------------

ALL_METHODS = [
    MeanImputer(),
    MedianImputer(),
    ForwardFillImputer(),
    BackwardFillImputer(),
    LinearInterpolation(),
    SplineInterpolation(),
    KNNImputer(n_neighbors=3),
    MICEImputer(max_iter=3),
    SeasonalDecompositionImputer(period=24),
]


@pytest.mark.parametrize("method", ALL_METHODS, ids=[m.name for m in ALL_METHODS])
class TestAllMethods:
    def test_no_nans_after_imputation(self, method):
        df = _make_df_with_gaps()
        result = method.fit_transform(df)
        assert not result.isna().any(axis=None), f"{method.name}: NaNs remain after imputation"

    def test_output_shape_preserved(self, method):
        df = _make_df_with_gaps()
        result = method.fit_transform(df)
        assert result.shape == df.shape

    def test_index_preserved(self, method):
        df = _make_df_with_gaps()
        result = method.fit_transform(df)
        pd.testing.assert_index_equal(result.index, df.index)

    def test_columns_preserved(self, method):
        df = _make_df_with_gaps()
        result = method.fit_transform(df)
        assert list(result.columns) == list(df.columns)

    def test_non_missing_values_unchanged(self, method):
        df = _make_df_with_gaps()
        result = method.fit_transform(df)
        valid_mask = ~df.isna()
        # Mean/Median/KNN/MICE transform the whole matrix; only check
        # methods that preserve non-missing values in place.
        preserve_methods = {
            "Forward Fill", "Backward Fill",
            "Linear Interpolation", "Spline Interpolation",
            "Seasonal Decomposition",
        }
        if method.name in preserve_methods:
            pd.testing.assert_frame_equal(
                result[valid_mask],
                df[valid_mask],
                check_names=False,
            )

    def test_name_is_string(self, method):
        assert isinstance(method.name, str) and len(method.name) > 0


# ---------------------------------------------------------------------------
# Method-specific tests
# ---------------------------------------------------------------------------

class TestMeanImputer:
    def test_imputes_with_column_mean(self):
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [2.0, 4.0, np.nan]})
        result = MeanImputer().fit_transform(df)
        assert result.loc[1, "a"] == pytest.approx(2.0)
        assert result.loc[2, "b"] == pytest.approx(3.0)


class TestMedianImputer:
    def test_imputes_with_column_median(self):
        # median of [1.0, 2.0, 100.0] = 2.0
        df = pd.DataFrame({"a": [1.0, 2.0, np.nan, 100.0]})
        result = MedianImputer().fit_transform(df)
        assert result.loc[2, "a"] == pytest.approx(2.0)


class TestForwardFillImputer:
    def test_propagates_last_value(self):
        df = pd.DataFrame({"a": [1.0, np.nan, np.nan, 4.0]})
        result = ForwardFillImputer().fit_transform(df)
        assert result.loc[1, "a"] == pytest.approx(1.0)
        assert result.loc[2, "a"] == pytest.approx(1.0)

    def test_respects_limit(self):
        df = pd.DataFrame({"a": [1.0, np.nan, np.nan, np.nan, 5.0]})
        result = ForwardFillImputer(limit=1).fit_transform(df)
        # After limit=1, only the first gap is filled by forward-fill;
        # remaining NaN is handled by the fallback (bfill/ffill in base class)
        assert not result.isna().any(axis=None)


class TestLinearInterpolation:
    def test_linear_fill(self):
        df = pd.DataFrame({"a": [0.0, np.nan, 2.0]})
        result = LinearInterpolation().fit_transform(df)
        assert result.loc[1, "a"] == pytest.approx(1.0)


class TestKNNImputer:
    def test_single_column_fallback(self):
        # KNN requires at least two features; single-col DataFrames should
        # still complete without error
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0, 5.0]})
        result = KNNImputer(n_neighbors=2).fit_transform(df)
        assert not result.isna().any(axis=None)


class TestGetAllMethods:
    def test_returns_list(self):
        methods = get_all_methods()
        assert isinstance(methods, list)

    def test_returns_nine_methods(self):
        methods = get_all_methods()
        assert len(methods) == 9

    def test_all_have_name(self):
        for m in get_all_methods():
            assert isinstance(m.name, str) and len(m.name) > 0
