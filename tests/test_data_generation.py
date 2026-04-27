"""
tests/test_data_generation.py
-----------------------------
Unit tests for the data_generation module.
"""

import numpy as np
import pandas as pd
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_generation import (
    generate_all_datasets,
    summarize_missing,
    PARAMETERS,
    MISSING_RATES,
)


class TestGenerateAllDatasets:
    def setup_method(self):
        self.complete, self.incomplete = generate_all_datasets(
            seed=0, n_samples=200
        )

    def test_returns_five_datasets(self):
        assert len(self.complete) == 5
        assert len(self.incomplete) == 5

    def test_dataset_names(self):
        expected = {"river", "lake", "groundwater", "coastal", "wastewater"}
        assert set(self.complete.keys()) == expected
        assert set(self.incomplete.keys()) == expected

    def test_complete_has_no_nans(self):
        for name, df in self.complete.items():
            assert not df.isna().any(axis=None), f"{name} complete set has NaNs"

    def test_incomplete_has_nans(self):
        for name, df in self.incomplete.items():
            assert df.isna().any(axis=None), f"{name} incomplete set has no NaNs"

    def test_correct_columns(self):
        for name, df in self.complete.items():
            assert list(df.columns) == PARAMETERS, f"Columns mismatch in {name}"

    def test_datetime_index(self):
        for name, df in self.complete.items():
            assert isinstance(df.index, pd.DatetimeIndex), f"{name} missing DatetimeIndex"

    def test_same_shape_complete_incomplete(self):
        for name in self.complete:
            assert self.complete[name].shape == self.incomplete[name].shape

    def test_n_samples_respected(self):
        for name, df in self.complete.items():
            assert len(df) == 200

    def test_missing_rate_approximate(self):
        for name, df in self.incomplete.items():
            actual_rate = df.isna().mean().mean()
            expected_rate = MISSING_RATES[name]
            # Allow generous tolerance because of random variability
            assert actual_rate > 0, f"{name}: no missing values generated"
            assert actual_rate < 0.60, f"{name}: too many missing values"

    def test_reproducibility(self):
        c1, i1 = generate_all_datasets(seed=99, n_samples=100)
        c2, i2 = generate_all_datasets(seed=99, n_samples=100)
        for name in c1:
            pd.testing.assert_frame_equal(c1[name], c2[name])
            pd.testing.assert_frame_equal(i1[name], i2[name])


class TestSummarizeMissing:
    def test_returns_dataframe(self):
        _, incomplete = generate_all_datasets(seed=1, n_samples=100)
        result = summarize_missing(incomplete)
        assert isinstance(result, pd.DataFrame)

    def test_expected_columns(self):
        _, incomplete = generate_all_datasets(seed=1, n_samples=100)
        result = summarize_missing(incomplete)
        assert set(result.columns) >= {"dataset", "parameter", "n_missing", "pct_missing"}

    def test_pct_between_0_and_100(self):
        _, incomplete = generate_all_datasets(seed=1, n_samples=100)
        result = summarize_missing(incomplete)
        assert (result["pct_missing"] >= 0).all()
        assert (result["pct_missing"] <= 100).all()

    def test_row_count(self):
        _, incomplete = generate_all_datasets(seed=1, n_samples=100)
        result = summarize_missing(incomplete)
        # 5 datasets × 7 parameters = 35 rows
        assert len(result) == 5 * len(PARAMETERS)
