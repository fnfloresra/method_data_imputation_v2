"""
imputation_methods.py
---------------------
Wrappers around common data imputation strategies, unified under a single
``ImputationMethod`` interface so they can be evaluated uniformly.

Methods implemented
-------------------
1.  MeanImputer          – replace NaN with column mean
2.  MedianImputer        – replace NaN with column median
3.  ForwardFillImputer   – propagate last valid observation forward (LOCF)
4.  BackwardFillImputer  – propagate next valid observation backward (NOCB)
5.  LinearInterpolation  – piecewise-linear fill along the time axis
6.  SplineInterpolation  – cubic-spline fill along the time axis
7.  KNNImputer           – k-nearest-neighbours in feature space
8.  MICEImputer          – Multivariate Imputation by Chained Equations
                           (sklearn IterativeImputer)
9.  SeasonalDecompositionImputer – fill gaps using seasonal + trend components
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer as _SKLearnKNNImputer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer as _IterativeImputer


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------

class ImputationMethod(ABC):
    """Common interface for all imputation methods."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name used in reports and plots."""

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Impute missing values in *df* and return a completed DataFrame."""
        result = self._impute(df.copy())
        # Safety: if any NaN remains (e.g. leading/trailing for fill methods),
        # back-fill then forward-fill as a last resort.
        if result.isna().any(axis=None):
            result = result.bfill().ffill()
        # Final fallback: column mean for columns still containing NaN
        for col in result.columns[result.isna().any()]:
            result[col].fillna(result[col].mean(), inplace=True)
        return result

    @abstractmethod
    def _impute(self, df: pd.DataFrame) -> pd.DataFrame:
        """Subclasses implement the actual imputation logic here."""


# ---------------------------------------------------------------------------
# Concrete implementations
# ---------------------------------------------------------------------------

class MeanImputer(ImputationMethod):
    name = "Mean"

    def _impute(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.fillna(df.mean())


class MedianImputer(ImputationMethod):
    name = "Median"

    def _impute(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.fillna(df.median())


class ForwardFillImputer(ImputationMethod):
    name = "Forward Fill"

    def __init__(self, limit: Optional[int] = None):
        self.limit = limit

    def _impute(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.ffill(limit=self.limit)


class BackwardFillImputer(ImputationMethod):
    name = "Backward Fill"

    def __init__(self, limit: Optional[int] = None):
        self.limit = limit

    def _impute(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.bfill(limit=self.limit)


class LinearInterpolation(ImputationMethod):
    name = "Linear Interpolation"

    def _impute(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.interpolate(method="linear", limit_direction="both")


class SplineInterpolation(ImputationMethod):
    name = "Spline Interpolation"

    def __init__(self, order: int = 3):
        self.order = order

    def _impute(self, df: pd.DataFrame) -> pd.DataFrame:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return df.interpolate(
                method="spline", order=self.order, limit_direction="both"
            )


class KNNImputer(ImputationMethod):
    name = "KNN"

    def __init__(self, n_neighbors: int = 5):
        self.n_neighbors = n_neighbors
        self._imputer = _SKLearnKNNImputer(n_neighbors=n_neighbors)

    def _impute(self, df: pd.DataFrame) -> pd.DataFrame:
        imputed = self._imputer.fit_transform(df.values)
        return pd.DataFrame(imputed, index=df.index, columns=df.columns)


class MICEImputer(ImputationMethod):
    name = "MICE"

    def __init__(self, max_iter: int = 10, random_state: int = 42):
        self.max_iter = max_iter
        self.random_state = random_state
        self._imputer = _IterativeImputer(
            max_iter=max_iter, random_state=random_state
        )

    def _impute(self, df: pd.DataFrame) -> pd.DataFrame:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            imputed = self._imputer.fit_transform(df.values)
        return pd.DataFrame(imputed, index=df.index, columns=df.columns)


class SeasonalDecompositionImputer(ImputationMethod):
    """Fill gaps using the seasonal + trend components from STL decomposition.

    For each column independently:
    1. Estimate period from autocorrelation (default 24 for hourly data).
    2. Compute a rolling-mean trend and a seasonal pattern.
    3. Replace NaN positions with (trend + seasonal) estimate.
    """

    name = "Seasonal Decomposition"

    def __init__(self, period: int = 24):
        self.period = period

    def _impute(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in df.columns:
            series = df[col].copy()
            if not series.isna().any():
                continue
            out[col] = self._impute_series(series)
        return out

    def _impute_series(self, series: pd.Series) -> pd.Series:
        s = series.copy()
        p = self.period

        # Trend: centered rolling mean on the non-NaN values
        trend = s.interpolate(method="linear", limit_direction="both").rolling(
            window=p, center=True, min_periods=1
        ).mean()

        # Seasonal: average residual at each phase within the period
        residual = s - trend
        phase = np.arange(len(s)) % p
        seasonal = np.zeros(len(s))
        for ph in range(p):
            vals = residual[phase == ph].dropna()
            seasonal[phase == ph] = vals.mean() if len(vals) > 0 else 0.0

        estimate = trend + seasonal
        s[s.isna()] = estimate[s.isna()]
        return s


# ---------------------------------------------------------------------------
# Registry helper
# ---------------------------------------------------------------------------

def get_all_methods() -> list[ImputationMethod]:
    """Return one instance of every implemented imputation method."""
    return [
        MeanImputer(),
        MedianImputer(),
        ForwardFillImputer(),
        BackwardFillImputer(),
        LinearInterpolation(),
        SplineInterpolation(),
        KNNImputer(),
        MICEImputer(),
        SeasonalDecompositionImputer(),
    ]
