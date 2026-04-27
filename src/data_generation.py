"""
data_generation.py
------------------
Generates five synthetic multivariate time-series datasets representing
water quality monitoring at different aquatic environments.

Datasets
--------
1. River      – fast-varying conditions (turbulent flow)
2. Lake        – slow-varying conditions (stratified)
3. Groundwater – stable with slow trends
4. Coastal     – tidal influence (periodic signal)
5. Wastewater  – high variability with daily treatment cycles

Each dataset contains the following water quality parameters:
  - Temperature (°C)
  - pH
  - Dissolved Oxygen (mg/L)  – DO
  - Conductivity (µS/cm)
  - Turbidity (NTU)
  - Nitrate (mg/L)
  - Phosphate (mg/L)

Missing values are introduced using three mechanisms:
  - MCAR (Missing Completely At Random)
  - MAR  (Missing At Random – correlated with another variable)
  - MNAR (Missing Not At Random – extreme values more likely to be missing)
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple


RANDOM_SEED = 42
N_SAMPLES = 2016          # 12 weeks (84 days) at 1-hour resolution
FREQ = "h"               # hourly timestamps
START_DATE = "2023-01-01"

PARAMETERS = [
    "temperature",
    "pH",
    "dissolved_oxygen",
    "conductivity",
    "turbidity",
    "nitrate",
    "phosphate",
]

# Missing-rate per dataset (fraction of values removed per column)
MISSING_RATES: Dict[str, float] = {
    "river":       0.10,
    "lake":        0.08,
    "groundwater": 0.06,
    "coastal":     0.12,
    "wastewater":  0.15,
}


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _time_index(n: int = N_SAMPLES, freq: str = FREQ, start: str = START_DATE) -> pd.DatetimeIndex:
    return pd.date_range(start=start, periods=n, freq=freq)


def _add_noise(signal: np.ndarray, std: float, rng: np.random.Generator) -> np.ndarray:
    return signal + rng.normal(0, std, size=signal.shape)


def _introduce_missing(
    df: pd.DataFrame,
    missing_rate: float,
    rng: np.random.Generator,
    mechanism: str = "mixed",
) -> pd.DataFrame:
    """Return a copy of *df* with NaNs introduced according to *mechanism*.

    Parameters
    ----------
    mechanism : {'mcar', 'mar', 'mnar', 'mixed'}
        The missingness mechanism to apply.
    """
    df = df.copy()
    n = len(df)

    for col in df.columns:
        if mechanism == "mcar" or (mechanism == "mixed" and rng.random() < 0.4):
            mask = rng.random(n) < missing_rate
        elif mechanism == "mar" or (mechanism == "mixed" and rng.random() < 0.7):
            # MAR: probability of being missing depends on temperature
            ref = df["temperature"].values if "temperature" in df.columns else rng.random(n)
            ref_norm = (ref - ref.min()) / ((ref.max() - ref.min()) + 1e-9)
            prob = missing_rate * (0.5 + ref_norm)
            prob = np.clip(prob, 0, 0.5)
            mask = rng.random(n) < prob
        else:
            # MNAR: extreme values are more likely missing
            vals = df[col].values
            z = np.abs((vals - np.nanmean(vals)) / (np.nanstd(vals) + 1e-9))
            prob = missing_rate * (1 + z / 3)
            prob = np.clip(prob, 0, 0.6)
            mask = rng.random(n) < prob
        df.loc[mask, col] = np.nan

    return df


# ---------------------------------------------------------------------------
# Individual dataset generators
# ---------------------------------------------------------------------------

def _river_dataset(rng: np.random.Generator, n: int = N_SAMPLES) -> pd.DataFrame:
    """Simulate river water quality with rapid diurnal variation."""
    t = np.linspace(0, n / 24, n)          # time in days
    diurnal = np.sin(2 * np.pi * t)        # daily cycle

    temp         = _add_noise(18 + 5 * diurnal + 0.05 * t,          0.5, rng)
    ph           = _add_noise(7.5 + 0.3 * diurnal,                  0.1, rng)
    do           = _add_noise(9 - 0.4 * (temp - 18),                0.4, rng)
    conductivity = _add_noise(450 + 30 * np.sin(2 * np.pi * t / 7), 10,  rng)
    turbidity    = _add_noise(20 + 15 * rng.random(n),              2,   rng)
    nitrate      = _add_noise(3.5 + 0.5 * np.cos(2 * np.pi * t),   0.2, rng)
    phosphate    = _add_noise(0.15 + 0.05 * rng.random(n),          0.02, rng)

    return pd.DataFrame(
        dict(temperature=temp, pH=ph, dissolved_oxygen=do,
             conductivity=conductivity, turbidity=turbidity,
             nitrate=nitrate, phosphate=phosphate),
        index=_time_index(n),
    )


def _lake_dataset(rng: np.random.Generator, n: int = N_SAMPLES) -> pd.DataFrame:
    """Simulate lake (reservoir) water quality with thermal stratification."""
    t = np.linspace(0, n / 24, n)
    seasonal = np.sin(2 * np.pi * t / 365)

    temp         = _add_noise(15 + 8 * seasonal,                            0.3, rng)
    ph           = _add_noise(7.8 + 0.5 * seasonal,                         0.08, rng)
    do           = _add_noise(8.5 - 0.6 * (temp - 15),                      0.3, rng)
    conductivity = _add_noise(300 + 20 * seasonal,                           8,  rng)
    turbidity    = _add_noise(5 + 3 * seasonal,                              1,  rng)
    nitrate      = _add_noise(1.5 + 0.3 * seasonal,                          0.1, rng)
    phosphate    = _add_noise(0.08 + 0.02 * seasonal,                        0.01, rng)

    return pd.DataFrame(
        dict(temperature=temp, pH=ph, dissolved_oxygen=do,
             conductivity=conductivity, turbidity=turbidity,
             nitrate=nitrate, phosphate=phosphate),
        index=_time_index(n),
    )


def _groundwater_dataset(rng: np.random.Generator, n: int = N_SAMPLES) -> pd.DataFrame:
    """Simulate groundwater quality – stable with slow trends."""
    t = np.linspace(0, n / 24, n)

    temp         = _add_noise(12 + 0.002 * t,                               0.1, rng)
    ph           = _add_noise(7.2 + 0.0005 * t,                             0.05, rng)
    do           = _add_noise(5 - 0.001 * t,                                0.2, rng)
    conductivity = _add_noise(600 + 0.05 * t,                               15,  rng)
    turbidity    = _add_noise(2 + 0.5 * rng.random(n),                      0.3, rng)
    nitrate      = _add_noise(8 + 0.01 * t,                                  0.3, rng)
    phosphate    = _add_noise(0.05 + 0.001 * rng.random(n),                  0.005, rng)

    return pd.DataFrame(
        dict(temperature=temp, pH=ph, dissolved_oxygen=do,
             conductivity=conductivity, turbidity=turbidity,
             nitrate=nitrate, phosphate=phosphate),
        index=_time_index(n),
    )


def _coastal_dataset(rng: np.random.Generator, n: int = N_SAMPLES) -> pd.DataFrame:
    """Simulate coastal water quality with tidal (12.4-h) and diurnal cycles."""
    t = np.linspace(0, n / 24, n)
    tidal   = np.sin(2 * np.pi * t * 24 / 12.4)   # tidal period ≈ 12.4 h
    diurnal = np.sin(2 * np.pi * t)

    temp         = _add_noise(20 + 4 * diurnal + tidal,                     0.6, rng)
    ph           = _add_noise(8.1 + 0.2 * tidal,                            0.05, rng)
    do           = _add_noise(7.5 + 0.5 * tidal,                            0.4, rng)
    conductivity = _add_noise(35000 + 1000 * tidal,                         200, rng)
    turbidity    = _add_noise(15 + 10 * np.abs(tidal),                      2,  rng)
    nitrate      = _add_noise(0.8 + 0.2 * tidal,                            0.05, rng)
    phosphate    = _add_noise(0.04 + 0.01 * np.abs(tidal),                  0.005, rng)

    return pd.DataFrame(
        dict(temperature=temp, pH=ph, dissolved_oxygen=do,
             conductivity=conductivity, turbidity=turbidity,
             nitrate=nitrate, phosphate=phosphate),
        index=_time_index(n),
    )


def _wastewater_dataset(rng: np.random.Generator, n: int = N_SAMPLES) -> pd.DataFrame:
    """Simulate wastewater treatment plant effluent with strong daily cycles."""
    t = np.linspace(0, n / 24, n)
    daily = np.sin(2 * np.pi * t)          # diurnal loading pattern

    temp         = _add_noise(22 + 3 * daily,                               1.0, rng)
    ph           = _add_noise(7.0 + 0.8 * daily,                            0.2, rng)
    do           = _add_noise(6 - 1.5 * daily,                              0.6, rng)
    conductivity = _add_noise(800 + 200 * daily,                            30,  rng)
    turbidity    = _add_noise(30 + 20 * np.abs(daily),                      5,  rng)
    nitrate      = _add_noise(10 + 5 * daily,                               1,  rng)
    phosphate    = _add_noise(1.5 + 0.8 * np.abs(daily),                   0.2, rng)

    return pd.DataFrame(
        dict(temperature=temp, pH=ph, dissolved_oxygen=do,
             conductivity=conductivity, turbidity=turbidity,
             nitrate=nitrate, phosphate=phosphate),
        index=_time_index(n),
    )


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

_GENERATORS = {
    "river":       _river_dataset,
    "lake":        _lake_dataset,
    "groundwater": _groundwater_dataset,
    "coastal":     _coastal_dataset,
    "wastewater":  _wastewater_dataset,
}


def generate_all_datasets(
    seed: int = RANDOM_SEED,
    n_samples: int = N_SAMPLES,
    mechanism: str = "mixed",
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    """Generate all five datasets.

    Returns
    -------
    complete : dict[str, pd.DataFrame]
        Datasets without any missing values (ground truth).
    incomplete : dict[str, pd.DataFrame]
        Datasets with artificially introduced missing values.
    """
    rng = np.random.default_rng(seed)
    complete: Dict[str, pd.DataFrame] = {}
    incomplete: Dict[str, pd.DataFrame] = {}

    for name, gen_fn in _GENERATORS.items():
        df_complete = gen_fn(rng, n=n_samples)
        df_incomplete = _introduce_missing(
            df_complete, MISSING_RATES[name], rng, mechanism=mechanism
        )
        complete[name] = df_complete
        incomplete[name] = df_incomplete

    return complete, incomplete


def summarize_missing(datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return a summary table of missing values per dataset and parameter."""
    rows = []
    for name, df in datasets.items():
        for col in df.columns:
            n_miss = df[col].isna().sum()
            rows.append(
                {
                    "dataset":    name,
                    "parameter":  col,
                    "n_missing":  n_miss,
                    "pct_missing": round(100 * n_miss / len(df), 2),
                }
            )
    return pd.DataFrame(rows)
