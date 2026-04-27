"""
evaluation.py
-------------
Evaluation metrics and comparison utilities for imputation methods.

Functions
---------
rmse(true, pred)        – Root Mean Squared Error
mae(true, pred)         – Mean Absolute Error
mape(true, pred)        – Mean Absolute Percentage Error
r2(true, pred)          – Coefficient of Determination (R²)
evaluate_imputation(...)– Compute all metrics for one method on one dataset
compare_methods(...)    – Evaluate every method on every dataset, return summary
rank_methods(...)       – Rank methods by an aggregate score
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .imputation_methods import ImputationMethod, get_all_methods


# ---------------------------------------------------------------------------
# Individual metrics
# ---------------------------------------------------------------------------

def rmse(true: np.ndarray, pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    mask = ~np.isnan(true) & ~np.isnan(pred)
    if mask.sum() == 0:
        return np.nan
    return float(np.sqrt(np.mean((true[mask] - pred[mask]) ** 2)))


def mae(true: np.ndarray, pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    mask = ~np.isnan(true) & ~np.isnan(pred)
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs(true[mask] - pred[mask])))


def mape(true: np.ndarray, pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error (excludes near-zero true values)."""
    mask = ~np.isnan(true) & ~np.isnan(pred) & (np.abs(true) > 1e-9)
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((true[mask] - pred[mask]) / true[mask])) * 100)


def r2(true: np.ndarray, pred: np.ndarray) -> float:
    """Coefficient of determination R²."""
    mask = ~np.isnan(true) & ~np.isnan(pred)
    if mask.sum() < 2:
        return np.nan
    ss_res = np.sum((true[mask] - pred[mask]) ** 2)
    ss_tot = np.sum((true[mask] - np.mean(true[mask])) ** 2)
    if ss_tot == 0:
        return np.nan
    return float(1 - ss_res / ss_tot)


# ---------------------------------------------------------------------------
# Single-method, single-dataset evaluation
# ---------------------------------------------------------------------------

def evaluate_imputation(
    method: ImputationMethod,
    df_incomplete: pd.DataFrame,
    df_complete: pd.DataFrame,
    parameters: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Evaluate *method* on one dataset.

    Parameters
    ----------
    method : ImputationMethod
    df_incomplete : DataFrame with NaN gaps
    df_complete   : Ground-truth DataFrame (same shape, no NaN)
    parameters    : Columns to evaluate (default: all numeric columns)

    Returns
    -------
    DataFrame with columns [parameter, RMSE, MAE, MAPE, R2]
    """
    if parameters is None:
        parameters = list(df_incomplete.select_dtypes(include="number").columns)

    df_imputed = method.fit_transform(df_incomplete)

    rows = []
    for col in parameters:
        # Evaluate only on positions that were originally missing
        missing_mask = df_incomplete[col].isna().values
        if missing_mask.sum() == 0:
            continue
        true_vals = df_complete[col].values[missing_mask]
        pred_vals = df_imputed[col].values[missing_mask]

        rows.append(
            {
                "parameter": col,
                "RMSE":      rmse(true_vals, pred_vals),
                "MAE":       mae(true_vals, pred_vals),
                "MAPE":      mape(true_vals, pred_vals),
                "R2":        r2(true_vals, pred_vals),
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Multi-method, multi-dataset comparison
# ---------------------------------------------------------------------------

def compare_methods(
    complete_datasets: Dict[str, pd.DataFrame],
    incomplete_datasets: Dict[str, pd.DataFrame],
    methods: Optional[List[ImputationMethod]] = None,
) -> pd.DataFrame:
    """Evaluate all *methods* on all datasets.

    Returns
    -------
    DataFrame with columns [dataset, method, parameter, RMSE, MAE, MAPE, R2]
    """
    if methods is None:
        methods = get_all_methods()

    records = []
    dataset_names = list(complete_datasets.keys())

    for ds_name in dataset_names:
        df_comp = complete_datasets[ds_name]
        df_inc  = incomplete_datasets[ds_name]
        for method in methods:
            result = evaluate_imputation(method, df_inc, df_comp)
            result.insert(0, "method",  method.name)
            result.insert(0, "dataset", ds_name)
            records.append(result)

    return pd.concat(records, ignore_index=True)


def rank_methods(
    comparison_df: pd.DataFrame,
    metric: str = "RMSE",
    aggregation: str = "mean",
) -> pd.DataFrame:
    """Rank imputation methods by aggregated *metric* across all datasets and
    parameters.

    Parameters
    ----------
    metric      : One of 'RMSE', 'MAE', 'MAPE', 'R2'
    aggregation : 'mean' or 'median'

    Returns
    -------
    DataFrame sorted best → worst with columns [method, <metric>_agg, rank]
    """
    agg_fn = np.nanmean if aggregation == "mean" else np.nanmedian

    # For R2, higher is better; for error metrics, lower is better
    ascending = metric != "R2"

    summary = (
        comparison_df
        .groupby("method")[metric]
        .agg(lambda x: agg_fn(x.dropna().values))
        .reset_index()
        .rename(columns={metric: f"{metric}_{aggregation}"})
        .sort_values(f"{metric}_{aggregation}", ascending=ascending)
        .reset_index(drop=True)
    )
    summary["rank"] = range(1, len(summary) + 1)
    return summary


def aggregate_by_dataset(
    comparison_df: pd.DataFrame,
    metric: str = "RMSE",
) -> pd.DataFrame:
    """Return average *metric* per (dataset, method) pair."""
    return (
        comparison_df
        .groupby(["dataset", "method"])[metric]
        .mean()
        .reset_index()
        .sort_values(["dataset", metric])
    )


def best_method_per_dataset(
    comparison_df: pd.DataFrame,
    metric: str = "RMSE",
) -> pd.DataFrame:
    """Return the best method for each dataset based on *metric*."""
    agg = aggregate_by_dataset(comparison_df, metric)
    ascending = metric != "R2"
    idx = agg.groupby("dataset")[metric].transform(
        "min" if ascending else "max"
    ) == agg[metric]
    return agg[idx].reset_index(drop=True)
