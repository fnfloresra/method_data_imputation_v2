"""
visualization.py
----------------
Plotting utilities for the data imputation guideline project.

Functions
---------
plot_missing_heatmap   – Heatmap of missing values per dataset/parameter
plot_time_series       – Original vs imputed time series for one parameter
plot_metric_comparison – Bar chart comparing methods by a metric
plot_heatmap_scores    – Heatmap of method × dataset scores
plot_rank_summary      – Ranked summary across all datasets
"""

from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import seaborn as sns


# ---------------------------------------------------------------------------
# Style defaults
# ---------------------------------------------------------------------------
_PALETTE = "tab10"
plt.rcParams.update({"figure.dpi": 100, "figure.facecolor": "white"})


# ---------------------------------------------------------------------------
# Missing-value overview
# ---------------------------------------------------------------------------

def plot_missing_heatmap(
    datasets: Dict[str, pd.DataFrame],
    figsize: tuple = (14, 6),
) -> plt.Figure:
    """Heatmap of missingness rates (%) across datasets and parameters."""
    rows = []
    for name, df in datasets.items():
        row = {col: 100 * df[col].isna().mean() for col in df.columns}
        row["dataset"] = name
        rows.append(row)

    matrix = pd.DataFrame(rows).set_index("dataset")

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        ax=ax,
        cbar_kws={"label": "% Missing"},
        linewidths=0.5,
    )
    ax.set_title("Missing Values (%) per Dataset and Parameter", fontsize=14, pad=12)
    ax.set_xlabel("Water Quality Parameter")
    ax.set_ylabel("Dataset")
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Time-series comparison
# ---------------------------------------------------------------------------

def plot_time_series(
    df_complete: pd.DataFrame,
    df_incomplete: pd.DataFrame,
    df_imputed: pd.DataFrame,
    parameter: str,
    dataset_name: str,
    method_name: str,
    n_points: int = 500,
    figsize: tuple = (14, 4),
) -> plt.Figure:
    """Plot original, masked, and imputed series for one parameter."""
    idx = df_complete.index[:n_points]

    true  = df_complete[parameter].iloc[:n_points]
    miss  = df_incomplete[parameter].iloc[:n_points]
    imp   = df_imputed[parameter].iloc[:n_points]
    gap_mask = miss.isna()

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(idx, true.values,              color="steelblue",  lw=1.2, label="Original",  alpha=0.8)
    ax.plot(idx, imp.values,               color="tomato",     lw=1.2, label="Imputed",   alpha=0.8, linestyle="--")
    ax.scatter(
        idx[gap_mask], imp.values[gap_mask],
        color="orange", s=12, zorder=5, label="Filled gaps"
    )
    ax.set_title(f"{dataset_name.capitalize()} – {parameter} | {method_name}", fontsize=13)
    ax.set_xlabel("Time")
    ax.set_ylabel(parameter)
    ax.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Metric comparison charts
# ---------------------------------------------------------------------------

def plot_metric_comparison(
    comparison_df: pd.DataFrame,
    metric: str = "RMSE",
    figsize: tuple = (14, 5),
) -> plt.Figure:
    """Grouped bar chart: methods × datasets for one metric."""
    pivot = (
        comparison_df
        .groupby(["dataset", "method"])[metric]
        .mean()
        .unstack("method")
    )

    fig, ax = plt.subplots(figsize=figsize)
    pivot.plot(kind="bar", ax=ax, colormap=_PALETTE, edgecolor="white", width=0.75)
    ax.set_title(f"Average {metric} by Dataset and Imputation Method", fontsize=13, pad=10)
    ax.set_xlabel("Dataset")
    ax.set_ylabel(metric)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    ax.legend(title="Method", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    return fig


def plot_heatmap_scores(
    comparison_df: pd.DataFrame,
    metric: str = "RMSE",
    figsize: tuple = (12, 6),
) -> plt.Figure:
    """Heatmap of mean *metric* for each (method, dataset) cell."""
    pivot = (
        comparison_df
        .groupby(["method", "dataset"])[metric]
        .mean()
        .unstack("dataset")
    )
    # Normalise per dataset column for colour scale
    pivot_norm = pivot.apply(lambda col: (col - col.min()) / (col.max() - col.min() + 1e-9))

    fig, ax = plt.subplots(figsize=figsize)
    cmap = "RdYlGn_r" if metric != "R2" else "RdYlGn"
    sns.heatmap(
        pivot_norm,
        annot=pivot.round(3),
        fmt="",
        cmap=cmap,
        ax=ax,
        linewidths=0.5,
        cbar_kws={"label": f"Normalised {metric}"},
    )
    ax.set_title(f"{metric} Heat-Map (normalised per dataset)", fontsize=13, pad=10)
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Method")
    plt.tight_layout()
    return fig


def plot_rank_summary(
    rank_df: pd.DataFrame,
    metric: str = "RMSE",
    figsize: tuple = (10, 5),
) -> plt.Figure:
    """Horizontal bar chart of overall method rankings."""
    col = [c for c in rank_df.columns if c not in ("method", "rank")][0]
    colors = [
        mcolors.to_rgba("gold")   if r == 1 else
        mcolors.to_rgba("silver") if r == 2 else
        mcolors.to_rgba("peru")   if r == 3 else
        mcolors.to_rgba("steelblue")
        for r in rank_df["rank"]
    ]

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.barh(rank_df["method"], rank_df[col], color=colors, edgecolor="white")
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)
    ax.invert_yaxis()
    ax.set_title(f"Overall Method Ranking by Mean {metric}", fontsize=13, pad=10)
    ax.set_xlabel(f"Mean {metric} (all datasets & parameters)")
    plt.tight_layout()
    return fig


def plot_parameter_comparison(
    comparison_df: pd.DataFrame,
    dataset_name: str,
    metric: str = "RMSE",
    figsize: tuple = (13, 5),
) -> plt.Figure:
    """Bar chart: methods × parameters for one dataset."""
    subset = comparison_df[comparison_df["dataset"] == dataset_name]
    pivot = subset.pivot_table(index="parameter", columns="method", values=metric, aggfunc="mean")

    fig, ax = plt.subplots(figsize=figsize)
    pivot.plot(kind="bar", ax=ax, colormap=_PALETTE, edgecolor="white", width=0.75)
    ax.set_title(
        f"{dataset_name.capitalize()} – {metric} per Parameter and Method", fontsize=13, pad=10
    )
    ax.set_xlabel("Parameter")
    ax.set_ylabel(metric)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    ax.legend(title="Method", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    return fig
