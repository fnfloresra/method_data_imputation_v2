"""
main.py
-------
End-to-end script that:
1. Generates five synthetic water-quality datasets
2. Applies all implemented imputation methods
3. Evaluates each method using RMSE, MAE, MAPE and R²
4. Saves result tables to data/results/
5. Saves summary plots to data/figures/

Run
---
    python main.py

Optional flags
--------------
    --seed      INT   Random seed (default: 42)
    --samples   INT   Number of time-steps per dataset (default: 2016)
    --outdir    PATH  Output directory (default: data)
    --no-plots        Skip figure generation
"""

import argparse
import os
import sys
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

# Ensure the project root is on sys.path so ``src`` is importable
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.data_generation import generate_all_datasets, summarize_missing
from src.evaluation import compare_methods, rank_methods, best_method_per_dataset
from src.imputation_methods import get_all_methods
from src.visualization import (
    plot_missing_heatmap,
    plot_metric_comparison,
    plot_heatmap_scores,
    plot_rank_summary,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _makedirs(*paths: str) -> None:
    for p in paths:
        os.makedirs(p, exist_ok=True)


def _save_fig(fig, path: str) -> None:
    fig.savefig(path, bbox_inches="tight")
    fig.clf()
    import matplotlib.pyplot as plt
    plt.close("all")
    print(f"  [figure] {path}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(
    seed: int = 42,
    n_samples: int = 2016,
    outdir: str = "data",
    generate_plots: bool = True,
) -> pd.DataFrame:
    """Execute the full imputation benchmark and return the comparison table."""

    results_dir = os.path.join(outdir, "results")
    figures_dir = os.path.join(outdir, "figures")
    _makedirs(results_dir, figures_dir)

    # ------------------------------------------------------------------
    # 1. Generate datasets
    # ------------------------------------------------------------------
    print("\n=== Step 1: Generating datasets ===")
    complete, incomplete = generate_all_datasets(seed=seed, n_samples=n_samples)

    # Save raw datasets
    for name, df in complete.items():
        df.to_csv(os.path.join(results_dir, f"{name}_complete.csv"))
    for name, df in incomplete.items():
        df.to_csv(os.path.join(results_dir, f"{name}_incomplete.csv"))

    missing_summary = summarize_missing(incomplete)
    missing_summary.to_csv(os.path.join(results_dir, "missing_summary.csv"), index=False)
    print(missing_summary.to_string(index=False))

    # ------------------------------------------------------------------
    # 2. Evaluate all methods on all datasets
    # ------------------------------------------------------------------
    print("\n=== Step 2: Evaluating imputation methods ===")
    methods = get_all_methods()
    comparison = compare_methods(complete, incomplete, methods=methods)
    comparison.to_csv(os.path.join(results_dir, "comparison.csv"), index=False)
    print(f"  Evaluated {len(methods)} methods × {len(complete)} datasets "
          f"× {comparison['parameter'].nunique()} parameters.")

    # ------------------------------------------------------------------
    # 3. Summarise and rank
    # ------------------------------------------------------------------
    print("\n=== Step 3: Ranking methods ===")
    for metric in ("RMSE", "MAE", "R2"):
        rank_df = rank_methods(comparison, metric=metric)
        rank_df.to_csv(os.path.join(results_dir, f"ranking_{metric}.csv"), index=False)
        print(f"\n  --- Ranking by {metric} ---")
        print(rank_df.to_string(index=False))

    best = best_method_per_dataset(comparison, metric="RMSE")
    best.to_csv(os.path.join(results_dir, "best_per_dataset.csv"), index=False)
    print("\n  --- Best method per dataset (RMSE) ---")
    print(best.to_string(index=False))

    # ------------------------------------------------------------------
    # 4. Generate figures
    # ------------------------------------------------------------------
    if generate_plots:
        print("\n=== Step 4: Generating figures ===")
        import matplotlib
        matplotlib.use("Agg")

        fig = plot_missing_heatmap(incomplete)
        _save_fig(fig, os.path.join(figures_dir, "missing_heatmap.png"))

        for metric in ("RMSE", "MAE", "R2"):
            fig = plot_metric_comparison(comparison, metric=metric)
            _save_fig(fig, os.path.join(figures_dir, f"metric_comparison_{metric}.png"))

            fig = plot_heatmap_scores(comparison, metric=metric)
            _save_fig(fig, os.path.join(figures_dir, f"heatmap_scores_{metric}.png"))

            rank_df = rank_methods(comparison, metric=metric)
            fig = plot_rank_summary(rank_df, metric=metric)
            _save_fig(fig, os.path.join(figures_dir, f"rank_summary_{metric}.png"))

    print("\n=== Done ===")
    print(f"Results saved to: {os.path.abspath(results_dir)}")
    if generate_plots:
        print(f"Figures saved to:  {os.path.abspath(figures_dir)}")

    return comparison


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Water quality data imputation benchmark"
    )
    parser.add_argument("--seed",     type=int,  default=42,    help="Random seed")
    parser.add_argument("--samples",  type=int,  default=2016,  help="Timesteps per dataset")
    parser.add_argument("--outdir",   type=str,  default="data", help="Output directory")
    parser.add_argument("--no-plots", action="store_true",       help="Skip figure generation")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run(
        seed=args.seed,
        n_samples=args.samples,
        outdir=os.path.join(_ROOT, args.outdir),
        generate_plots=not args.no_plots,
    )
