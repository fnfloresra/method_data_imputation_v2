# method_data_imputation_v2

**Guideline for Best Data Imputation Methods Applied to Multivariate Water-Quality Time-Series**

---

## Overview

This project benchmarks nine data imputation strategies on five synthetic multivariate time-series datasets that model typical water-quality monitoring environments.  
The goal is to identify which imputation method best preserves the underlying signal for downstream **prediction** and **anomaly detection** tasks.

---

## Datasets

Five datasets are generated, each representing a distinct aquatic environment sampled hourly over 12 weeks / 84 days (2,016 time steps):

| # | Dataset | Description | Missing rate |
|---|---------|-------------|-------------|
| 1 | **River** | Fast-varying, diurnal pattern | 10 % |
| 2 | **Lake** | Slow-varying, thermal stratification | 8 % |
| 3 | **Groundwater** | Stable with slow drift | 6 % |
| 4 | **Coastal** | Tidal + diurnal cycles | 12 % |
| 5 | **Wastewater** | High variability, treatment cycles | 15 % |

### Water-quality parameters

`temperature` · `pH` · `dissolved_oxygen` · `conductivity` · `turbidity` · `nitrate` · `phosphate`

### Missingness mechanisms

Missing values are introduced via three realistic mechanisms (mixed by default):

- **MCAR** – Missing Completely At Random  
- **MAR**  – Missing At Random (probability depends on temperature)  
- **MNAR** – Missing Not At Random (extreme values more likely to be absent)

---

## Imputation Methods

| Method | Strategy |
|--------|----------|
| **Mean** | Replace NaN with column mean |
| **Median** | Replace NaN with column median |
| **Forward Fill** | Propagate last valid observation (LOCF) |
| **Backward Fill** | Use next valid observation (NOCB) |
| **Linear Interpolation** | Piecewise-linear fill |
| **Spline Interpolation** | Cubic-spline fill |
| **KNN** | k-Nearest Neighbours in feature space |
| **MICE** | Multiple Imputation by Chained Equations |
| **Seasonal Decomposition** | Fill via estimated trend + seasonal components |

---

## Evaluation Metrics

Each method is evaluated **only on the positions that were originally missing** (compared to ground truth):

- **RMSE** – Root Mean Squared Error  
- **MAE**  – Mean Absolute Error  
- **MAPE** – Mean Absolute Percentage Error  
- **R²**   – Coefficient of Determination  

---

## Project Structure

```
method_data_imputation_v2/
├── main.py                  # End-to-end benchmark script
├── requirements.txt
├── src/
│   ├── data_generation.py   # Synthetic dataset generation
│   ├── imputation_methods.py# All imputation strategies
│   ├── evaluation.py        # Metrics & ranking utilities
│   └── visualization.py     # Plotting helpers
└── tests/
    ├── test_data_generation.py
    ├── test_imputation_methods.py
    └── test_evaluation.py
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the benchmark

```bash
python main.py
```

This will:
1. Generate the five datasets (complete + with missing values)
2. Apply all nine imputation methods
3. Compute RMSE / MAE / MAPE / R² on every dataset × parameter × method combination
4. Save ranked result tables to `data/results/`
5. Save comparison figures to `data/figures/`

Optional flags:

```bash
python main.py --seed 123 --samples 4032 --outdir output --no-plots
```

### 3. Run tests

```bash
pytest tests/ -v
```

---

## Key Findings

Results from the default run (seed=42, 2,016 samples):

| Rank | Method | Mean RMSE | Mean R² |
|------|--------|-----------|---------|
| 1 | **MICE** | 15.38 | 0.39 |
| 2 | **Linear Interpolation** | 15.69 | 0.22 |
| 3 | Spline Interpolation | 19.43 | 0.06 |
| 4 | KNN | 19.98 | 0.25 |
| 5 | Forward Fill | 29.54 | –0.09 |
| 6 | Backward Fill | 29.61 | –0.11 |
| 7 | Seasonal Decomposition | 35.94 | 0.37 |
| 8 | Mean | 40.27 | –0.00 |
| 9 | Median | 40.28 | –0.01 |

**Best method per dataset (RMSE):**

| Dataset | Best Method |
|---------|-------------|
| River | Seasonal Decomposition |
| Lake | MICE |
| Groundwater | MICE |
| Coastal | MICE |
| Wastewater | Seasonal Decomposition |

### Recommendations

- **MICE** is the most robust overall choice and performs best on 3 of 5 datasets.  
  It exploits cross-variable correlations and handles all three missingness mechanisms well.
- **Linear Interpolation** is a strong, lightweight alternative when computational cost matters.
- **Seasonal Decomposition** excels where a strong periodic pattern dominates (river, wastewater).
- **Mean / Median** imputation should be avoided for time-series data as it destroys temporal structure.
- **Forward / Backward Fill** are adequate only for very short gaps (≤ 2–3 time steps).

---

## Extending the Project

- **Real datasets**: Replace `generate_all_datasets()` with loaders for your actual CSV files.
- **Additional methods**: Subclass `ImputationMethod` in `src/imputation_methods.py` and add to `get_all_methods()`.
- **Custom metrics**: Add functions to `src/evaluation.py` following the same `(true, pred) → float` signature.

