# CampusCycle

Bike-sharing demand analytics dashboard with ML prediction and a RAG assistant.

This repository currently hosts the completed **Data Cleaning, Exploratory Data Analysis (EDA), and Machine Learning** pipeline (Phases 1–3). The FastAPI backend, frontend dashboard, and RAG assistant layers are planned next.

---

## Project Structure

```text
campuscycle/
├── notebooks/
│   ├── 01_data_cleaning.ipynb          # Phase 1: audit, leakage checks & feature prep
│   ├── 02_eda.ipynb                    # Phase 2: exploratory analysis & Charts 01–10
│   └── 03_modeling.ipynb               # Phase 3: baseline-to-tuned ML pipeline & Charts 11–13
├── docs/
│   └── charts/
│       ├── 01_*.png – 10_*.png         # EDA visualizations
│       ├── 11_winning_model_diagnostics.png
│       ├── 12_model_comparison.png
│       └── 13_feature_importance.png
├── backend/
│   └── models/
│       ├── best_model_gb_log1p.joblib  # Saved winning model (log1p target)
│       ├── model_comparison_results.csv
│       └── test_predictions.csv
├── frontend/                           # Planned dashboard UI
└── README.md
```

---

## ML Pipeline Summary (Phases 1–3)

### Phase 1: Data Cleaning & Integrity (`01_data_cleaning.ipynb`)
- Audited all **10,886 hourly records** with **zero missing values**.
- Flagged sensor/recording quirks: **1,313** rows with `windspeed = 0` and **22** rows with `humidity = 0`, plus the dataset's season encoding quirk (`Spring` = Jan–Mar, `Winter` = Oct–Dec).
- Verified target leakage (`casual + registered = count`) and excluded `casual`, `registered`, raw `datetime`, and redundant `atemp` ($r = 0.985$ with `temp`).
- Exported `cleaned_train.csv` with 12 clean modeling features:
  `season`, `holiday`, `workingday`, `weather`, `temp`, `humidity`, `windspeed`, `hour`, `day`, `weekday`, `month`, `year`.

### Phase 2: Exploratory Data Analysis (`02_eda.ipynb`)
- Produced 10 EDA charts examining distributions, temporal demand patterns, weather impacts, and user-type dynamics (saved in `docs/charts/`).
- **Strong year-over-year growth:** Average hourly rentals rose ~65%, from **144.2** (2011) to **238.6** (2012).
- **Distinct commute vs. leisure profiles:**
  - **Working days:** Registered commuters account for **87.0%** of rentals, with a sharp **17:00 peak (529.2 avg)**.
  - **Weekends & holidays:** Demand shifts to midday (**13:00 peak, 387.8 avg**), and the casual rider share rises from **13.0%** to **31.5%**.
- **Target skew:** Hourly `count` is strongly right-skewed (**skewness = 1.24**), motivating experiments with a `log1p` target transform in Phase 3.

### Phase 3: Modeling & Evaluation (`03_modeling.ipynb`)

#### Validation Strategy
Used a **chronological 80/20 split** (no shuffling) so evaluation strictly tests forecasting on unseen future hours:
- **Train:** `8,708` rows (`2011-01-01 00:00:00` → `2012-08-05 04:00:00`)
- **Test:** `2,178` rows (`2012-08-05 05:00:00` → `2012-12-19 23:00:00`)

Hyperparameters were tuned using `RandomizedSearchCV` (`n_iter=8`) with `TimeSeriesSplit(n_splits=3)` on the training set only:
- **Random Forest (tuned):** `n_estimators=250`, `max_depth=20`, `min_samples_leaf=2`, `max_features=1.0` (CV RMSLE: `0.476`)
- **Gradient Boosting (tuned, log1p):** `n_estimators=250`, `max_depth=5`, `learning_rate=0.1`, `min_samples_leaf=10`, `subsample=1.0` (CV RMSLE: `0.4503`)

#### Model Comparison (Unseen Test Set)
All negative predictions were clipped to `0`. Sorted by **RMSLE** (lower is better):

| Model | MAE | RMSE | RMSLE | R² |
| --- | ---: | ---: | ---: | ---: |
| **Gradient Boosting (tuned, log1p)** | **41.56** | **64.54** | **0.3123** | **0.9120** |
| Random Forest | 46.19 | 71.80 | 0.3360 | 0.8911 |
| Random Forest (tuned) | 46.98 | 73.26 | 0.3369 | 0.8866 |
| Random Forest (log1p) | 54.88 | 86.88 | 0.3731 | 0.8406 |
| Gradient Boosting (log1p) | 71.80 | 112.98 | 0.4041 | 0.7304 |
| Decision Tree | 60.02 | 95.95 | 0.5240 | 0.8056 |
| Gradient Boosting | 71.85 | 105.97 | 0.6104 | 0.7628 |
| Linear Regression (log1p) | 143.86 | 204.09 | 1.0042 | 0.1203 |
| Linear Regression | 141.76 | 183.72 | 1.2481 | 0.2871 |
| Mean Baseline (Dummy) | 176.58 | 233.93 | 1.3721 | -0.1558 |

**Key takeaway:** Compared to the Mean Baseline and Linear Regression, the winning **Gradient Boosting (tuned, log1p)** model reduces MAE by **~76.5%** and **~70.7%**, respectively, while explaining **91.2%** of variance on future 2012 hours. Notably, applying `log1p` improved Gradient Boosting and Linear Regression on RMSLE, whereas it degraded Random Forest across all metrics because averaging predictions in log space and transforming back via `expm1` compresses high-demand peaks.

![Model Comparison](docs/charts/12_model_comparison.png)

---

## Winning Model Diagnostics & Error Analysis

- **Median Absolute Error:** `23.20` rentals (`52.0%` of predictions within `±25` rentals; `71.2%` within `±50`)
- **Mean Bias (`actual − predicted`):** `+26.61` rentals (mild underprediction, due to late-2012 growth beyond training dates that tree models cannot extrapolate and the conservative `log1p → expm1` back-transform)
- **Performance by Weather:**
  | Weather | Test Hours | MAE (Rentals) |
  | --- | ---: | ---: |
  | `1` — Clear / Partly Cloudy | 1,334 | 38.7 |
  | `2` — Mist / Cloudy | 692 | 40.1 |
  | `3` — Light Snow / Rain | 152 | 73.2 |
- **Primary Failure Mode:** **4 of the 5 largest errors** occur during `weather = 3` hours—most notably `2012-10-02 18:00` (actual `687`, predicted `215.6`, residual `+471.4`) and `2012-10-02 17:00` (actual `715`, predicted `318.6`, residual `+396.4`), where peak rush-hour demand stayed high despite rain.

![Winning Model Diagnostics](docs/charts/11_winning_model_diagnostics.png)

---

## Feature Importance

Sorted by test-set permutation importance (increase in log-MSE when shuffled):

| Feature | Split Importance (Train) | Permutation Importance (Test Log-MSE) |
| --- | ---: | ---: |
| `hour` | 0.7645 | 3.1905 |
| `workingday` | 0.0481 | 0.1599 |
| `weekday` | 0.0291 | 0.1124 |
| `temp` | 0.0714 | 0.0675 |
| `humidity` | 0.0164 | 0.0183 |
| `weather` | 0.0116 | 0.0156 |
| `windspeed` | 0.0028 | 0.0046 |
| `day` | 0.0031 | 0.0013 |
| `holiday` | 0.0003 | 0.0012 |
| `season` | 0.0032 | 0.0003 |
| `year` | 0.0240 | 0.0000 |
| `month` | 0.0257 | -0.0009 |

- `hour` dominates both metrics (**76.5%** split importance).
- On unseen future dates, calendar features (`workingday`, `weekday`) rank ahead of `temp`, showing that commute vs. leisure timing matters more than weather adjustments.
- `year` shows `0.0000` test permutation importance (despite `0.0240` during training) only because all test rows fall in 2012, leaving no variation to shuffle.

![Feature Importance](docs/charts/13_feature_importance.png)

---

## Using the Saved Model

The exported model in `backend/models/best_model_gb_log1p.joblib` predicts **`log1p(count)`**, so predictions must be converted back with `np.expm1` and clipped:

```python
import joblib
import numpy as np
import pandas as pd

model = joblib.load("backend/models/best_model_gb_log1p.joblib")

sample = pd.DataFrame([{
    "season": 3, "holiday": 0, "workingday": 1, "weather": 1,
    "temp": 25.0, "humidity": 55, "windspeed": 12.0,
    "hour": 17, "day": 10, "weekday": 2, "month": 9, "year": 2012,
}])

log_pred = model.predict(sample)
predicted_rentals = np.clip(np.expm1(np.clip(log_pred, None, 10)), 0, None)
print(f"Predicted hourly rentals: {predicted_rentals[0]:.0f}")
```

---

## Limitations & Planned Next Steps

- **Model improvements:** Cyclical (`sin`/`cos`) encoding for `hour`, lag features where prior-hour demand is available, and separate models for `casual` and `registered` riders.
- **Application layers:**
  - [ ] FastAPI backend serving predictions from `best_model_gb_log1p.joblib`
  - [ ] Interactive analytics dashboard (`frontend/`)
  - [ ] RAG assistant grounded in EDA insights and model diagnostics
