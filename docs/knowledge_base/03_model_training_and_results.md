# CampusCycle — Phase 3 Model Training, Tuning & Comparison

Document: `03_model_training_and_results.md`
Source Phase: Phase 3 (`notebooks/03_modeling.ipynb`)
Artifacts: `backend/models/best_model_gb_log1p.joblib`, `backend/models/model_comparison_results.csv`, `backend/models/test_predictions.csv`, `docs/charts/12_model_comparison.png`

## Chronological Train/Test Split Strategy
To prevent look-ahead leakage and test real forecasting performance on unseen future hours, CampusCycle uses a strict **chronological 80/20 split** with no random shuffling:
- **Training set:** `8,708` rows × `12` features, covering **`2011-01-01 00:00:00` to `2012-08-05 04:00:00`**.
- **Test set:** `2,178` rows × `12` features, covering **`2012-08-05 05:00:00` to `2012-12-19 23:00:00`** (roughly 4.5 months of strictly future hours).

Notice there is a clean one-hour boundary between training (`04:00:00`) and testing (`05:00:00`) on August 5, 2012.

## Evaluation Metrics and Prediction Guards
All CampusCycle models are evaluated on four metrics on the original rental count scale:
- **MAE (Mean Absolute Error):** Average miss in bike rentals (lower is better).
- **RMSE (Root Mean Squared Error):** Average miss giving heavier weight to large errors (lower is better).
- **RMSLE (Root Mean Squared Logarithmic Error):** Official Kaggle metric for this dataset; measures *relative* errors (lower is better).
- **R² (Coefficient of Determination):** Share of variance explained compared to predicting the test set's average (`1.0` is perfect).

Guardrails applied to every model before scoring:
- Any negative prediction is clipped to `0` (`np.clip(raw_preds, 0, None)`), since rentals cannot be negative. In practice, **all 10 evaluated models produced `0` negative predictions** on the test set.
- Models trained on `np.log1p(count)` clip raw log-scale predictions at an upper bound of `10` before inverting with `np.expm1` to prevent extreme extrapolation.

## Complete 10-Model Benchmark Results (Test Set)
Results on the 2,178 unseen future test hours (`2012-08-05 05:00` to `2012-12-19 23:00`), ranked by **RMSLE** (lower is better):

| Rank | Model | Target Scale | MAE | RMSE | RMSLE | R² |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | **Gradient Boosting (tuned, log1p)** | `log1p(count)` | **41.56** | **64.54** | **0.3123** | **0.9120** |
| 2 | Random Forest (`n_estimators=200`) | raw `count` | 46.19 | 71.80 | 0.3360 | 0.8911 |
| 3 | Random Forest (tuned) | raw `count` | 46.98 | 73.26 | 0.3369 | 0.8866 |
| 4 | Random Forest (`log1p`, `n_estimators=200`) | `log1p(count)` | 54.88 | 86.88 | 0.3731 | 0.8406 |
| 5 | Gradient Boosting (`log1p`, default) | `log1p(count)` | 71.80 | 112.98 | 0.4041 | 0.7304 |
| 6 | Decision Tree (default) | raw `count` | 60.02 | 95.95 | 0.5240 | 0.8056 |
| 7 | Gradient Boosting (default) | raw `count` | 71.85 | 105.97 | 0.6104 | 0.7628 |
| 8 | Linear Regression (`log1p`) | `log1p(count)` | 143.86 | 204.09 | 1.0042 | 0.1203 |
| 9 | Linear Regression | raw `count` | 141.76 | 183.72 | 1.2481 | 0.2871 |
| 10 | Mean Baseline (`DummyRegressor`, mean) | raw `count` | 176.58 | 233.93 | 1.3721 | -0.1558 |

## Winning Model Summary: Gradient Boosting (tuned, log1p)
The winning CampusCycle model is **`Gradient Boosting (tuned, log1p)`**, saved to `backend/models/best_model_gb_log1p.joblib`. It ranked #1 across every metric:
- **RMSLE:** `0.3123` (down from `0.3360` on default Random Forest and `0.4041` on default `log1p` Gradient Boosting)
- **MAE:** `41.56` rentals (~`10.0%` lower than default Random Forest at `46.19`; ~`42.1%` lower than untuned `log1p` Gradient Boosting at `71.80`; ~`70.7%` lower than Linear Regression at `141.76`; ~`76.5%` lower than Mean Baseline at `176.58`)
- **RMSE:** `64.54` rentals (~`10.1%` lower than default Random Forest at `71.80`)
- **R²:** `0.9120` (explains **91.2%** of variance on unseen future 2012 hours)

## Hyperparameter Tuning Details (TimeSeriesSplit)
Tuning used `RandomizedSearchCV` (`n_iter=8`, `random_state=42`) with `TimeSeriesSplit(n_splits=3)` strictly on the training set so the test set was never peeked at:
- **Gradient Boosting (tuned, log1p):** Trained on `np.log1p(count)` using `neg_mean_squared_error` (since MSE in log space equals MSLE).
  - Search space: `n_estimators` `[150, 250, 350]`, `learning_rate` `[0.05, 0.08, 0.1]`, `max_depth` `[4, 5, 6, 8]`, `min_samples_leaf` `[2, 5, 10]`, `subsample` `[0.8, 1.0]`.
  - Best parameters: `n_estimators=250`, `max_depth=5`, `learning_rate=0.1`, `min_samples_leaf=10`, `subsample=1.0`.
  - Best CV RMSLE: **`0.4503`**.
- **Random Forest (tuned):** Trained on raw `count` using a custom negative RMSLE scorer.
  - Search space: `n_estimators` `[150, 250]`, `max_depth` `[15, 20, None]`, `min_samples_leaf` `[1, 2, 4]`, `max_features` `[0.7, 1.0]`.
  - Best parameters: `n_estimators=250`, `max_depth=20`, `min_samples_leaf=2`, `max_features=1.0`.
  - Best CV RMSLE: **`0.476`**.

## Key Modeling Insights and Trade-offs
- **Why Mean Baseline scored negative R² (`-0.1558`):** Demand grew sharply from 2011 to 2012, so always predicting the training mean underperforms knowing the test period's own average.
- **Why Linear Regression underperformed (`R² = 0.2871`, `MAE = 141.76`):** Although it beat the Mean Baseline (~`19.7%` lower MAE, ~`21.5%` lower RMSE), straight lines cannot capture sharp commute spikes or non-linear interactions like `hour × workingday`.
- **Why default Random Forest crushed Linear Regression (`MAE = 46.19`, `R² = 0.8911`):** Averaging 200 trees captured non-linear patterns and beat a single Decision Tree (`MAE = 60.02`, `RMSLE = 0.5240`) by stabilizing variance.
- **Why `log1p` helped Gradient Boosting and Linear Regression, yet hurt Random Forest:**
  - `Gradient Boosting (log1p)` cut RMSLE by ~`33.8%` (`0.6104` to `0.4041`) even before tuning.
  - `Linear Regression (log1p)` cut RMSLE (`1.2481` to `1.0042`), though `expm1` magnified high-demand errors, worsening RMSE (`183.72` to `204.09`) and R² (`0.2871` to `0.1203`).
  - `Random Forest (log1p)` performed worse across every metric (`RMSLE 0.3360` to `0.3731`, `MAE 46.19` to `54.88`, `R² 0.8911` to `0.8406`) because averaging tree predictions in log space and transforming back with `expm1` behaves like a geometric mean rather than an arithmetic mean, pulling high-demand peaks downward.
- **Why deeper trees transformed Gradient Boosting:** Default scikit-learn `GradientBoostingRegressor` uses 100 shallow trees (`max_depth=3`), too shallow for multi-way interactions (`hour × workingday × weather × year`). Allowing `max_depth=5`, `n_estimators=250`, and `min_samples_leaf=10` unlocked strong performance without overfitting.
- **Why CV RMSLE (`0.4503`–`0.476`) looks worse than Test RMSLE (`0.3123`–`0.3369`):** Early `TimeSeriesSplit` folds train on much less historical data (only early 2011) before forecasting busier later months, whereas the final models train on all `8,708` rows.
- **Why tuned Random Forest (`0.3369`) matched default Random Forest (`0.3360`):** Light regularization (`min_samples_leaf=2`, `max_depth=20`) slightly trimmed peak flexibility, indicating Random Forest was already near its ceiling.

## Inference Requirement for the Saved Model
`backend/models/best_model_gb_log1p.joblib` expects a DataFrame containing the 12 features in order: `season`, `holiday`, `workingday`, `weather`, `temp`, `humidity`, `windspeed`, `hour`, `day`, `weekday`, `month`, `year`. Because it predicts **`log1p(count)`**, raw output must be transformed back to rental counts using `np.clip(np.expm1(np.clip(log_pred, None, 10)), 0, None)`.
