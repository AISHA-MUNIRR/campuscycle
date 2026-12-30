# CampusCycle — Error Analysis, Feature Importance & Limitations

Document: `04_error_analysis_and_feature_importance.md`
Source Phase: Phase 3 Diagnostics (`notebooks/03_modeling.ipynb`)
Model Evaluated: `Gradient Boosting (tuned, log1p)` (`backend/models/best_model_gb_log1p.joblib`)
Visual Artifacts: `docs/charts/11_winning_model_diagnostics.png`, `docs/charts/13_feature_importance.png`

## Winning Model Error Summary (Test Set)
Residuals are defined as **`residual = actual − predicted`** (positive residuals mean underprediction; negative residuals mean overprediction). On the `2,178` unseen future test hours (Aug 5–Dec 19, 2012), `Gradient Boosting (tuned, log1p)` achieved:
- **Mean Bias (`actual − predicted`):** **`+26.61` rentals** (slight underprediction overall).
- **Median Absolute Error:** **`23.20` rentals** (considerably lower than the `41.56` mean MAE, showing that a small number of large misses pull the average error upward).
- **Accuracy within `±25` rentals:** **`52.0%`** of all test hours.
- **Accuracy within `±50` rentals:** **`71.2%`** of all test hours.
- **Diagnostic check window:** Chart 11 includes a contiguous 1-week forecast overlay covering **Aug 5–12, 2012** (first 168 test hours).

## Why the Winning Model Slightly Underpredicts (`+26.61` Bias)
The mild positive bias (`actual > predicted`) in CampusCycle's winning model has two root causes:
1. **No growth extrapolation:** Tree-based models cannot extrapolate ongoing late-2012 demand growth beyond the dates observed in training (`2011-01-01` to `2012-08-05`).
2. **Conservative `log1p → expm1` back-transform:** Transforming predictions back from log space targets the geometric mean/median rather than the arithmetic mean on right-skewed rental counts, pulling high-demand forecasts slightly downward.

## Error Breakdown by Weather Category
Performance of `Gradient Boosting (tuned, log1p)` degrades sharply during rain/snow conditions (`weather = 3`), nearly doubling MAE compared to clear or cloudy hours:
- **`weather = 1` (Clear / Partly Cloudy):** `1,334` test hours, mean absolute error = **`38.7` rentals**.
- **`weather = 2` (Mist / Cloudy):** `692` test hours, mean absolute error = **`40.1` rentals**.
- **`weather = 3` (Light Snow / Rain):** `152` test hours, mean absolute error = **`73.2` rentals**.

## Top 5 Largest Prediction Errors (Main Failure Mode)
All 5 largest errors on the unseen test set are **underpredictions**, and **4 of the 5 occur during `weather = 3` (Light Snow / Rain)**:

| Datetime | Hour | Working Day | Holiday | Weather | Actual Count | Predicted | Residual (`Actual − Pred`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2012-10-02 18:00:00` | 18 | 1 | 0 | 3 | 687 | 215.6 | +471.4 |
| `2012-10-02 17:00:00` | 17 | 1 | 0 | 3 | 715 | 318.6 | +396.4 |
| `2012-10-19 16:00:00` | 16 | 1 | 0 | 3 | 565 | 216.2 | +348.8 |
| `2012-10-11 19:00:00` | 19 | 1 | 0 | 1 | 743 | 397.5 | +345.5 |
| `2012-09-08 15:00:00` | 15 | 0 | 0 | 3 | 512 | 194.6 | +317.4 |

**Why these misses happen:** On `2012-10-02` at `17:00` and `18:00`, actual commuter demand hit `715` and `687` rentals despite a `weather = 3` label—likely brief rain or determined rush-hour commuters. Because rare `weather = 3` + peak rush-hour combinations appear infrequently in the training set, the model sharply downgraded its forecast to `318.6` and `215.6`.

## Feature Importance (Split vs. Test Permutation Importance)
Feature importance for `Gradient Boosting (tuned, log1p)` was measured two ways: built-in **split-based importance** on the training set and **permutation importance** on the test set (`log1p(y_test)`, `neg_mean_squared_error`, `n_repeats=5`, `random_state=42`). Sorted by test permutation importance:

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

## Key Feature Importance Takeaways
- **`hour` dominates completely:** Accounts for **76.5% (`0.7645`)** of training split importance and triggers a **`+3.1905`** log-MSE increase when shuffled on the test set—roughly **20× larger** than the second-ranked permutation feature (`workingday`, `0.1599`).
- **Schedule beats weather on unseen future dates:** In training splits, `temp` ranks #2 (`0.0714`), ahead of `workingday` (`0.0481`) and `weekday` (`0.0291`). On test permutation importance, **`workingday` (`0.1599`)** and **`weekday` (`0.1124`)** flip ahead of **`temp` (`0.0675`)**, showing that knowing commute vs. leisure timing matters more than weather adjustments. `humidity` (`0.0183`) and `weather` (`0.0156`) provide secondary signal, while `windspeed` (`0.0046`), `day`, `holiday`, and `season` contribute minimally.
- **Why `year` has `0.0000` test permutation importance:** `year` mattered during training (`0.0240` split importance) to separate 2011 from 2012. However, **every single row in the chronological test set falls in `2012`**, so shuffling a constant column changes nothing and guarantees a score of `0.0000`.
- **Why `month` has `-0.0009` test permutation importance:** In the narrow Aug–Dec 2012 test window, `month` adds negligible incremental signal once `temp` and `season` are already present.

## Known Limitations and Future Improvements
- **Tree extrapolation limit:** Gradient Boosting cannot extrapolate year-over-year demand growth beyond `2012-08-05`.
- **Rain/snow sensitivity:** `weather = 3` hours show nearly double the MAE (`73.2` vs. `38.7` in clear weather).
- **Planned ML improvements:**
  - Cyclical (`sin`/`cos`) encoding for `hour` (so `23:00` sits close to `00:00`).
  - Lag features (such as prior-hour demand) when available at prediction time.
  - Separate models trained individually for `casual` and `registered` riders.
