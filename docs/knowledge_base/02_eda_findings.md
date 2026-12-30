# CampusCycle — Phase 2 Exploratory Data Analysis (EDA) Findings

Document: `02_eda_findings.md`
Source Phase: Phase 2 (`notebooks/02_eda.ipynb`)
Visual Artifacts: `docs/charts/01_*.png` through `docs/charts/10_*.png`

## Target Distribution and Skewness
In CampusCycle EDA (Chart 1), hourly bike rental demand (`count`) is heavily right-skewed with a **skewness of 1.24**. Most hours have moderate or low rental volume, while peak commute and fair-weather hours create a long upper tail. This skew motivated evaluating a `log1p(count)` target transformation in Phase 3 modeling to align training more closely with relative error (**RMSLE**).

## Year-over-Year Demand Growth (2011 vs. 2012)
System usage in CampusCycle grew substantially between 2011 and 2012:
- **2011 average hourly rentals:** `144.2` rentals per hour.
- **2012 average hourly rentals:** `238.6` rentals per hour.
- **Growth rate:** Roughly **~65% increase** year-over-year.

This upward growth trend has two major modeling consequences in Phase 3:
1. A Mean Baseline trained on 2011 through mid-2012 sits well below late-2012 demand, resulting in a negative test **R² (`-0.1558`)**.
2. Tree-based models cannot extrapolate ongoing growth beyond their training dates, contributing to a mild positive underprediction bias (**`+26.61` rentals**) on the unseen late-2012 test period.

## Working Days vs. Weekends and Holidays
CampusCycle EDA revealed two sharply different hourly demand profiles depending on `workingday`:
- **Working days (`workingday = 1`):** Dominated by registered commuters, who account for **87.0%** of rentals (casual riders make up **13.0%**). Hourly demand exhibits sharp commute peaks, with the highest working-day average at **`17:00` (`529.2` average hourly rentals)**.
- **Weekends and holidays (`workingday = 0`):** Demand shifts away from commute spikes toward midday leisure riding. The peak average occurs at **`13:00` (`387.8` average hourly rentals)**, and the casual rider share rises sharply from **13.0% to 31.5%**.

Because `hour` behaves completely differently on working days versus weekends/holidays, non-linear interaction models (trees and boosted ensembles) strongly outperform straight-line Linear Regression.

## Scope Reminder for Live Data Questions
These EDA summaries capture verified findings from Phases 1–2 (`notebooks/02_eda.ipynb`). They do **not** replace live numerical aggregations over all 10,886 rows in `dataset/cleaned_train.csv` (such as arbitrary filtered averages by a specific week or temperature range) or live hourly demand predictions (which should call the trained model `backend/models/best_model_gb_log1p.joblib`).
