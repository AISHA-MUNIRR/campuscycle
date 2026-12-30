# CampusCycle — Data Dictionary & Phase 1 Cleaning Summary

Document: `01_data_dictionary.md`
Source Phase: Phase 1 (Data Cleaning & Integrity)
Dataset File: `dataset/cleaned_train.csv`
Repository: `aisha-munirr/campuscycle`

## CampusCycle Project Overview
CampusCycle is a bike-sharing demand analytics project containing data cleaning, exploratory data analysis (EDA), and machine learning demand forecasting (Phases 1–3), designed to support a FastAPI backend, frontend dashboard, and RAG assistant. The core ML task predicts total hourly bike rentals (`count`) using calendar and weather features only.

## Dataset Size and Audit Results
The CampusCycle dataset (`cleaned_train.csv`) contains **10,886 hourly bike-sharing records** spanning 2011 and 2012, with **zero missing values** across all columns. During Phase 1 auditing, two sensor/recording quirks were identified and documented:
- **Zero windspeed entries:** `1,313` rows have `windspeed = 0`.
- **Zero humidity entries:** `22` rows have `humidity = 0`.
- **Season encoding quirk:** Unlike typical Northern Hemisphere calendars, the dataset labels **January–March as `Spring`** and **October–December as `Winter`**.

## Target Leakage and Excluded Columns
Four columns from the original raw dataset are strictly excluded from the CampusCycle modeling feature set:
- **`casual`** (excluded — target leakage): Counts non-registered riders. Because `casual + registered = count`, keeping `casual` would leak the exact answer during training and is unavailable at prediction time.
- **`registered`** (excluded — target leakage): Counts registered member riders. Excluded for the same leakage reason as `casual`.
- **`atemp`** (excluded — multicollinearity): "Feels-like" temperature is redundant with `temp` (Pearson correlation **`r = 0.985`**).
- **`datetime`** (excluded from model inputs): Raw timestamp string is retained in DataFrames for chronological splitting, diagnostics, and charting (`test_predictions.csv`), while parsed calendar features replace it in `X`.

## Target Variable
- **`count`**: Total number of hourly bike rentals (equals `casual + registered`). Non-negative integer. Across all 10,886 records, `count` is heavily right-skewed with a **skewness of 1.24**.

## Modeling Feature Dictionary (12 Features)
The CampusCycle ML models use exactly **12 input features**: `season`, `holiday`, `workingday`, `weather`, `temp`, `humidity`, `windspeed`, `hour`, `day`, `weekday`, `month`, and `year`.

- **`season`**: Encoded season category. Note the dataset quirk: `Spring` covers Jan–Mar and `Winter` covers Oct–Dec.
- **`holiday`**: Binary indicator for whether the day is a holiday (`1` = holiday, `0` = not a holiday).
- **`workingday`**: Binary indicator for whether the day is neither a weekend nor a holiday (`1` = working day, `0` = weekend or holiday).
- **`weather`**: Discrete weather category observed during the hour. In the test-set diagnostics, the observed codes are:
  - `weather = 1`: Clear / Partly Cloudy
  - `weather = 2`: Mist / Cloudy
  - `weather = 3`: Light Snow / Rain
- **`temp`**: Air temperature measurement (used instead of `atemp` to avoid `r = 0.985` multicollinearity).
- **`humidity`**: Relative humidity measurement. Contains `22` rows recorded as `0`.
- **`windspeed`**: Wind speed measurement. Contains `1,313` rows recorded as `0`.
- **`hour`**: Hour of the day (`0`–`23`), extracted from `datetime`. This is the single strongest predictor of bike-share demand.
- **`day`**: Day of the month, extracted from `datetime`.
- **`weekday`**: Day of the week, extracted from `datetime`.
- **`month`**: Month of the year (`1`–`12`), extracted from `datetime`.
- **`year`**: Calendar year (`2011` or `2012`), extracted from `datetime`. Note that the chronological test set falls entirely inside `2012`.
