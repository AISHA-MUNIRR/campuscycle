from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["season", "holiday", "workingday", "weather", "temp", "humidity",
            "windspeed", "hour", "day", "weekday", "month", "year"]

df = pd.read_csv(ROOT / "dataset" / "cleaned_train.csv", parse_dates=["datetime"])
df = df.sort_values("datetime").reset_index(drop=True)

split = int(len(df) * 0.8)
train, test = df.iloc[:split], df.iloc[split:]

model = GradientBoostingRegressor(
    n_estimators=250, max_depth=5, learning_rate=0.1,
    min_samples_leaf=10, subsample=1.0, random_state=42,
)
model.fit(train[FEATURES], np.log1p(train["count"]))

preds = np.clip(np.expm1(model.predict(test[FEATURES])), 0, None)
print("Test MAE:", round(mean_absolute_error(test["count"], preds), 2), "(notebook: 41.56)")

out = ROOT / "backend" / "models"
out.mkdir(parents=True, exist_ok=True)
joblib.dump(model, out / "best_model_gb_log1p.joblib")
print("Saved model to", out)