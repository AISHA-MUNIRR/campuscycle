import re
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ---------- Paths and data ----------
ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

DATA_PATH = ROOT / "dataset" / "cleaned_train.csv"
MODEL_PATH = ROOT / "backend" / "models" / "best_model_gb_log1p.joblib"

df = pd.read_csv(DATA_PATH, parse_dates=["datetime"])

FEATURES = ["season", "holiday", "workingday", "weather", "temp", "humidity",
            "windspeed", "hour", "day", "weekday", "month", "year"]

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    model = None
    print("Model not loaded:", e)

# ---------- App ----------
app = FastAPI(title="CampusCycle API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/summary")
def summary():
    hourly = df.groupby("hour")["count"].mean()
    return {
        "total_rentals": int(df["count"].sum()),
        "avg_per_hour": round(float(df["count"].mean()), 1),
        "peak_hour": int(hourly.idxmax()),
        "date_start": str(df["datetime"].min().date()),
        "date_end": str(df["datetime"].max().date()),
    }


# ---------- Filters, data and charts ----------
def apply_filters(start=None, end=None, season=None, weather=None, workingday=None):
    d = df
    if start:
        d = d[d["datetime"] >= pd.to_datetime(start)]
    if end:
        d = d[d["datetime"] < pd.to_datetime(end) + pd.Timedelta(days=1)]
    if season is not None:
        d = d[d["season"] == season]
    if weather is not None:
        d = d[d["weather"] == weather]
    if workingday is not None:
        d = d[d["workingday"] == workingday]
    return d


@app.get("/data")
def get_data(start: str | None = None, end: str | None = None,
             season: int | None = None, weather: int | None = None,
             workingday: int | None = None, limit: int = 100, offset: int = 0):
    d = apply_filters(start, end, season, weather, workingday)
    page = d.iloc[offset:offset + limit].copy()
    page["datetime"] = page["datetime"].astype(str)
    return {"total": len(d), "rows": page.to_dict("records")}


@app.get("/charts/hourly")
def chart_hourly(start: str | None = None, end: str | None = None,
                 season: int | None = None, weather: int | None = None,
                 workingday: int | None = None):
    d = apply_filters(start, end, season, weather, workingday)
    g = d.groupby("hour")["count"].mean().round(1)
    return [{"hour": int(h), "avg_rentals": float(v)} for h, v in g.items()]


@app.get("/charts/monthly")
def chart_monthly(start: str | None = None, end: str | None = None,
                  season: int | None = None, weather: int | None = None,
                  workingday: int | None = None):
    d = apply_filters(start, end, season, weather, workingday)
    g = d.groupby(["year", "month"])["count"].mean().round(1)
    return [{"month": f"{y}-{m:02d}", "avg_rentals": float(v)} for (y, m), v in g.items()]


@app.get("/charts/heatmap")
def chart_heatmap(start: str | None = None, end: str | None = None,
                  season: int | None = None, weather: int | None = None,
                  workingday: int | None = None):
    d = apply_filters(start, end, season, weather, workingday)
    g = d.groupby(["hour", "weekday"])["count"].mean().round(1)
    return [{"hour": int(h), "weekday": int(w), "avg_rentals": float(v)} for (h, w), v in g.items()]


# ---------- Prediction ----------
class PredictRequest(BaseModel):
    when: datetime
    temp: float = Field(ge=-10, le=45)
    humidity: float = Field(ge=0, le=100)
    windspeed: float = Field(ge=0, le=70)
    weather: int = Field(ge=1, le=3)
    holiday: int = Field(default=0, ge=0, le=1)


@app.post("/predict")
def predict(req: PredictRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    t = req.when
    weekday = t.weekday()
    row = {
        "season": (t.month - 1) // 3 + 1,
        "holiday": req.holiday,
        "workingday": int(weekday < 5 and req.holiday == 0),
        "weather": req.weather,
        "temp": req.temp,
        "humidity": req.humidity,
        "windspeed": req.windspeed,
        "hour": t.hour,
        "day": t.day,
        "weekday": weekday,
        "month": t.month,
        "year": 2012,
    }
    X = pd.DataFrame([row])[FEATURES]
    pred = float(np.clip(np.expm1(model.predict(X)[0]), 0, None))
    return {
        "predicted_rentals": round(pred),
        "inputs_used": row,
        "note": "Model estimate based on 2011-2012 data, not a live forecast.",
    }


# ---------- Chat: analytics tool first, RAG for knowledge ----------
WEEKDAYS = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
            "friday": 4, "saturday": 5, "sunday": 6}
MONTHS = {"january": 1, "february": 2, "march": 3, "april": 4, "may": 5,
          "june": 6, "july": 7, "august": 8, "september": 9,
          "october": 10, "november": 11, "december": 12}


class ChatRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def analytics_answer(q: str):
    """Exact dataset numbers come from pandas, never from the LLM."""
    ql = q.lower()
    asks_number = any(w in ql for w in
                      ["average", "avg", "mean", "total", "sum", "how many", "exact"])
    if not asks_number:
        return None
    d, parts = df, []
    for name, n in WEEKDAYS.items():
        if re.search(rf"\b{name}s?\b", ql):
            d = d[d["weekday"] == n]
            parts.append(name.capitalize() + "s")
            break
    for name, n in MONTHS.items():
        if re.search(rf"\b{name}\b", ql):
            d = d[d["month"] == n]
            parts.append(name.capitalize())
            break
    m = re.search(r"\b(2011|2012)\b", ql)
    if m:
        d = d[d["year"] == int(m.group(1))]
        parts.append(m.group(1))
    if not parts:
        return None
    if d.empty:
        return "No records in the dataset match that filter."
    is_total = any(w in ql for w in ["total", "sum", "how many"])
    value = d["count"].sum() if is_total else d["count"].mean()
    label = "Total rentals" if is_total else "Average rentals per hour"
    return (f"{label} for {' '.join(parts)}: {value:,.1f} "
            f"(calculated from {len(d):,} hourly records in the dataset).")


@app.post("/chat")
def chat(req: ChatRequest):
    exact = analytics_answer(req.question)
    if exact:
        return {"answer": exact, "route": "analytics",
                "sources": [{"source": "dataset/cleaned_train.csv",
                             "section": "live pandas calculation"}]}
    try:
        from rag.rag_service import ask
        out = ask(req.question)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Assistant unavailable: {e}")
    return {"answer": out["answer"], "sources": out["sources"], "route": "rag"}