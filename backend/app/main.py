from pathlib import Path
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parents[2]
df = pd.read_csv(ROOT / "dataset" / "cleaned_train.csv", parse_dates=["datetime"])

app = FastAPI(title="CampusCycle API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {"status": "ok"}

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