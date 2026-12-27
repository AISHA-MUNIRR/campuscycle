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