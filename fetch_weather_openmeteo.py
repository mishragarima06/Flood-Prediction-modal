"""
Step 1 — Fetch real weather data (temperature, rainfall, soil moisture)
         for every CWC station from Open-Meteo Historical API.

No API key needed. Free. Backed by ERA5 reanalysis.

Run: py fetch_weather_openmeteo.py

Output: data/raw/weather/station_weather.csv
"""

import time
from pathlib import Path

import pandas as pd
import requests

# ── Config ─────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parent
CWC_DIR   = ROOT / "data" / "raw" / "cwc"
OUT_DIR   = ROOT / "data" / "raw" / "weather"
OUT_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2021-06-01"
END_DATE   = "2025-09-30"

API_URL = "https://archive-api.open-meteo.com/v1/archive"

# ── Load unique station locations ──────────────────────────────────────────
print("Loading CWC station coordinates...")
frames = []
for f in sorted(CWC_DIR.glob("rwl_tel*_2021_2025.csv")):
    try:
        df = pd.read_csv(f, usecols=["Station", "Latitude", "Longitude"],
                         low_memory=False)
        frames.append(df.drop_duplicates("Station"))
    except Exception as e:
        print(f"  Skip {f.name}: {e}")

stations = pd.concat(frames).drop_duplicates("Station")
stations["Latitude"]  = pd.to_numeric(stations["Latitude"],  errors="coerce")
stations["Longitude"] = pd.to_numeric(stations["Longitude"], errors="coerce")
stations = stations.dropna(subset=["Latitude", "Longitude"]).reset_index(drop=True)

# Round to 0.25° grid (ERA5 resolution ~28 km) to avoid duplicate API calls
stations["lat_grid"] = (stations["Latitude"]  / 0.25).round() * 0.25
stations["lon_grid"] = (stations["Longitude"] / 0.25).round() * 0.25
grid_points = stations.drop_duplicates(["lat_grid", "lon_grid"]).reset_index(drop=True)

print(f"Unique stations   : {len(stations)}")
print(f"Unique grid points: {len(grid_points)}  (0.25° grid)")
print(f"Fetching {START_DATE} → {END_DATE}\n")

all_records = []

for i, row in grid_points.iterrows():
    lat = row["lat_grid"]
    lon = row["lon_grid"]

    params = {
        "latitude":  lat,
        "longitude": lon,
        "start_date": START_DATE,
        "end_date":   END_DATE,
        "hourly": "precipitation,temperature_2m,soil_moisture_0_to_7cm",
        "timezone": "Asia/Kolkata",
    }

    try:
        resp = requests.get(API_URL, params=params, timeout=90)
        resp.raise_for_status()
        data = resp.json()["hourly"]

        df_w = pd.DataFrame({
            "lat_grid":      lat,
            "lon_grid":      lon,
            "timestamp":     pd.to_datetime(data["time"]),
            "rainfall_mm":   data["precipitation"],
            "temperature_c": data["temperature_2m"],
            "soil_moisture": data["soil_moisture_0_to_7cm"],
        })
        all_records.append(df_w)
        print(f"  [{i+1:>3}/{len(grid_points)}] ({lat:.2f}, {lon:.2f})  "
              f"{len(df_w):,} rows")

    except Exception as e:
        print(f"  [{i+1:>3}/{len(grid_points)}] ({lat:.2f}, {lon:.2f})  ERROR: {e}")

    time.sleep(0.4)   # respect free-tier rate limits

if not all_records:
    raise RuntimeError("No weather data was fetched. Check internet connection.")

# Merge grid weather back to each named station by nearest grid point
weather_grid = pd.concat(all_records, ignore_index=True)
stations_with_grid = stations.merge(weather_grid,
                                    on=["lat_grid", "lon_grid"],
                                    how="inner")
out_file = OUT_DIR / "station_weather.csv"
stations_with_grid.to_csv(out_file, index=False)

print(f"\n{'='*50}")
print(f"Weather records saved : {len(stations_with_grid):,}")
print(f"Stations covered      : {stations_with_grid['Station'].nunique()}")
print(f"Output                : {out_file}")
