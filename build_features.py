"""
Step 2 — Feature Engineering

Merges CWC water-level data with Open-Meteo weather data to produce a
single ML-ready feature table with a binary flood label.

Features produced
─────────────────
CWC (real measured):
  water_level_m          — hourly river water level (m)
  water_level_change_1h  — level change over 1 hour  (rate of rise)
  water_level_change_6h  — level change over 6 hours
  water_level_roll_max_24h  — 24-hour rolling maximum
  water_level_roll_mean_24h — 24-hour rolling mean
  water_level_roll_max_72h  — 72-hour rolling maximum
  upstream_level         — nearest upstream station on same river
  dam_discharge_proxy    — upstream–downstream level difference (≈ dam release)

Weather (Open-Meteo / ERA5, real data):
  rainfall_mm            — hourly precipitation
  rainfall_24h           — 24-hour cumulative rainfall
  rainfall_72h           — 72-hour cumulative rainfall
  temperature_c          — air temperature at 2 m
  soil_moisture          — volumetric soil moisture 0-7 cm

Target:
  flood                  — 1 if water_level_m > station's 90th percentile
                             AND water_level_change_1h > 0  (rising tide)

Run: py build_features.py

Output: data/processed/features.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ── Paths ───────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent
CWC_DIR     = ROOT / "data" / "raw" / "cwc"
WEATHER_CSV = ROOT / "data" / "raw" / "weather" / "station_weather.csv"
OUT_DIR     = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

WATER_LEVEL_COL = "River Water Level Telemetry Hourly (meter)"
REQUIRED_CWC = [
    "Station", "River", "Basin", "State",
    "Latitude", "Longitude",
    "RL_of_zeroGauge", "MeanSeaLevel",
    "Data Acquisition Time",
    WATER_LEVEL_COL,
]

# ── 1. Load & clean CWC data ─────────────────────────────────────────────
print("Loading CWC water-level data...")
cwc_frames = []

for f in sorted(CWC_DIR.glob("rwl_tel*.csv")):
    try:
        df = pd.read_csv(f, low_memory=False)
        df.columns = df.columns.str.strip()
        missing = [c for c in REQUIRED_CWC if c not in df.columns]
        if missing:
            print(f"  Skip {f.name}: missing {missing}")
            continue
        df = df[REQUIRED_CWC].copy()
        cwc_frames.append(df)
        print(f"  Loaded {f.name}: {len(df):,} rows")
    except Exception as e:
        print(f"  Error {f.name}: {e}")

if not cwc_frames:
    raise FileNotFoundError(f"No compatible CWC CSV files in {CWC_DIR}")

cwc = pd.concat(cwc_frames, ignore_index=True)

# Rename columns
cwc = cwc.rename(columns={
    "Data Acquisition Time":  "timestamp",
    WATER_LEVEL_COL:           "water_level_m",
    "RL_of_zeroGauge":        "rl_zero_gauge",
    "MeanSeaLevel":            "mean_sea_level",
    "Station":                 "station",
    "River":                   "river",
    "Basin":                   "basin",
    "State":                   "state",
    "Latitude":                "latitude",
    "Longitude":               "longitude",
})

cwc["timestamp"]     = pd.to_datetime(cwc["timestamp"], dayfirst=True, errors="coerce")
cwc["water_level_m"] = pd.to_numeric(cwc["water_level_m"], errors="coerce")
cwc["latitude"]      = pd.to_numeric(cwc["latitude"],  errors="coerce")
cwc["longitude"]     = pd.to_numeric(cwc["longitude"], errors="coerce")
cwc["rl_zero_gauge"] = pd.to_numeric(cwc["rl_zero_gauge"], errors="coerce")
cwc["mean_sea_level"]= pd.to_numeric(cwc["mean_sea_level"], errors="coerce")

cwc = cwc.dropna(subset=["station", "timestamp", "water_level_m",
                          "latitude", "longitude"])
cwc = cwc.drop_duplicates(subset=["station", "timestamp"])
cwc = cwc.sort_values(["station", "timestamp"]).reset_index(drop=True)

print(f"\nCWC combined: {len(cwc):,} rows | {cwc['station'].nunique()} stations")

# ── 2. Engineer water-level features ─────────────────────────────────────
print("Engineering water-level features...")

# Sort first, then use groupby+transform (pandas 2.x safe)
cwc = cwc.sort_values(["station", "timestamp"]).reset_index(drop=True)

cwc["water_level_change_1h"] = (
    cwc.groupby("station")["water_level_m"]
       .transform(lambda x: x.diff(1))
)
cwc["water_level_change_6h"] = (
    cwc.groupby("station")["water_level_m"]
       .transform(lambda x: x.diff(6))
)
cwc["water_level_roll_max_24h"] = (
    cwc.groupby("station")["water_level_m"]
       .transform(lambda x: x.rolling(24, min_periods=6).max())
)
cwc["water_level_roll_mean_24h"] = (
    cwc.groupby("station")["water_level_m"]
       .transform(lambda x: x.rolling(24, min_periods=6).mean())
)
cwc["water_level_roll_max_72h"] = (
    cwc.groupby("station")["water_level_m"]
       .transform(lambda x: x.rolling(72, min_periods=12).max())
)

# ── 3. Upstream level feature ─────────────────────────────────────────────
print("Building upstream station features...")

# Unique station metadata
river_stations = (
    cwc[["station", "river", "latitude", "longitude"]]
    .drop_duplicates("station")
    .reset_index(drop=True)
)

# For each station, find the nearest upstream station on same river
def get_upstream_station(row, river_df):
    same_river = river_df[
        (river_df["river"] == row["river"]) &
        (river_df["station"] != row["station"]) &
        (river_df["latitude"] > row["latitude"])
    ]
    if same_river.empty:
        return None
    same_river = same_river.copy()
    same_river["dist"] = (same_river["latitude"] - row["latitude"]).abs()
    return same_river.sort_values("dist").iloc[0]["station"]

river_stations["upstream_station"] = river_stations.apply(
    lambda r: get_upstream_station(r, river_stations), axis=1
)

# Merge upstream station name onto main dataframe
cwc = cwc.merge(
    river_stations[["station", "upstream_station"]],
    on="station", how="left"
)

# Build hourly mean per station for upstream lookup
print("  Computing hourly means per station...")
hourly_mean = (
    cwc.groupby(["station", "timestamp"])["water_level_m"]
       .mean()
       .reset_index()
       .rename(columns={"station": "upstream_station",
                        "water_level_m": "upstream_level"})
)

# Join upstream level using upstream_station + timestamp
print("  Joining upstream levels...")
cwc = cwc.merge(
    hourly_mean,
    on=["upstream_station", "timestamp"],
    how="left"
)
cwc = cwc.drop(columns=["upstream_station"], errors="ignore")

# Dam discharge proxy = upstream - downstream level difference
cwc["dam_discharge_proxy"] = cwc["upstream_level"] - cwc["water_level_m"]

# ── 4. Merge weather data ─────────────────────────────────────────────────
if WEATHER_CSV.exists():
    print(f"\nMerging weather data from {WEATHER_CSV.name}...")
    weather = pd.read_csv(WEATHER_CSV, low_memory=False)
    weather["timestamp"] = pd.to_datetime(weather["timestamp"], errors="coerce")

    # Round weather timestamp to nearest hour to match CWC
    weather["timestamp"] = weather["timestamp"].dt.round("h")

    # Add cumulative rainfall features per grid point
    weather = weather.sort_values(["lat_grid", "lon_grid", "timestamp"])
    weather["rainfall_24h"] = (
        weather.groupby(["lat_grid", "lon_grid"])["rainfall_mm"]
               .transform(lambda x: x.rolling(24, min_periods=1).sum())
    )
    weather["rainfall_72h"] = (
        weather.groupby(["lat_grid", "lon_grid"])["rainfall_mm"]
               .transform(lambda x: x.rolling(72, min_periods=1).sum())
    )

    # Round CWC coords to same grid
    cwc["lat_grid"] = (cwc["latitude"]  / 0.25).round() * 0.25
    cwc["lon_grid"] = (cwc["longitude"] / 0.25).round() * 0.25

    # Round CWC timestamp to nearest hour
    cwc["timestamp_h"] = cwc["timestamp"].dt.round("h")

    weather_cols = ["lat_grid", "lon_grid", "timestamp",
                    "rainfall_mm", "rainfall_24h", "rainfall_72h",
                    "temperature_c", "soil_moisture"]
    weather_merge = weather[weather_cols].rename(
        columns={"timestamp": "timestamp_h"}
    ).drop_duplicates(["lat_grid", "lon_grid", "timestamp_h"])

    cwc = cwc.merge(weather_merge,
                    on=["lat_grid", "lon_grid", "timestamp_h"],
                    how="left")
    cwc = cwc.drop(columns=["timestamp_h", "lat_grid", "lon_grid"],
                   errors="ignore")

    fill_pct = cwc["rainfall_mm"].notna().mean() * 100
    print(f"  Weather match rate: {fill_pct:.1f}%")
else:
    print(f"\nWeather file NOT found at {WEATHER_CSV}")
    print("  Run fetch_weather_openmeteo.py first to get real weather data.")
    print("  Continuing with CWC features only (rainfall/temp/soil = NaN).\n")
    for col in ["rainfall_mm", "rainfall_24h", "rainfall_72h",
                "temperature_c", "soil_moisture"]:
        cwc[col] = np.nan

# ── 5. Create flood label ─────────────────────────────────────────────────
print("Creating flood labels...")

# Flood = water level above station's 90th-percentile historical level
#         AND water is still rising (change_1h > 0)
# This is a real, data-driven threshold per station.
p90 = (cwc.groupby("station")["water_level_m"]
          .transform(lambda x: x.quantile(0.90)))

cwc["flood"] = (
    (cwc["water_level_m"] > p90) &
    (cwc["water_level_change_1h"].fillna(0) > 0)
).astype(int)

flood_rate = cwc["flood"].mean() * 100
print(f"  Flood events: {cwc['flood'].sum():,} / {len(cwc):,} "
      f"({flood_rate:.2f}%)")

# ── 6. Final feature selection & save ─────────────────────────────────────
FEATURE_COLS = [
    "station", "river", "basin", "state",
    "latitude", "longitude", "timestamp",
    # Water-level features
    "water_level_m",
    "water_level_change_1h",
    "water_level_change_6h",
    "water_level_roll_max_24h",
    "water_level_roll_mean_24h",
    "water_level_roll_max_72h",
    "upstream_level",
    "dam_discharge_proxy",
    # Weather features
    "rainfall_mm",
    "rainfall_24h",
    "rainfall_72h",
    "temperature_c",
    "soil_moisture",
    # Target
    "flood",
]
cwc = cwc[[c for c in FEATURE_COLS if c in cwc.columns]]
cwc = cwc.dropna(subset=["water_level_m", "water_level_change_1h",
                          "water_level_roll_max_24h"])

out_file = OUT_DIR / "features.csv"
cwc.to_csv(out_file, index=False)

print(f"\n{'='*55}")
print("FEATURE ENGINEERING COMPLETE")
print(f"{'='*55}")
print(f"Total rows     : {len(cwc):,}")
print(f"Stations       : {cwc['station'].nunique()}")
print(f"Rivers         : {cwc['river'].nunique()}")
print(f"States         : {cwc['state'].nunique()}")
print(f"Date range     : {cwc['timestamp'].min()} → {cwc['timestamp'].max()}")
print(f"Flood events   : {cwc['flood'].sum():,}  ({flood_rate:.2f}%)")
print(f"Features       : {[c for c in cwc.columns if c != 'flood']}")
print(f"\nSaved: {out_file}")
