
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "data" / "processed" / "cwc_clean.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "cwc_ml_ready.csv"

HORIZON_HOURS = 6

# Load cleaned CWC data
df = pd.read_csv(INPUT_FILE)

# Normalize column names so minor naming differences are handled
def normalize(name):
    return "".join(ch.lower() for ch in str(name) if ch.isalnum())

column_lookup = {normalize(c): c for c in df.columns}

def find_column(candidates, required=True):
    for candidate in candidates:
        key = normalize(candidate)
        if key in column_lookup:
            return column_lookup[key]

    if required:
        raise ValueError(
            f"Could not find any of {candidates}.\n"
            f"Available columns: {df.columns.tolist()}"
        )
    return None

time_col = find_column([
    "Data Acquisition Time", "timestamp", "datetime", "date_time"
])

level_col = find_column([
    "River Water Level Telemetry Hourly (meter)",
    "water_level", "river_water_level", "water level"
])

station_col = find_column(["Station", "station_name"])
river_col = find_column(["River", "river_name"], required=False)
state_col = find_column(["State", "state_name"], required=False)
lat_col = find_column(["Latitude", "latitude"], required=False)
lon_col = find_column(["Longitude", "longitude"], required=False)

df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
df[level_col] = pd.to_numeric(df[level_col], errors="coerce")

df = df.dropna(subset=[time_col, level_col, station_col]).copy()

# Use metadata to distinguish stations with similar names
group_cols = [station_col]
for col in [river_col, state_col, lat_col, lon_col]:
    if col is not None:
        group_cols.append(col)

df = df.sort_values(time_col)

all_station_features = []

for key, group in df.groupby(group_cols, dropna=False, sort=False):
    group = group[[time_col, level_col]].copy()
    group = group.dropna(subset=[time_col, level_col])

    # One value per timestamp before hourly resampling
    series = (
        group.groupby(time_col)[level_col]
        .median()
        .sort_index()
    )

    # Create a continuous hourly timeline.
    # Missing hours stay missing; we do NOT invent water levels.
    series = series.resample("1h").median()

    if series.notna().sum() < 30:
        continue

    features = pd.DataFrame(index=series.index)
    features["water_level"] = series

    # Historical water levels
    for lag in [1, 3, 6, 12, 24]:
        features[f"level_lag_{lag}h"] = series.shift(lag)

    # Recent average levels, including the current observation
    for window in [3, 6, 12, 24]:
        features[f"level_mean_{window}h"] = (
            series.rolling(window=window, min_periods=window).mean()
        )

    # Change in water level compared with earlier observations
    for lag in [1, 3, 6]:
        features[f"level_change_{lag}h"] = (
            series - series.shift(lag)
        )

    # Time and seasonal features
    hour = features.index.hour
    day_of_year = features.index.dayofyear

    features["hour"] = hour
    features["month"] = features.index.month
    features["is_monsoon"] = features["month"].between(6, 9).astype(int)

    features["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    features["year_day_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    features["year_day_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)

    # Target: observed water level exactly 6 clock hours later
    features["target_level_6h"] = series.shift(-HORIZON_HOURS)
    features["target_timestamp"] = (
        features.index + pd.Timedelta(hours=HORIZON_HOURS)
    )

    # Keep only rows with all required features and a known target
    features = features.dropna().reset_index(names="timestamp")

    # Store station identity
    if not isinstance(key, tuple):
        key = (key,)

    for col, value in zip(group_cols, key):
        features[col] = value

    all_station_features.append(features)

if not all_station_features:
    raise ValueError(
        "No usable station data found. Check the input columns and data."
    )

result = pd.concat(all_station_features, ignore_index=True)

# Put identifying information and prediction target first
identity_cols = group_cols
front_cols = (
    ["timestamp", "target_timestamp"]
    + identity_cols
    + ["water_level", "target_level_6h"]
)
front_cols = list(dict.fromkeys(c for c in front_cols if c in result.columns))
other_cols = [c for c in result.columns if c not in front_cols]
result = result[front_cols + other_cols]

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(OUTPUT_FILE, index=False)

print("\nFeature engineering complete.")
print(f"Rows: {len(result):,}")
print(f"Unique station groups: {result.groupby(group_cols, dropna=False).ngroups:,}")
print(f"Date range: {result['timestamp'].min()} to {result['timestamp'].max()}")
print(f"Output saved to: {OUTPUT_FILE}")
print("\nColumns:")
print(result.columns.tolist())
print("\nSample rows:")
print(result.head(5).to_string(index=False))
