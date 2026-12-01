
from pathlib import Path
import pandas as pd

input_dir = Path("data/raw/cwc")
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

frames = []

for file in sorted(input_dir.glob("*.csv")):
    df = pd.read_csv(file, low_memory=False)

    required = [
        "Station",
        "River",
        "State",
        "Latitude",
        "Longitude",
        "Data Acquisition Time",
        "River Water Level Telemetry Hourly (meter)"
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        print(f"Skipping {file.name}; missing columns: {missing}")
        continue

    df = df[required].copy()
    df["source_file"] = file.name
    frames.append(df)

if not frames:
    raise ValueError("No compatible CWC CSV files found.")

data = pd.concat(frames, ignore_index=True)

# Standardize column names
data = data.rename(columns={
    "Station": "station",
    "River": "river",
    "State": "state",
    "Latitude": "latitude",
    "Longitude": "longitude",
    "Data Acquisition Time": "timestamp",
    "River Water Level Telemetry Hourly (meter)": "water_level_m"
})

# Parse timestamps and numeric columns
data["timestamp"] = pd.to_datetime(
    data["timestamp"], errors="coerce", dayfirst=True
)

for col in ["latitude", "longitude", "water_level_m"]:
    data[col] = pd.to_numeric(data[col], errors="coerce")

# Remove rows without essential observations
data = data.dropna(
    subset=[
        "station",
        "timestamp",
        "latitude",
        "longitude",
        "water_level_m"
    ]
)

# Check coordinate validity
data = data[
    data["latitude"].between(-90, 90)
    & data["longitude"].between(-180, 180)
]

# Remove exact duplicate observations
data = data.drop_duplicates(
    subset=["station", "timestamp", "water_level_m"]
)

data = data.sort_values(
    ["station", "timestamp"]
).reset_index(drop=True)

output_file = output_dir / "cwc_clean.csv"
data.to_csv(output_file, index=False)

print("Clean rows:", len(data))
print("Stations:", data["station"].nunique())
print("Rivers:", data["river"].nunique())
print("States:", data["state"].nunique())
print("Date range:", data["timestamp"].min(),
      "to", data["timestamp"].max())
print("Missing values:\n", data.isna().sum())
print("Saved to:", output_file.resolve())
