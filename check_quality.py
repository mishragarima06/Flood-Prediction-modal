
import pandas as pd

df = pd.read_csv(
    "data/processed/cwc_clean.csv",
    parse_dates=["timestamp"]
)

# Count observations and duplicate timestamps per station
summary = df.groupby("station").agg(
    river=("river", "first"),
    state=("state", "first"),
    observations=("timestamp", "size"),
    first_observation=("timestamp", "min"),
    last_observation=("timestamp", "max"),
    unique_timestamps=("timestamp", "nunique")
).reset_index()

summary["duplicate_timestamps"] = (
    summary["observations"] - summary["unique_timestamps"]
)

# Calculate time gaps within each station
df = df.sort_values(["station", "timestamp"])
df["gap_hours"] = (
    df.groupby("station")["timestamp"]
    .diff()
    .dt.total_seconds() / 3600
)

print("Total observations:", len(df))
print("Duplicate station timestamps:",
      int(summary["duplicate_timestamps"].sum()))
print("\nObservation count per station:")
print(summary["observations"].describe())

print("\nTime gap distribution in hours:")
print(df["gap_hours"].describe(
    percentiles=[0.25, 0.5, 0.75, 0.9, 0.99]
))

print("\nStations with fewer than 1000 observations:")
print(summary[summary["observations"] < 1000].head(20))

print("\nLargest time gaps:")
print(
    df.nlargest(10, "gap_hours")[
        ["station", "river", "timestamp", "gap_hours"]
    ].to_string(index=False)
)

summary.to_csv(
    "data/processed/station_quality_report.csv",
    index=False
)
