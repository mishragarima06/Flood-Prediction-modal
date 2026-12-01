
import pandas as pd

df = pd.read_csv(
    "data/processed/cwc_clean.csv",
    parse_dates=["timestamp"]
)

# Use location and river to distinguish stations
keys = [
    "station", "river", "state", "latitude", "longitude"
]

df = df.drop_duplicates(
    subset=keys + ["timestamp"]
).sort_values(keys + ["timestamp"])

# Diagnose observation intervals
df["gap_hours"] = (
    df.groupby(keys, dropna=False)["timestamp"]
    .diff()
    .dt.total_seconds() / 3600
)

print("Observation interval distribution:")
print(df["gap_hours"].value_counts().head(15))

# Summarize each station/location
summary = (
    df.groupby(keys, dropna=False)
    .agg(
        observations=("timestamp", "size"),
        first_time=("timestamp", "min"),
        last_time=("timestamp", "max"),
        median_gap_hours=("gap_hours", "median"),
        max_gap_hours=("gap_hours", "max")
    )
    .reset_index()
)

# Initial screening only, not a final quality guarantee
eligible = summary[
    (summary["observations"] >= 5000)
    & (summary["median_gap_hours"] <= 1.5)
].copy()

print("\nUnique station locations:", len(summary))
print("Initially eligible locations:", len(eligible))

eligible.to_csv(
    "data/processed/eligible_stations.csv",
    index=False
)

print("\nSaved station shortlist.")
