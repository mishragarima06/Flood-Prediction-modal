
import pandas as pd

stations = pd.read_csv(
    "data/processed/eligible_stations.csv"
)

# Pick a station with substantial observations.
# The station must also have valid coordinates.
stations = stations.dropna(
    subset=["latitude", "longitude"]
).sort_values("observations", ascending=False)

pilot = stations.iloc[0]

print("Pilot station:", pilot["station"])
print("River:", pilot["river"])
print("State:", pilot["state"])
print("Latitude:", pilot["latitude"])
print("Longitude:", pilot["longitude"])
print("Observations:", pilot["observations"])

print("\nCheck this station's actual observations:")
cwc = pd.read_csv(
    "data/processed/cwc_clean.csv",
    parse_dates=["timestamp"]
)

subset = cwc[cwc["station"] == pilot["station"]]

print(subset[
    ["station", "timestamp", "water_level_m"]
].head(10).to_string(index=False))
