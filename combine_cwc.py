
from pathlib import Path
import pandas as pd

input_dir = Path("data/raw/cwc")
output_dir = Path("data/interim")
output_dir.mkdir(parents=True, exist_ok=True)

files = list(input_dir.glob("*.csv"))

if not files:
    raise FileNotFoundError(
        f"No CSV files found in {input_dir.resolve()}"
    )

frames = []

for file in files:
    try:
        df = pd.read_csv(file, low_memory=False)

        if df.empty:
            print(f"Empty file skipped: {file.name}")
            continue

        # Preserve the source for traceability
        df["source_file"] = file.name
        frames.append(df)

        print(f"\nFile: {file.name}")
        print(f"Rows: {len(df)}")
        print(f"Columns: {df.columns.tolist()}")

    except Exception as e:
        print(f"Could not read {file.name}: {e}")

if not frames:
    raise ValueError("No readable CSV data found.")

combined = pd.concat(frames, ignore_index=True, sort=False)

output_file = output_dir / "cwc_combined_raw.csv"
combined.to_csv(output_file, index=False)

print("\n-------------------------")
print("Files processed:", len(frames), "/", len(files))
print("Combined rows:", len(combined))
print("Combined columns:", combined.columns.tolist())
print("Saved to:", output_file.resolve())
print("\nFirst five rows:")
print(combined.head())
