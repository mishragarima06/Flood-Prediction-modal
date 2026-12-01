
from pathlib import Path
import pandas as pd

# Project folder: the folder containing this Python file
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw" / "cwc"
OUTPUT_DIR = ROOT / "data" / "interim"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Find original CWC CSV files, excluding Python environments
files = list(RAW_DIR.glob("rwl_tel_hr_cwc_*.csv"))

if not files:
    raise FileNotFoundError(
        f"No CWC CSV files found in: {RAW_DIR}"
    )

print(f"Found {len(files)} CWC files.")

dataframes = []

for file in files:
    try:
        df = pd.read_csv(file, low_memory=False)
        df.columns = df.columns.str.strip()

        print(f"\nLoaded: {file.name}")
        print(f"Rows: {len(df):,}")

        dataframes.append(df)

    except Exception as e:
        print(f"Could not read {file.name}: {e}")

if not dataframes:
    raise ValueError("No CSV files could be read.")

# Combine all available CWC files
combined = pd.concat(dataframes, ignore_index=True, sort=False)

# Remove duplicate records
combined = combined.drop_duplicates()

output_file = OUTPUT_DIR / "cwc_combined_raw.csv"
combined.to_csv(output_file, index=False)

print("\n" + "=" * 50)
print("COMBINATION COMPLETE")
print("=" * 50)
print(f"Total rows: {len(combined):,}")
print(f"Total columns: {len(combined.columns)}")
print(f"\nColumn names:\n{combined.columns.tolist()}")
print("\nFirst 3 rows:")
print(combined.head(3).to_string(index=False))
print(f"\nSaved dataset to:\n{output_file}")
print(combined.columns.tolist())
print(combined.head(3).to_string(index=False))