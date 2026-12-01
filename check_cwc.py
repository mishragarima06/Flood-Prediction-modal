
from pathlib import Path
import pandas as pd

folder = Path("data/raw/cwc")

for file in sorted(folder.glob("*.csv"))[:3]:
    print("\n" + "=" * 60)
    print("FILE:", file.name)

    df = pd.read_csv(file, low_memory=False)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst 3 rows:")
    print(df.head(3).to_string(index=False))

    print("\nData types:")
    print(df.dtypes.to_string())
