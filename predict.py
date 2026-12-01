"""Make one interactive prediction using the trained model."""
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "flood_model.joblib"


def ask_value(column, example):
    value = input(f"{column} [{example}]: ").strip()
    return value if value else str(example)


def main():
    if not MODEL_PATH.exists():
        print("Trained model not found. First run: python train_model.py")
        return

    bundle = joblib.load(MODEL_PATH)
    model = bundle["pipeline"]
    columns = bundle["feature_columns"]

    # Example values are illustrative defaults only; press Enter to accept them.
    examples = {
        "Latitude": 25.0,
        "Longitude": 82.0,
        "Rainfall (mm)": 120.0,
        "Temperature (°C)": 28.0,
        "Humidity (%)": 70.0,
        "River Discharge (m³/s)": 2500.0,
        "Water Level (m)": 5.0,
        "Elevation (m)": 300.0,
        "Land Cover": "Forest",
        "Soil Type": "Clay",
        "Population Density": 2000.0,
        "Infrastructure": 1,
        "Historical Floods": 0,
    }

    print("\nEnter property/location conditions. Press Enter to use the illustrative default shown in brackets.\n")
    row = {}
    for column in columns:
        example = examples.get(column, "")
        raw = ask_value(column, example)
        if column in ("Land Cover", "Soil Type"):
            row[column] = raw
        else:
            try:
                row[column] = float(raw)
            except ValueError:
                raise ValueError(f"Please enter a numeric value for {column!r}.")

    sample = pd.DataFrame([row], columns=columns)
    predicted_class = int(model.predict(sample)[0])
    flood_probability = float(model.predict_proba(sample)[0][1])
    print("\n--- Model output ---")
    print(f"Predicted class: {predicted_class} ({'Flood' if predicted_class == 1 else 'No flood'})")
    print(f"Model-estimated flood probability: {flood_probability:.1%}")
    print("This is an educational prediction from a synthetic dataset, not an operational warning. Use official local alerts for safety decisions.")


if __name__ == "__main__":
    main()
