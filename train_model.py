"""Train a flood-occurrence classification model from the included CSV dataset."""
from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "flood_risk_dataset_india.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
TARGET = "Flood Occurred"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Place flood_risk_dataset_india.csv inside the data folder."
        )

    df = pd.read_csv(DATA_PATH)
    if TARGET not in df.columns:
        raise ValueError(f"Expected target column {TARGET!r}; found: {list(df.columns)}")
    df = df.dropna(subset=[TARGET]).copy()
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)

    if set(y.unique()) - {0, 1}:
        raise ValueError(f"Target column {TARGET!r} must contain only 0 and 1.")

    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_features = X.select_dtypes(exclude=["object", "category"]).columns.tolist()

    preprocessing = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("numeric", "passthrough", numeric_features),
        ],
        remainder="drop",
    )

    model = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("classifier", RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                n_jobs=-1,
                min_samples_leaf=2,
            )),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Dataset: {len(df):,} rows, {X.shape[1]} input features")
    print(f"Training rows: {len(X_train):,} | Test rows: {len(X_test):,}")
    print("Training Random Forest classifier...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    metrics = {
        "model": "RandomForestClassifier",
        "dataset_rows": int(len(df)),
        "feature_count": int(X.shape[1]),
        "test_rows": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "target_column": TARGET,
        "categorical_features": categorical_features,
        "numeric_features": numeric_features,
    }

    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    joblib.dump({"pipeline": model, "feature_columns": list(X.columns), "target_column": TARGET}, MODEL_DIR / "flood_model.joblib")
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "classification_report.txt").write_text(
        classification_report(y_test, predictions, target_names=["No flood (0)", "Flood (1)"], zero_division=0),
        encoding="utf-8",
    )

    display = ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, display_labels=["No flood", "Flood"], cmap="Blues", values_format="d"
    )
    display.ax_.set_title("Flood Occurrence — Confusion Matrix")
    display.figure_.tight_layout()
    display.figure_.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=160)
    plt.close(display.figure_)

    print("\n--- Test-set results ---")
    for name in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
        print(f"{name.replace('_', ' ').title():<12}: {metrics[name]:.4f}")
    print("\n" + (OUTPUT_DIR / "classification_report.txt").read_text(encoding="utf-8"))
    print(f"Saved model: {MODEL_DIR / 'flood_model.joblib'}")
    print(f"Saved evaluation outputs in: {OUTPUT_DIR}")
    print("\nImportant: the included dataset is synthetic. These metrics do not establish real-world flood-forecasting accuracy.")


if __name__ == "__main__":
    main()
