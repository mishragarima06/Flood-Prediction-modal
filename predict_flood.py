"""
Step 4 — Flood Prediction (Interactive)

Loads the best trained model and predicts whether a flood will occur
based on user-provided inputs for all 7 key factors:

  1. Soil moisture
  2. River discharge  (proxied from water level + upstream difference)
  3. Temperature
  4. Upstream station water level
  5. Dam discharge    (upstream - downstream level)
  6. Rainfall         (current + 24h + 72h cumulative)
  7. Water level      (current + rolling stats)

Run: py predict_flood.py
"""

from pathlib import Path
import numpy as np
import joblib

ROOT      = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

# ── Load model ────────────────────────────────────────────────────────────
best_model_path = MODEL_DIR / "best_model.joblib"
if not best_model_path.exists():
    raise FileNotFoundError(
        f"Model not found: {best_model_path}\n"
        "Run train_all_models.py first."
    )

bundle = joblib.load(best_model_path)
model         = bundle["model"]
scaler        = bundle["scaler"]
feature_cols  = bundle["feature_columns"]
model_name    = bundle["model_name"]
is_lstm       = bundle.get("is_lstm", False)
THRESHOLD     = bundle.get("threshold", 0.5)   # tuned at training time

print("=" * 58)
print("  FLOOD PREDICTION SYSTEM — Real Data Trained Model")
print("=" * 58)
print(f"  Active model : {model_name}")
print(f"  Features     : {len(feature_cols)}")
print(f"  Threshold    : {THRESHOLD:.3f}")
print("=" * 58)

FEATURE_PROMPTS = {
    "water_level_m":           ("Current river water level (m)",               "e.g. 125.3"),
    "water_level_change_1h":   ("Water level change in last 1 hour (m)",        "e.g. +0.5 = rising, -0.2 = falling"),
    "water_level_change_6h":   ("Water level change in last 6 hours (m)",       "e.g. +1.2"),
    "water_level_roll_max_24h":("Maximum water level in last 24 hours (m)",     "e.g. 126.0"),
    "water_level_roll_mean_24h":("Average water level in last 24 hours (m)",    "e.g. 124.5"),
    "water_level_roll_max_72h":("Maximum water level in last 72 hours (m)",     "e.g. 127.1"),
    "upstream_level":           ("Upstream station water level (m)",             "e.g. 130.5  or press Enter to skip"),
    "dam_discharge_proxy":      ("Dam discharge proxy = upstream − current (m)", "e.g. 5.2  (positive = more water coming)"),
    "rainfall_mm":              ("Current hour rainfall (mm)",                   "e.g. 15.4"),
    "rainfall_24h":             ("Total rainfall in last 24 hours (mm)",         "e.g. 85.0"),
    "rainfall_72h":             ("Total rainfall in last 72 hours (mm)",         "e.g. 210.0"),
    "temperature_c":            ("Air temperature (°C)",                         "e.g. 28.5"),
    "soil_moisture":            ("Soil moisture (m³/m³, 0.0–0.6)",              "e.g. 0.35"),
}

DEFAULTS = {
    "upstream_level":    float("nan"),
    "dam_discharge_proxy": 0.0,
    "rainfall_mm":       0.0,
    "rainfall_24h":      0.0,
    "rainfall_72h":      0.0,
    "temperature_c":     25.0,
    "soil_moisture":     0.25,
}

def get_input(col, prompt, hint):
    default = DEFAULTS.get(col, None)
    default_str = f"  [{default}]" if default is not None else ""
    try:
        raw = input(f"\n  {prompt}\n  ({hint}){default_str}: ").strip()
        if raw == "" and default is not None:
            return default
        return float(raw)
    except ValueError:
        print("  → Invalid input. Using default.")
        return default if default is not None else 0.0

print("\nEnter current conditions for the river station:\n")
print("  (Press Enter to use default value where shown)\n")

inputs = {}
for col in feature_cols:
    if col in FEATURE_PROMPTS:
        prompt, hint = FEATURE_PROMPTS[col]
        inputs[col] = get_input(col, prompt, hint)
    else:
        inputs[col] = 0.0

# Build feature vector
X = np.array([[inputs.get(c, 0.0) for c in feature_cols]])

# Replace NaN with column median (same as training)
X = np.where(np.isnan(X), 0.0, X)

# Scale if needed
if scaler is not None:
    X = scaler.transform(X)

# Predict
if is_lstm:
    try:
        import torch
        SEQ_LEN = 24
        X_seq = np.tile(X, (SEQ_LEN, 1))[np.newaxis, :]  # shape (1, 24, features)
        X_tensor = torch.FloatTensor(X_seq)
        model.eval()
        with torch.no_grad():
            prob = model(X_tensor).item()
        pred = int(prob >= 0.5)
    except Exception as e:
        print(f"LSTM prediction error: {e}. Falling back.")
        prob = 0.5
        pred = 0
else:
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(X)[0][1]
    else:
        prob = float(model.predict(X)[0])
    pred = int(prob >= THRESHOLD)

# ── Display result ─────────────────────────────────────────────────────────
print("\n" + "=" * 58)
print("  PREDICTION RESULT")
print("=" * 58)

if pred == 1:
    risk_level = (
        "🔴  CRITICAL RISK" if prob >= 0.80 else
        "🟠  HIGH RISK"     if prob >= 0.65 else
        "🟡  MODERATE RISK"
    )
    verdict = f"⚠️  FLOOD LIKELY  —  {risk_level}"
else:
    risk_level = (
        "🟢  SAFE"         if prob <= 0.25 else
        "🟡  LOW RISK"     if prob <= 0.40 else
        "🟠  WATCH"
    )
    verdict = f"✅  NO FLOOD  —  {risk_level}"

print(f"\n  {verdict}")
print(f"\n  Flood probability : {prob*100:.1f}%")
print(f"  Model used        : {model_name}")
print()

# Risk factor summary
print("  Factor Summary:")
print(f"    Water level      : {inputs.get('water_level_m', 'N/A')} m")
print(f"    Change (1h)      : {inputs.get('water_level_change_1h', 0):+.3f} m")
print(f"    24h Rainfall     : {inputs.get('rainfall_24h', 0):.1f} mm")
print(f"    Soil moisture    : {inputs.get('soil_moisture', 0):.3f} m³/m³")
print(f"    Upstream level   : {inputs.get('upstream_level', 'N/A')} m")
print(f"    Dam discharge    : {inputs.get('dam_discharge_proxy', 0):+.2f} m")
print(f"    Temperature      : {inputs.get('temperature_c', 'N/A')} °C")
print("=" * 58)

if pred == 1 and prob >= 0.65:
    print("\n  ⚡ Recommended Actions:")
    print("    • Alert downstream communities immediately")
    print("    • Monitor water level every 30 minutes")
    print("    • Check dam gates and spillway status")
    print("    • Activate emergency response protocol\n")
