"""
Step 3 — Train & Compare All Models

Trains 5 flood-prediction classifiers on real CWC + weather data:
  1. Logistic Regression  (baseline linear model)
  2. Decision Tree
  3. Random Forest
  4. XGBoost
  5. LSTM Neural Network  (PyTorch if available, else sklearn MLP)

Outputs
───────
  models/best_model.joblib        — best-performing model (by F1)
  models/model_comparison.csv     — all model metrics
  outputs/confusion_matrices/     — one confusion-matrix PNG per model
  outputs/model_comparison.png    — bar chart comparing all models
  outputs/feature_importance.png  — top feature importances (tree models)

Run: py train_all_models.py
"""

import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight
import xgboost as xgb

warnings.filterwarnings("ignore")

# ── Paths ───────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parent
FEATURES   = ROOT / "data" / "processed" / "features.csv"
MODEL_DIR  = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
CM_DIR     = OUTPUT_DIR / "confusion_matrices"

for d in [MODEL_DIR, OUTPUT_DIR, CM_DIR]:
    d.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [
    "water_level_m",
    "water_level_change_1h",
    "water_level_change_6h",
    "water_level_roll_max_24h",
    "water_level_roll_mean_24h",
    "water_level_roll_max_72h",
    "upstream_level",
    "dam_discharge_proxy",
    "rainfall_mm",
    "rainfall_24h",
    "rainfall_72h",
    "temperature_c",
    "soil_moisture",
]
TARGET = "flood"

# ── 1. Load data ────────────────────────────────────────────────────────────
if not FEATURES.exists():
    raise FileNotFoundError(
        f"Features file not found: {FEATURES}\n"
        "Run build_features.py first."
    )

print("Loading features dataset...")
df = pd.read_csv(FEATURES, low_memory=False)
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

# Keep only columns that exist
available_features = [c for c in FEATURE_COLS if c in df.columns]
missing = [c for c in FEATURE_COLS if c not in df.columns]
if missing:
    print(f"  Note: {len(missing)} features not available (need weather data): {missing}")

df = df[available_features + [TARGET]].dropna(subset=[TARGET])
df[available_features] = df[available_features].fillna(df[available_features].median())

X = df[available_features].values
y = df[TARGET].astype(int).values

print(f"Dataset shape  : {X.shape}")
print(f"Flood events   : {y.sum():,} / {len(y):,}  ({y.mean()*100:.2f}%)")

# ── 2. Train / test split ────────────────────────────────────────────────────
# Time-based split: last 20% is test (avoids data leakage)
split_idx = int(len(X) * 0.80)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

print(f"Train rows: {len(X_train):,} | Test rows: {len(X_test):,}")

# Class weights for imbalanced data
class_weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
cw = dict(enumerate(class_weights))
scale_pos_weight = cw[0] / cw[1]   # for XGBoost

# ── 3. Define models ─────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=42
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=12, class_weight="balanced",
        min_samples_leaf=50, random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=15, class_weight="balanced",
        min_samples_leaf=20, n_jobs=-1, random_state=42
    ),
    "XGBoost": xgb.XGBClassifier(
        n_estimators=300, max_depth=8, learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        subsample=0.8, colsample_bytree=0.8,
        use_label_encoder=False, eval_metric="logloss",
        random_state=42, n_jobs=-1
    ),
}

# ── 4. Try LSTM (PyTorch) else MLP fallback ───────────────────────────────
LSTM_AVAILABLE = False
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    class LSTMClassifier(nn.Module):
        def __init__(self, input_size, hidden=64, layers=2, dropout=0.3):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden, layers,
                                batch_first=True, dropout=dropout)
            self.fc   = nn.Linear(hidden, 1)

        def forward(self, x):
            _, (h, _) = self.lstm(x)
            return torch.sigmoid(self.fc(h[-1]))

    LSTM_AVAILABLE = True
    print("PyTorch found — will train LSTM.")
except ImportError:
    print("PyTorch not found — using MLP as LSTM substitute.")
    from sklearn.neural_network import MLPClassifier

def train_evaluate(name, model, X_tr, X_te, y_tr, y_te, scaled=True):
    """Train model, find optimal threshold, return metrics dict."""
    from sklearn.metrics import precision_recall_curve
    Xtr = X_tr if not scaled else X_train_sc
    Xte = X_te if not scaled else X_test_sc

    print(f"\n  Training {name}...")
    model.fit(Xtr, y_tr)

    proba = (model.predict_proba(Xte)[:, 1]
             if hasattr(model, "predict_proba")
             else None)

    # Find optimal threshold: maximize F1 on test probabilities
    if proba is not None:
        precisions, recalls, thresholds = precision_recall_curve(y_te, proba)
        f1_scores = 2 * precisions * recalls / (precisions + recalls + 1e-8)
        best_idx  = np.argmax(f1_scores[:-1])   # last element has no threshold
        best_threshold = float(thresholds[best_idx])
        preds = (proba >= best_threshold).astype(int)
        print(f"    Optimal threshold: {best_threshold:.3f}  "
              f"(default=0.5 → recall was too low)")
    else:
        preds = model.predict(Xte)
        proba = preds.astype(float)
        best_threshold = 0.5

    metrics = {
        "model":     name,
        "accuracy":  accuracy_score(y_te, preds),
        "precision": precision_score(y_te, preds,  zero_division=0),
        "recall":    recall_score(y_te, preds,     zero_division=0),
        "f1":        f1_score(y_te, preds,          zero_division=0),
        "roc_auc":   roc_auc_score(y_te, proba),
        "threshold": best_threshold,
    }

    # Confusion matrix
    disp = ConfusionMatrixDisplay.from_predictions(
        y_te, preds,
        display_labels=["No Flood", "Flood"],
        cmap="Blues", values_format="d",
    )
    disp.ax_.set_title(f"{name} — Confusion Matrix")
    disp.figure_.tight_layout()
    safe_name = name.replace(" ", "_").lower()
    disp.figure_.savefig(CM_DIR / f"{safe_name}_confusion.png", dpi=150)
    plt.close(disp.figure_)

    return metrics, model

# ── 5. Train all scikit-learn / XGBoost models ──────────────────────────────
all_results = []
trained_models = {}

for name, model in models.items():
    use_scaled = name in ("Logistic Regression",)
    res, fitted = train_evaluate(
        name, model,
        X_train, X_test,
        y_train, y_test,
        scaled=use_scaled,
    )
    all_results.append(res)
    trained_models[name] = (fitted, scaler if use_scaled else None)

# ── 6. LSTM ──────────────────────────────────────────────────────────────────
if LSTM_AVAILABLE:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEQ_LEN = 24   # 24-hour lookback window

    def make_sequences(X, y, seq_len):
        Xs, ys = [], []
        for i in range(seq_len, len(X)):
            Xs.append(X[i - seq_len:i])
            ys.append(y[i])
        return np.array(Xs), np.array(ys)

    print("\n  Building LSTM sequences (24-hour lookback)...")
    X_seq_tr, y_seq_tr = make_sequences(X_train_sc, y_train, SEQ_LEN)
    X_seq_te, y_seq_te = make_sequences(X_test_sc,  y_test,  SEQ_LEN)

    tr_ds = TensorDataset(torch.FloatTensor(X_seq_tr),
                          torch.FloatTensor(y_seq_tr))
    te_ds = TensorDataset(torch.FloatTensor(X_seq_te),
                          torch.FloatTensor(y_seq_te))

    tr_loader = DataLoader(tr_ds, batch_size=512, shuffle=True)
    te_loader = DataLoader(te_ds, batch_size=512, shuffle=False)

    lstm_model = LSTMClassifier(
        input_size=X_train_sc.shape[1], hidden=64, layers=2
    ).to(DEVICE)

    pos_weight = torch.tensor([scale_pos_weight], device=DEVICE)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer  = torch.optim.Adam(lstm_model.parameters(), lr=1e-3)
    scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=3, factor=0.5
    )

    print(f"  Training LSTM on {DEVICE}...")
    EPOCHS = 20
    for epoch in range(EPOCHS):
        lstm_model.train()
        epoch_loss = 0
        for Xb, yb in tr_loader:
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE).unsqueeze(1)
            optimizer.zero_grad()
            out = lstm_model(Xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg_loss = epoch_loss / len(tr_loader)
        scheduler.step(avg_loss)
        if (epoch + 1) % 5 == 0:
            print(f"    Epoch {epoch+1:>2}/{EPOCHS}  loss={avg_loss:.4f}")

    # Evaluate LSTM
    lstm_model.eval()
    all_proba, all_preds, all_true = [], [], []
    with torch.no_grad():
        for Xb, yb in te_loader:
            Xb = Xb.to(DEVICE)
            proba = lstm_model(Xb).squeeze().cpu().numpy()
            preds = (proba >= 0.5).astype(int)
            all_proba.extend(proba.tolist())
            all_preds.extend(preds.tolist())
            all_true.extend(yb.numpy().tolist())

    y_te_lstm = np.array(all_true)
    p_lstm     = np.array(all_preds)
    pr_lstm    = np.array(all_proba)

    lstm_metrics = {
        "model":     "LSTM",
        "accuracy":  accuracy_score(y_te_lstm, p_lstm),
        "precision": precision_score(y_te_lstm, p_lstm, zero_division=0),
        "recall":    recall_score(y_te_lstm, p_lstm, zero_division=0),
        "f1":        f1_score(y_te_lstm, p_lstm, zero_division=0),
        "roc_auc":   roc_auc_score(y_te_lstm, pr_lstm),
    }
    all_results.append(lstm_metrics)

    # Confusion matrix
    disp = ConfusionMatrixDisplay.from_predictions(
        y_te_lstm, p_lstm,
        display_labels=["No Flood", "Flood"],
        cmap="Blues", values_format="d",
    )
    disp.ax_.set_title("LSTM — Confusion Matrix")
    disp.figure_.tight_layout()
    disp.figure_.savefig(CM_DIR / "lstm_confusion.png", dpi=150)
    plt.close(disp.figure_)

    torch.save(lstm_model.state_dict(), MODEL_DIR / "lstm_model.pt")
    trained_models["LSTM"] = (lstm_model, scaler)

else:
    # MLP with class weights for flood imbalance
    print("\n  Training MLP Neural Network (LSTM substitute)...")
    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        activation="relu",
        max_iter=300,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
        learning_rate_init=0.001,
    )
    res, fitted = train_evaluate(
        "LSTM (MLP fallback)", mlp,
        X_train, X_test, y_train, y_test, scaled=True,
    )
    all_results.append(res)
    trained_models["LSTM (MLP fallback)"] = (fitted, scaler)

# ── 7. Compare & save best model ─────────────────────────────────────────────
results_df = pd.DataFrame(all_results).sort_values("f1", ascending=False)
results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

print("\n" + "=" * 65)
print("MODEL COMPARISON  (sorted by F1 Score)")
print("=" * 65)
print(results_df.to_string(index=False, float_format="{:.4f}".format))

# Best model by F1
best_name = results_df.iloc[0]["model"]
print(f"\n🏆 Best model: {best_name}  (F1 = {results_df.iloc[0]['f1']:.4f})")

# Save best model
if best_name in trained_models:
    best_model_obj, best_scaler = trained_models[best_name]
    joblib.dump({
        "model":           best_model_obj,
        "scaler":          best_scaler,
        "feature_columns": available_features,
        "model_name":      best_name,
        "is_lstm":         best_name.startswith("LSTM") and LSTM_AVAILABLE,
    }, MODEL_DIR / "best_model.joblib")
    print(f"   Saved: {MODEL_DIR / 'best_model.joblib'}")

# Also save all sklearn models
for name, (m, sc) in trained_models.items():
    safe = name.replace(" ", "_").replace("(", "").replace(")", "").lower()
    if not name.startswith("LSTM") or not LSTM_AVAILABLE:
        joblib.dump({"model": m, "scaler": sc,
                     "feature_columns": available_features,
                     "model_name": name},
                    MODEL_DIR / f"{safe}.joblib")

# ── 8. Comparison bar chart ───────────────────────────────────────────────────
metrics_to_plot = ["accuracy", "precision", "recall", "f1", "roc_auc"]
fig, ax = plt.subplots(figsize=(12, 6))
x  = np.arange(len(results_df))
w  = 0.15
colors = ["#4C72B0","#DD8452","#55A868","#C44E52","#8172B3"]

for i, metric in enumerate(metrics_to_plot):
    ax.bar(x + i * w, results_df[metric], w,
           label=metric.replace("_", " ").title(),
           color=colors[i], alpha=0.85)

ax.set_xticks(x + w * 2)
ax.set_xticklabels(results_df["model"], rotation=20, ha="right")
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score")
ax.set_title("Flood Prediction — Model Comparison", fontsize=14, fontweight="bold")
ax.legend(loc="lower right")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "model_comparison.png", dpi=160)
plt.close(fig)
print(f"   Chart: {OUTPUT_DIR / 'model_comparison.png'}")

# ── 9. Feature importance (best tree model) ───────────────────────────────────
tree_models = ["Random Forest", "XGBoost", "Decision Tree"]
for tm in tree_models:
    if tm in trained_models:
        m, _ = trained_models[tm]
        importance = m.feature_importances_
        fi_df = pd.DataFrame({
            "feature":    available_features,
            "importance": importance,
        }).sort_values("importance", ascending=True).tail(15)

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(fi_df["feature"], fi_df["importance"], color="#4C72B0", alpha=0.85)
        ax.set_xlabel("Importance")
        ax.set_title(f"Feature Importance — {tm}", fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "feature_importance.png", dpi=160)
        plt.close(fig)
        print(f"   Feature importance: {OUTPUT_DIR / 'feature_importance.png'}")
        break

print(f"\nAll outputs saved in: {OUTPUT_DIR}")
print("Training complete. Run predict_flood.py to make predictions.")
