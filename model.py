"""
model.py — Train, evaluate, and save the loan default prediction model.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier


PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).parent.parent / "models"
MODEL_PATH = MODELS_DIR / "creditsense.pkl"

# Columns to drop before training (non-predictive IDs and the target itself)
DROP_COLS = ["loan_status", "id", "member_id", "url", "desc", "title"]


def load_features() -> tuple[pd.DataFrame, pd.Series]:
    """Load feature matrix and split into X, y."""
    path = PROCESSED_DIR / "features.csv"
    print(f"Loading features from {path}...")
    df = pd.read_csv(path, low_memory=False)
    y = df["loan_status"]
    drop = [c for c in DROP_COLS if c in df.columns]
    X = df.drop(columns=drop)
    print(f"  X shape: {X.shape}  |  default rate: {y.mean():.1%}")
    return X, y


def split_and_resample(X: pd.DataFrame, y: pd.Series):
    """Train/test split then SMOTE on training set."""
    print("Splitting 80/20 and applying SMOTE to training set...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print(f"  Train after SMOTE: {X_train_res.shape[0]:,} rows  |  default rate: {y_train_res.mean():.1%}")
    return X_train_res, X_test, y_train_res, y_test


def evaluate(name: str, model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute and print evaluation metrics for a model."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    metrics = {
        "Model": name,
        "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1": round(f1_score(y_test, y_pred, zero_division=0), 4),
    }
    cm = confusion_matrix(y_test, y_pred)
    print(f"\n--- {name} ---")
    for k, v in metrics.items():
        if k != "Model":
            print(f"  {k}: {v}")
    print(f"  Confusion matrix:\n{cm}")
    return metrics


def print_comparison(results: list[dict]) -> None:
    """Print a side-by-side comparison table."""
    df = pd.DataFrame(results).set_index("Model")
    print("\n=== Model Comparison ===")
    print(df.to_string())


def train() -> None:
    """Full training pipeline."""
    X, y = load_features()
    X_train, X_test, y_train, y_test = split_and_resample(X, y)

    # Logistic Regression baseline (needs scaling)
    print("\nTraining Logistic Regression (baseline)...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    lr = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
    lr.fit(X_train_scaled, y_train)

    # XGBoost main model
    print("Training XGBoost...")
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    xgb.fit(X_train, y_train)

    # Evaluate
    lr_metrics = evaluate("Logistic Regression", lr, X_test_scaled, y_test)
    xgb_metrics = evaluate("XGBoost", xgb, X_test, y_test)
    print_comparison([lr_metrics, xgb_metrics])

    # Save the better model by ROC-AUC (typically XGBoost)
    best_model = xgb if xgb_metrics["ROC-AUC"] >= lr_metrics["ROC-AUC"] else lr
    best_name = "XGBoost" if best_model is xgb else "Logistic Regression"
    print(f"\nBest model: {best_name}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    # Save model bundle: model + feature names (+ scaler for LR)
    bundle = {
        "model": best_model,
        "feature_names": list(X.columns),
        "scaler": scaler if best_model is lr else None,
        "model_type": best_name,
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    train()
    print("Phase 3 complete.")
