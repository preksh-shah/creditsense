"""
explain.py — SHAP explainability analysis for the saved CreditSense model.
"""

import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path


PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).parent.parent / "models"
MODEL_PATH = MODELS_DIR / "creditsense.pkl"
PLOTS_DIR = MODELS_DIR


def load_test_data(bundle: dict) -> tuple[pd.DataFrame, pd.Series]:
    """Load features.csv and return X_test subset (20% holdout, same seed)."""
    from sklearn.model_selection import train_test_split

    path = PROCESSED_DIR / "features.csv"
    print(f"Loading feature matrix from {path}...")
    df = pd.read_csv(path, low_memory=False)
    y = df["loan_status"]
    drop = [c for c in ["loan_status", "id", "member_id", "url", "desc", "title"] if c in df.columns]
    X = df.drop(columns=drop)

    # Align columns to what the model was trained on
    feature_names = bundle["feature_names"]
    missing = [f for f in feature_names if f not in X.columns]
    for col in missing:
        X[col] = 0
    X = X[feature_names]

    _, X_test, _, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    return X_test, y_test


def run_shap(bundle: dict, X_test: pd.DataFrame) -> tuple:
    """Compute SHAP values using TreeExplainer."""
    model = bundle["model"]
    print("Running SHAP TreeExplainer...")
    explainer = shap.TreeExplainer(model)
    # Use a sample for speed if test set is large
    sample = X_test.iloc[:2000] if len(X_test) > 2000 else X_test
    shap_values = explainer.shap_values(sample)
    return explainer, shap_values, sample


def save_summary_plot(shap_values, X_sample: pd.DataFrame) -> None:
    """Save SHAP summary (beeswarm) plot."""
    out = PLOTS_DIR / "shap_summary_plot.png"
    print(f"Saving SHAP summary plot to {out}...")
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()


def save_waterfall_plot(explainer, shap_values, X_sample: pd.DataFrame) -> None:
    """Save SHAP waterfall plot for a single prediction (first row)."""
    out = PLOTS_DIR / "shap_waterfall_plot.png"
    print(f"Saving SHAP waterfall plot to {out}...")
    exp = shap.Explanation(
        values=shap_values[0],
        base_values=explainer.expected_value,
        data=X_sample.iloc[0].values,
        feature_names=X_sample.columns.tolist(),
    )
    shap.waterfall_plot(exp, show=False)
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()


def print_top_features(shap_values, feature_names: list, n: int = 5) -> None:
    """Print the top N features by mean absolute SHAP value."""
    mean_abs = np.abs(shap_values).mean(axis=0)
    importance = pd.Series(mean_abs, index=feature_names).sort_values(ascending=False)
    print(f"\nTop {n} most important features:")
    for i, (feat, val) in enumerate(importance.head(n).items(), 1):
        print(f"  {i}. {feat}  (mean |SHAP|: {val:.4f})")


if __name__ == "__main__":
    print(f"Loading model from {MODEL_PATH}...")
    bundle = joblib.load(MODEL_PATH)
    print(f"  Model type: {bundle['model_type']}")

    X_test, y_test = load_test_data(bundle)
    explainer, shap_values, X_sample = run_shap(bundle, X_test)

    save_summary_plot(shap_values, X_sample)
    save_waterfall_plot(explainer, shap_values, X_sample)
    print_top_features(shap_values, X_sample.columns.tolist())

    print("\nPhase 4 complete.")
