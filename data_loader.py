"""
data_loader.py — Load, clean, and save raw Lending Club loan data.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder


RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"


def load_raw_data(filename: str = "loan.csv") -> pd.DataFrame:
    """Load raw CSV from data/raw/."""
    path = RAW_DIR / filename
    print(f"Loading data from {path}...")
    df = pd.read_csv(path, low_memory=False)
    print(f"  Loaded {len(df):,} rows × {df.shape[1]} columns")
    return df


def drop_high_null_columns(df: pd.DataFrame, threshold: float = 0.30) -> pd.DataFrame:
    """Drop columns where missing values exceed `threshold` fraction."""
    null_frac = df.isnull().mean()
    cols_to_drop = null_frac[null_frac > threshold].index.tolist()
    print(f"Dropping {len(cols_to_drop)} columns with >{threshold*100:.0f}% nulls...")
    return df.drop(columns=cols_to_drop)


def filter_loan_status(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only rows with a clear default / fully paid outcome and encode as binary."""
    print("Filtering loan_status to binary target...")
    keep = {"Fully Paid", "Charged Off", "Default"}
    df = df[df["loan_status"].isin(keep)].copy()
    df["loan_status"] = df["loan_status"].apply(lambda x: 0 if x == "Fully Paid" else 1)
    print(f"  Remaining rows: {len(df):,}  (1=default: {df['loan_status'].mean():.1%})")
    return df


def fill_nulls(df: pd.DataFrame) -> pd.DataFrame:
    """Fill remaining nulls: median for numeric, mode for categorical."""
    print("Filling remaining nulls...")
    for col in df.columns:
        if df[col].isnull().any():
            if df[col].dtype in [np.float64, np.int64, float, int]:
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode object columns (excluding loan_status)."""
    print("Encoding categorical variables...")
    le = LabelEncoder()
    for col in df.select_dtypes(include="object").columns:
        df[col] = le.fit_transform(df[col].astype(str))
    return df


def extract_issue_year(df: pd.DataFrame) -> pd.DataFrame:
    """Parse issue_d into an integer year column for macro variable merging."""
    if "issue_d" in df.columns:
        df["issue_year"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce").dt.year
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Full cleaning pipeline."""
    df = drop_high_null_columns(df)
    df = filter_loan_status(df)
    df = extract_issue_year(df)
    df = fill_nulls(df)
    df = encode_categoricals(df)
    return df


def save(df: pd.DataFrame, filename: str = "cleaned.csv") -> Path:
    """Save cleaned DataFrame to data/processed/."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / filename
    df.to_csv(out, index=False)
    print(f"Saved cleaned data to {out}  ({len(df):,} rows)")
    return out


if __name__ == "__main__":
    df = load_raw_data()
    df = clean(df)
    save(df)
    print("Phase 1 complete.")
