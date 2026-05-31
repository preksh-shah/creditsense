"""
features.py — Feature engineering including Gulf region macro variables.
"""

import pandas as pd
import numpy as np
from pathlib import Path


PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"

# Hardcoded Gulf macro lookup tables (year → value)
OIL_PRICE = {
    2007: 72.4, 2008: 99.7, 2009: 61.9, 2010: 79.5, 2011: 111.3,
    2012: 111.7, 2013: 108.7, 2014: 98.9, 2015: 52.4, 2016: 44.0,
    2017: 54.7, 2018: 71.3, 2019: 64.4, 2020: 41.8, 2021: 70.9,
    2022: 100.9, 2023: 82.5, 2024: 80.0,
}

GCC_INTEREST_RATE = {
    2007: 5.5, 2008: 3.0, 2009: 0.25, 2010: 0.25, 2011: 0.25,
    2012: 0.25, 2013: 0.25, 2014: 0.25, 2015: 0.50, 2016: 0.75,
    2017: 1.50, 2018: 2.50, 2019: 1.75, 2020: 0.25, 2021: 0.25,
    2022: 4.50, 2023: 5.50, 2024: 5.25,
}

USD_QAR_RATE = {
    2007: 3.64, 2008: 3.64, 2009: 3.64, 2010: 3.64, 2011: 3.64,
    2012: 3.64, 2013: 3.64, 2014: 3.64, 2015: 3.64, 2016: 3.64,
    2017: 3.65, 2018: 3.65, 2019: 3.64, 2020: 3.64, 2021: 3.64,
    2022: 3.64, 2023: 3.64, 2024: 3.64,
}


def add_macro_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Merge Gulf macro variables using issue_year."""
    print("Adding Gulf macro variables...")
    df["oil_price_usd"] = df["issue_year"].map(OIL_PRICE).fillna(OIL_PRICE[2018])
    df["gcc_interest_rate"] = df["issue_year"].map(GCC_INTEREST_RATE).fillna(GCC_INTEREST_RATE[2018])
    df["usd_qar_rate"] = df["issue_year"].map(USD_QAR_RATE).fillna(USD_QAR_RATE[2018])
    return df


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create financial ratio features."""
    print("Engineering financial ratio features...")

    loan_col = "loan_amnt" if "loan_amnt" in df.columns else None
    funded_col = "funded_amnt" if "funded_amnt" in df.columns else None
    income_col = "annual_inc" if "annual_inc" in df.columns else None
    revol_bal_col = "revol_bal" if "revol_bal" in df.columns else None
    revol_util_col = "revol_util" if "revol_util" in df.columns else None

    if loan_col and income_col:
        df["debt_to_income"] = df[loan_col] / df[income_col].replace(0, np.nan)
        df["debt_to_income"] = df["debt_to_income"].fillna(df["debt_to_income"].median())

    if funded_col and income_col:
        df["loan_to_income_ratio"] = df[funded_col] / df[income_col].replace(0, np.nan)
        df["loan_to_income_ratio"] = df["loan_to_income_ratio"].fillna(df["loan_to_income_ratio"].median())

    # Use existing revol_util column if present; otherwise compute from bal/limit
    if revol_util_col in df.columns:
        df["credit_utilization"] = df[revol_util_col] / 100.0
    elif revol_bal_col and "revol_lim" in df.columns:
        df["credit_utilization"] = df[revol_bal_col] / df["revol_lim"].replace(0, np.nan)
        df["credit_utilization"] = df["credit_utilization"].fillna(df["credit_utilization"].median())

    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run full feature engineering pipeline."""
    df = add_macro_variables(df)
    df = add_engineered_features(df)
    return df


def save(df: pd.DataFrame, filename: str = "features.csv") -> Path:
    """Save feature matrix to data/processed/."""
    out = PROCESSED_DIR / filename
    df.to_csv(out, index=False)
    print(f"Saved feature matrix to {out}  ({len(df):,} rows × {df.shape[1]} cols)")
    return out


if __name__ == "__main__":
    cleaned_path = PROCESSED_DIR / "cleaned.csv"
    print(f"Loading cleaned data from {cleaned_path}...")
    df = pd.read_csv(cleaned_path, low_memory=False)
    df = build_features(df)
    save(df)
    print("Phase 2 complete.")
