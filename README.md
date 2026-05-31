# CreditSense

A Gulf-region loan default prediction model with an interactive Streamlit dashboard.

## Install

```bash
pip install -r requirements.txt
```

## Run the pipeline

```bash
# 1. Place raw Lending Club CSV at data/raw/loan.csv, then:
python src/data_loader.py   # clean data → data/processed/cleaned.csv
python src/features.py      # feature engineering → data/processed/features.csv
python src/model.py         # train & save → models/creditsense.pkl
python src/explain.py       # SHAP plots → models/shap_*.png
```

## Launch the dashboard

```bash
streamlit run app/dashboard.py
```

## About

CreditSense was built to predict loan default probabilities for Gulf Cooperation Council (GCC) borrowers by enriching standard financial variables with regional macroeconomic signals — Brent crude oil prices, GCC base interest rates, and USD/QAR exchange rates. These indicators are especially relevant in the Gulf, where oil revenues drive fiscal policy and consumer credit conditions.

The project was developed as part of a dual-major program in Informatics and Managerial Economics, informed by experience from a CBQ (Commercial Bank of Qatar) banking internship. The model compares a Logistic Regression baseline against an XGBoost classifier, selects the better performer by ROC-AUC, and exposes SHAP-based explanations in both static plots and an interactive dashboard.
