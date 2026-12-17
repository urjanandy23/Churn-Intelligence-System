"""Loads and cleans the IBM Telco Customer Churn dataset."""
import logging

import pandas as pd

log = logging.getLogger(__name__)

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
CATEGORICAL_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS
TARGET_COL = "Churn"
ID_COL = "customerID"


def load_telco(path, keep_id: bool = False) -> pd.DataFrame:
    """Reads the Telco CSV. Drops customerID unless keep_id=True; Churn becomes 0/1."""
    df = pd.read_csv(path)

    missing = [c for c in [ID_COL] + FEATURE_COLS + [TARGET_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"Telco CSV is missing required columns: {missing}")

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_blank = int(df["TotalCharges"].isna().sum())
    if n_blank:
        log.info("TotalCharges: filled %d blank value(s) with 0.0", n_blank)
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    unexpected = set(df[TARGET_COL].unique()) - {"Yes", "No"}
    assert not unexpected, f"Unexpected Churn values: {unexpected}"
    df[TARGET_COL] = df[TARGET_COL].map({"Yes": 1, "No": 0}).astype(int)

    if not keep_id:
        df = df.drop(columns=[ID_COL])
    return df
