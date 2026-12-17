"""
Explains churn predictions with SHAP.

Churn reasons list ONLY features that push this customer's churn score UP
(positive SHAP for the churn class). Protective factors are never shown as reasons.
"""
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

import config
from src.data import CATEGORICAL_COLS, FEATURE_COLS, NUMERIC_COLS

log = logging.getLogger(__name__)

PRIMARY_DRIVER = {
    "Contract": "Contract", "tenure": "Tenure", "MonthlyCharges": "Charges",
    "TotalCharges": "Charges", "TechSupport": "Tech support",
    "PaymentMethod": "Payment method", "InternetService": "Internet service",
}


def feature_names(pipe) -> list[str]:
    ohe = pipe.named_steps["prep"].named_transformers_["cat"]
    return NUMERIC_COLS + list(ohe.get_feature_names_out(CATEGORICAL_COLS))


def _transform(pipe, X: pd.DataFrame) -> np.ndarray:
    Xt = pipe.named_steps["prep"].transform(X[FEATURE_COLS])
    return Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)


def churn_shap_values(pipe, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Returns (transformed X, SHAP values for the churn class) with shape (n, n_features)."""
    Xt = _transform(pipe, X)
    explainer = shap.TreeExplainer(pipe.named_steps["clf"])
    raw = explainer.shap_values(Xt)
    # Older SHAP returns a list per class; newer returns (n, features, classes).
    vals = np.asarray(raw[1]) if isinstance(raw, list) else np.asarray(raw)[..., 1]
    assert vals.shape == Xt.shape, f"Unexpected SHAP shape {vals.shape}, expected {Xt.shape}"

    base = np.asarray(explainer.expected_value).reshape(-1)[-1]
    proba = pipe.named_steps["clf"].predict_proba(Xt)[:, 1]
    gap = float(np.max(np.abs(base + vals.sum(axis=1) - proba)))
    if gap > 0.01:
        log.warning("SHAP additivity check: max gap %.4f between SHAP sum and probability", gap)
    return Xt, vals


def _split_name(feat: str) -> tuple[str, str | None]:
    """'Contract_Month-to-month' -> ('Contract', 'Month-to-month'); numerics -> (feat, None)."""
    if feat in NUMERIC_COLS:
        return feat, None
    col, _, cat = feat.partition("_")
    return col, cat


def _describe(feat: str, customer: pd.Series) -> str | None:
    """Plain-English reason using the customer's own value. None = not applicable to them."""
    col, cat = _split_name(feat)
    if cat is not None and str(customer[col]) != cat:
        return None  # one-hot column is 0 for this customer
    if col == "tenure":
        n = int(customer["tenure"])
        months = f"{n} month" if n == 1 else f"{n} months"
        return f"Only {months} as a customer" if n <= 12 else f"Tenure of {months}"
    if col == "MonthlyCharges":
        return f"Monthly charge of ${customer['MonthlyCharges']:.2f}"
    if col == "TotalCharges":
        return f"Lifetime spend of ${customer['TotalCharges']:.2f}"
    if col == "SeniorCitizen":
        return "Senior citizen" if int(customer["SeniorCitizen"]) == 1 else None
    if col == "Contract":
        return "On a month-to-month contract" if cat == "Month-to-month" else f"On a {cat} contract"
    if feat == "InternetService_Fiber optic":
        return "Fiber optic internet service"
    if feat == "TechSupport_No":
        return "No tech support add-on"
    if feat == "OnlineSecurity_No":
        return "No online security add-on"
    if feat == "PaymentMethod_Electronic check":
        return "Pays by electronic check"
    if feat == "PaperlessBilling_Yes":
        return "Paperless billing enabled"
    return f"{col}: {cat} increases churn risk"


def reasons_from_shap(names: list[str], shap_row, customer: pd.Series,
                      top_n: int = 3) -> tuple[list[str], str]:
    """Top risk-increasing reasons (positive SHAP only, never padded) and the primary driver."""
    positive = sorted(((v, f) for f, v in zip(names, shap_row) if v > 0), reverse=True)
    reasons, first_feat = [], None
    for _, feat in positive:
        text = _describe(feat, customer)
        if text is None:
            continue
        reasons.append(text)
        first_feat = first_feat or feat
        if len(reasons) == top_n:
            break
    driver = "None" if first_feat is None else PRIMARY_DRIVER.get(_split_name(first_feat)[0], "Other")
    return reasons, driver


def save_global_outputs(pipe, X_test: pd.DataFrame) -> None:
    """SHAP summary plot and mean |SHAP| table from 300 test rows."""
    sample = X_test.sample(min(300, len(X_test)), random_state=config.RANDOM_STATE)
    Xt, vals = churn_shap_values(pipe, sample)
    names = feature_names(pipe)

    config.EDA_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure()
    shap.summary_plot(vals, Xt, feature_names=names, show=False)
    plt.tight_layout()
    plt.savefig(config.EDA_DIR / "shap_summary.png", dpi=120, bbox_inches="tight")
    plt.close()

    config.REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    (pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(vals).mean(axis=0)})
       .sort_values("mean_abs_shap", ascending=False)
       .to_csv(config.REPORT_PATH.parent / "global_importance.csv", index=False))
    log.info("Saved SHAP summary plot and global_importance.csv")
