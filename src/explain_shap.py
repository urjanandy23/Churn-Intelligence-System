"""
Explains individual churn predictions using SHAP.
Produces a human-readable list of top drivers per customer, plus a
global feature-importance summary plot for the README/portfolio.

Requires: pip install shap  (see requirements.txt)
"""
import os
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from train_model import FEATURE_COLS, NUM_COLS, CAT_COLS, MODEL_PATH

OUT = "outputs/eda"
os.makedirs(OUT, exist_ok=True)


def _feature_names(pipe) -> list[str]:
    ohe = pipe.named_steps["prep"].named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(CAT_COLS))
    return NUM_COLS + cat_names


def get_explainer(pipe):
    """Builds a SHAP TreeExplainer for the trained RandomForest step."""
    return shap.TreeExplainer(pipe.named_steps["clf"])


def top_reasons_for_customer(pipe, explainer, row: pd.DataFrame, top_n: int = 3) -> list[str]:
    """Returns the top_n human-readable reasons driving this customer's churn score."""
    X_transformed = pipe.named_steps["prep"].transform(row[FEATURE_COLS])
    shap_values = explainer.shap_values(X_transformed)
    # shap_values shape for binary RF: (n_samples, n_features, 2) or list[class] -> take churn class (1)
    vals = shap_values[..., 1] if np.ndim(shap_values) == 3 else shap_values[1]
    vals = np.array(vals).reshape(-1)

    names = _feature_names(pipe)
    contrib = sorted(zip(names, vals), key=lambda t: abs(t[1]), reverse=True)[:top_n]

    reasons = []
    r = row.iloc[0]
    for feat, val in contrib:
        direction = "increases" if val > 0 else "decreases"
        reasons.append(_describe_feature(feat, r, direction))
    return reasons


def _describe_feature(feat: str, r: pd.Series, direction: str) -> str:
    """Turns a raw feature + SHAP direction into a plain-English business reason."""
    mapping = {
        "usage_change_pct": f"Usage changed by {r['usage_change_pct']:.0f}% ({direction} churn risk)",
        "num_complaints_60d": f"{int(r['num_complaints_60d'])} complaint(s) in the last 60 days",
        "price_increase_flag": "Recent price increase" if r["price_increase_flag"] else "No recent price increase",
        "satisfaction_score": f"Satisfaction score of {int(r['satisfaction_score'])}/5",
        "support_calls": f"{int(r['support_calls'])} support call(s) logged",
        "tenure_months": f"Tenure of {int(r['tenure_months'])} months",
        "monthly_charges": f"Monthly charge of ${r['monthly_charges']:.2f}",
        "total_charges": f"Lifetime spend of ${r['total_charges']:.2f}",
    }
    if feat in mapping:
        return mapping[feat]
    if feat.startswith("contract_type_"):
        return f"Contract type: {feat.replace('contract_type_', '')}"
    if feat.startswith("payment_method_"):
        return f"Payment method: {feat.replace('payment_method_', '')}"
    return f"{feat} {direction} churn risk"


def save_global_importance_plot(pipe, X_sample: pd.DataFrame) -> None:
    """Saves a SHAP summary (beeswarm) plot for the whole model — great for a portfolio README."""
    explainer = get_explainer(pipe)
    X_transformed = pipe.named_steps["prep"].transform(X_sample[FEATURE_COLS])
    shap_values = explainer.shap_values(X_transformed)
    vals = shap_values[..., 1] if np.ndim(shap_values) == 3 else shap_values[1]

    plt.figure()
    shap.summary_plot(vals, X_transformed, feature_names=_feature_names(pipe), show=False)
    plt.tight_layout()
    plt.savefig(f"{OUT}/shap_summary.png", dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved SHAP summary plot -> {OUT}/shap_summary.png")


if __name__ == "__main__":
    df = pd.read_csv("data/customers.csv")
    pipe = joblib.load(MODEL_PATH)
    explainer = get_explainer(pipe)

    sample = df.sample(200, random_state=1)
    save_global_importance_plot(pipe, sample)

    one_customer = df.sample(1, random_state=7)
    reasons = top_reasons_for_customer(pipe, explainer, one_customer)
    print(f"\nCustomer {int(one_customer['customer_id'].iloc[0])} top reasons:")
    for r in reasons:
        print(" -", r)
