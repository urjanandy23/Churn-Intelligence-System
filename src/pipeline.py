"""
End-to-end scoring:
1. Load Telco data -> 2. Load verified model (or retrain) -> 3. Score all customers
4. Explain the top 50 with SHAP -> 5. Recommend an action -> 6. Write sanitised CSV reports
"""
import logging

import pandas as pd

import config
from src.data import FEATURE_COLS, load_telco
from src.eda import tenure_bucket
from src.explain import churn_shap_values, feature_names, reasons_from_shap, save_global_outputs
from src.recommend import generate_recommendation
from src.train_model import load_or_train, split

log = logging.getLogger(__name__)

TOP_N = 50
FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Prefixes string cells that a spreadsheet could execute as a formula with a single quote."""
    def fix(v):
        return "'" + v if isinstance(v, str) and v.startswith(FORMULA_PREFIXES) else v
    return df.apply(lambda col: col.map(fix) if col.dtype == object else col)


def segment_summary(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(tenure_bucket=tenure_bucket(df["tenure"]).astype(str),
                   churn_revenue=df["MonthlyCharges"].where(df["Churn"] == 1, 0.0))
    parts = []
    for seg in ["Contract", "InternetService", "PaymentMethod", "tenure_bucket"]:
        g = df.groupby(seg).agg(customers=("Churn", "size"), churned=("Churn", "sum"),
                                avg_monthly_charges=("MonthlyCharges", "mean"),
                                revenue_at_risk=("churn_revenue", "sum")).reset_index()
        g["churn_rate"] = g["churned"] / g["customers"]
        parts.append(g.rename(columns={seg: "segment"}).assign(segment_type=seg, basis="actual_churn_all_customers"))
    out = pd.concat(parts, ignore_index=True)
    out = out[["segment_type", "segment", "customers", "churned", "churn_rate",
               "avg_monthly_charges", "revenue_at_risk", "basis"]]
    return out.round({"churn_rate": 4, "avg_monthly_charges": 2, "revenue_at_risk": 2})


def run_pipeline(report_path=config.REPORT_PATH, segments_path=config.SEGMENTS_PATH) -> pd.DataFrame:
    df = load_telco(config.RAW_DATA_PATH, keep_id=True)
    pipe = load_or_train(df)

    # Score only the held-out test split (same split as training) so probabilities are out-of-sample.
    _, X_test, _, _ = split(df)
    assert len(X_test) == int(round(0.2 * len(df))), \
        f"Test split has {len(X_test)} rows, expected {int(round(0.2 * len(df)))}"
    test_df = df.loc[X_test.index].copy()
    test_df["churn_probability"] = pipe.predict_proba(test_df[FEATURE_COLS])[:, 1]
    risky = test_df.sort_values("churn_probability", ascending=False).head(TOP_N)
    _, shap_vals = churn_shap_values(pipe, risky)
    names = feature_names(pipe)

    rows = []
    for (_, cust), shap_row in zip(risky.iterrows(), shap_vals):
        reasons, driver = reasons_from_shap(names, shap_row, cust)
        text, source = generate_recommendation(cust, cust["churn_probability"], reasons)
        rows.append({
            "customer_id": cust["customerID"],
            "churn_probability": round(float(cust["churn_probability"]), 4),
            "actual_churn": "Yes" if cust["Churn"] == 1 else "No",
            "contract": cust["Contract"],
            "tenure": int(cust["tenure"]),
            "monthly_charges": cust["MonthlyCharges"],
            "reason_1": reasons[0] if len(reasons) > 0 else "",
            "reason_2": reasons[1] if len(reasons) > 1 else "",
            "reason_3": reasons[2] if len(reasons) > 2 else "",
            "primary_driver": driver,
            "recommendation": text,
            "recommendation_source": source,
            "evaluation_split": "test",
        })
    report = pd.DataFrame(rows)

    for path in (report_path, segments_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    sanitize_csv(report).to_csv(report_path, index=False)
    sanitize_csv(segment_summary(df)).to_csv(segments_path, index=False)
    log.info("Saved %s and %s", report_path, segments_path)

    save_global_outputs(pipe, X_test)
    return report


def print_example(report: pd.DataFrame) -> None:
    r = report.iloc[0]
    print("\nCustomer ID:", r["customer_id"])
    print(f"Churn Probability: {r['churn_probability']:.0%}")
    print("Main Reasons:")
    for reason in [r["reason_1"], r["reason_2"], r["reason_3"]]:
        if reason:
            print(f"- {reason}")
    print(f"\nRecommendation ({r['recommendation_source']}): \"{r['recommendation']}\"")
