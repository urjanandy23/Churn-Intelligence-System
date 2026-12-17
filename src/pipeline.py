"""
End-to-end pipeline:
1. Load data -> 2. Train (or load) model -> 3. Predict churn probabilities
4. Explain each prediction with SHAP -> 5. Generate an LLM retention recommendation
6. Save outputs/predictions/churn_report.csv for Power BI / Tableau
"""
import os
import sys
import joblib
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from train_model import FEATURE_COLS, MODEL_PATH, build_pipeline, train
from explain_shap import get_explainer, top_reasons_for_customer, save_global_importance_plot
from recommend_llm import generate_recommendation

DATA_PATH = "data/customers.csv"
REPORT_PATH = "outputs/predictions/churn_report.csv"


def load_or_train_model(df: pd.DataFrame):
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    pipe, _ = train(df)
    return pipe


def run_pipeline(top_n_risky: int = 10) -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    pipe = load_or_train_model(df)
    explainer = get_explainer(pipe)

    df["churn_probability"] = pipe.predict_proba(df[FEATURE_COLS])[:, 1]
    risky = df.sort_values("churn_probability", ascending=False).head(top_n_risky)

    rows = []
    for _, cust in risky.iterrows():
        one = pd.DataFrame([cust])
        reasons = top_reasons_for_customer(pipe, explainer, one)
        recommendation = generate_recommendation(
            int(cust["customer_id"]), cust["churn_probability"], reasons
        )
        rows.append({
            "customer_id": int(cust["customer_id"]),
            "churn_probability": round(cust["churn_probability"], 4),
            "reason_1": reasons[0] if len(reasons) > 0 else "",
            "reason_2": reasons[1] if len(reasons) > 1 else "",
            "reason_3": reasons[2] if len(reasons) > 2 else "",
            "ai_recommendation": recommendation,
        })

    report = pd.DataFrame(rows)
    os.makedirs("outputs/predictions", exist_ok=True)
    report.to_csv(REPORT_PATH, index=False)
    print(f"Saved churn intelligence report -> {REPORT_PATH}")

    # Global SHAP plot for the portfolio README
    save_global_importance_plot(pipe, df.sample(min(200, len(df)), random_state=1))

    return report


def print_example(report: pd.DataFrame) -> None:
    """Pretty-prints the top customer in the exact format from the project brief."""
    r = report.iloc[0]
    print("\nCustomer ID:", r["customer_id"])
    print(f"Churn Probability: {r['churn_probability']:.0%}")
    print("Main Reasons:")
    for reason in [r["reason_1"], r["reason_2"], r["reason_3"]]:
        if reason:
            print(f"- {reason}")
    print(f"\nAI Recommendation: \"{r['ai_recommendation']}\"")


if __name__ == "__main__":
    report = run_pipeline()
    print_example(report)
