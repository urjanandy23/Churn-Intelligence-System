"""
Generates a realistic synthetic telecom customer dataset for churn modeling.
Run once to create data/customers.csv (1500 customers).
Swap this out for a real dataset (e.g. Kaggle Telco Customer Churn) by keeping
the same column names, or by editing src/train_model.py's FEATURE_COLS.
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 1500

contract_types = np.random.choice(["Month-to-month", "One year", "Two year"], N, p=[0.55, 0.25, 0.20])
payment_methods = np.random.choice(
    ["Electronic check", "Mailed check", "Bank transfer", "Credit card"], N
)

tenure_months = np.random.randint(1, 72, N)
monthly_charges = np.round(np.random.normal(70, 25, N).clip(20, 150), 2)
price_increase_flag = np.random.choice([0, 1], N, p=[0.65, 0.35])
usage_change_pct = np.round(np.random.normal(-5, 25, N), 1)  # negative = usage dropped
num_complaints_60d = np.random.poisson(0.8, N)
support_calls = np.random.poisson(1.5, N)
satisfaction_score = np.random.randint(1, 6, N)  # 1 (unhappy) - 5 (happy)
total_charges = np.round(monthly_charges * tenure_months * np.random.uniform(0.9, 1.05, N), 2)

# Latent churn probability driven by realistic business signals
logit = (
    -1.2
    + 0.9 * (contract_types == "Month-to-month")
    + 0.03 * -usage_change_pct         # bigger usage drop -> higher churn
    + 0.35 * num_complaints_60d
    + 0.6 * price_increase_flag
    - 0.35 * satisfaction_score
    + 0.15 * support_calls
    - 0.015 * tenure_months
)
prob = 1 / (1 + np.exp(-logit))
churn = np.random.binomial(1, prob.clip(0.02, 0.95))

df = pd.DataFrame({
    "customer_id": np.arange(40001, 40001 + N),
    "tenure_months": tenure_months,
    "contract_type": contract_types,
    "payment_method": payment_methods,
    "monthly_charges": monthly_charges,
    "total_charges": total_charges,
    "price_increase_flag": price_increase_flag,
    "usage_change_pct": usage_change_pct,
    "num_complaints_60d": num_complaints_60d,
    "support_calls": support_calls,
    "satisfaction_score": satisfaction_score,
    "churn": churn,
})

df.to_csv("data/customers.csv", index=False)
print(f"Saved data/customers.csv -> {df.shape[0]} rows, churn rate = {df['churn'].mean():.1%}")
