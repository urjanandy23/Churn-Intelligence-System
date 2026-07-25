"""Exploratory Data Analysis: saves 4 charts to outputs/eda/ and prints a summary."""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

OUT = "outputs/eda"
os.makedirs(OUT, exist_ok=True)
sns.set_style("whitegrid")


def run_eda(df: pd.DataFrame) -> None:
    print("\n=== CHURN OVERVIEW ===")
    print(f"Rows: {len(df)} | Churn rate: {df['churn'].mean():.1%}")
    print(df.groupby("contract_type")["churn"].mean().round(3))

    # 1. Churn rate by contract type
    fig, ax = plt.subplots(figsize=(6, 4))
    df.groupby("contract_type")["churn"].mean().sort_values().plot(kind="barh", ax=ax, color="#4C72B0")
    ax.set_xlabel("Churn rate")
    ax.set_title("Churn Rate by Contract Type")
    fig.tight_layout()
    fig.savefig(f"{OUT}/churn_by_contract.png", dpi=120)
    plt.close(fig)

    # 2. Usage change distribution by churn
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=df, x="churn", y="usage_change_pct", ax=ax)
    ax.set_xticklabels(["Stayed", "Churned"])
    ax.set_title("Usage Change % by Churn Outcome")
    fig.tight_layout()
    fig.savefig(f"{OUT}/usage_change_by_churn.png", dpi=120)
    plt.close(fig)

    # 3. Complaints vs churn rate
    fig, ax = plt.subplots(figsize=(6, 4))
    df.groupby("num_complaints_60d")["churn"].mean().plot(kind="bar", ax=ax, color="#C44E52")
    ax.set_ylabel("Churn rate")
    ax.set_title("Churn Rate vs Complaints (last 60 days)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/churn_by_complaints.png", dpi=120)
    plt.close(fig)

    # 4. Correlation heatmap
    num_cols = ["tenure_months", "monthly_charges", "total_charges", "usage_change_pct",
                "num_complaints_60d", "support_calls", "satisfaction_score", "churn"]
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(f"{OUT}/correlation_heatmap.png", dpi=120)
    plt.close(fig)

    print(f"Saved 4 charts to {OUT}/")


if __name__ == "__main__":
    data = pd.read_csv("data/customers.csv")
    run_eda(data)
