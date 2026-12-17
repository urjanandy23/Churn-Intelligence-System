"""Exploratory Data Analysis on the Telco data: saves 4 charts to outputs/eda/."""
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import config

log = logging.getLogger(__name__)
sns.set_style("whitegrid")

TENURE_BINS = [-1, 12, 24, 48, float("inf")]
TENURE_LABELS = ["0-12", "13-24", "25-48", "49+"]


def tenure_bucket(tenure: pd.Series) -> pd.Series:
    return pd.cut(tenure, bins=TENURE_BINS, labels=TENURE_LABELS)


def _bar(rates: pd.Series, title: str, xlabel: str, filename: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    rates.plot(kind="bar", ax=ax, color="#4C72B0")
    ax.set_ylabel("Churn rate")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(config.EDA_DIR / filename, dpi=120)
    plt.close(fig)


def run_eda(df: pd.DataFrame) -> None:
    config.EDA_DIR.mkdir(parents=True, exist_ok=True)
    log.info("Rows: %d | churn rate: %.1f%%", len(df), 100 * df["Churn"].mean())

    _bar(df.groupby("Contract")["Churn"].mean().sort_values(),
         "Churn Rate by Contract Type", "Contract", "churn_by_contract.png")
    _bar(df.groupby(tenure_bucket(df["tenure"]), observed=False)["Churn"].mean(),
         "Churn Rate by Tenure (months)", "Tenure bucket (months)", "churn_by_tenure_bucket.png")
    _bar(df.groupby("InternetService")["Churn"].mean().sort_values(),
         "Churn Rate by Internet Service", "Internet service", "churn_by_internet_service.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(x=df["Churn"].map({0: "Stayed", 1: "Churned"}), y=df["MonthlyCharges"], ax=ax,
                order=["Stayed", "Churned"])
    ax.set_xlabel("Outcome")
    ax.set_title("Monthly Charges by Churn Outcome")
    fig.tight_layout()
    fig.savefig(config.EDA_DIR / "monthly_charges_by_churn.png", dpi=120)
    plt.close(fig)

    log.info("Saved 4 charts to %s", config.EDA_DIR)
