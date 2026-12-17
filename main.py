"""
AI-Powered Customer Churn Intelligence System — CLI entry point.

Usage:
    python main.py --step all        # generate data, EDA, train, predict+explain+recommend
    python main.py --step data       # generate synthetic dataset only
    python main.py --step eda        # run EDA only
    python main.py --step train      # train model only
    python main.py --step pipeline   # run predictions + SHAP + LLM recommendations
"""
import argparse
import subprocess
import sys
import os

sys.path.insert(0, "src")


def step_data():
    subprocess.run([sys.executable, "data/generate_data.py"], check=True)


def step_eda():
    import pandas as pd
    from eda import run_eda
    run_eda(pd.read_csv("data/customers.csv"))


def step_train():
    import pandas as pd
    from train_model import train
    os.makedirs("outputs/models", exist_ok=True)
    train(pd.read_csv("data/customers.csv"))


def step_pipeline():
    from pipeline import run_pipeline, print_example
    report = run_pipeline()
    print_example(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Churn Intelligence System")
    parser.add_argument("--step", default="all",
                         choices=["all", "data", "eda", "train", "pipeline"])
    args = parser.parse_args()

    if args.step in ("all", "data"):
        step_data()
    if args.step in ("all", "eda"):
        step_eda()
    if args.step in ("all", "train"):
        step_train()
    if args.step in ("all", "pipeline"):
        step_pipeline()
