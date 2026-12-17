"""
AI-Powered Customer Churn Intelligence System — CLI entry point.

Usage:
    python main.py --step all        # EDA, train, pipeline
    python main.py --step eda        # EDA charts only
    python main.py --step train      # train and evaluate the model
    python main.py --step pipeline   # score, explain, recommend, write reports
    python main.py --step test       # run the test suite
"""
import argparse
import logging
import subprocess
import sys
from pathlib import Path

import config


def _load():
    from src.data import load_telco
    if not config.RAW_DATA_PATH.exists():
        sys.exit(f"Missing dataset: {config.RAW_DATA_PATH}\nSee data/README.md for download steps.")
    return load_telco(config.RAW_DATA_PATH)


def step_eda():
    from src.eda import run_eda
    run_eda(_load())


def step_train():
    from src.train_model import train
    train(_load())


def step_pipeline():
    if not config.RAW_DATA_PATH.exists():
        sys.exit(f"Missing dataset: {config.RAW_DATA_PATH}\nSee data/README.md for download steps.")
    from src.pipeline import print_example, run_pipeline
    print_example(run_pipeline())


def step_test():
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q"], cwd=Path(__file__).resolve().parent))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Churn Intelligence System")
    parser.add_argument("--step", default="all", choices=["all", "eda", "train", "pipeline", "test"])
    args = parser.parse_args()

    if args.step == "test":
        step_test()
    if args.step in ("all", "eda"):
        step_eda()
    if args.step in ("all", "train"):
        step_train()
    if args.step in ("all", "pipeline"):
        step_pipeline()
