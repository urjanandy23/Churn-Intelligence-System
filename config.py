"""Central paths and settings. All paths are absolute, built from the repo root."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

RAW_DATA_PATH = ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_PATH = ROOT / "outputs" / "models" / "churn_model.joblib"
MODEL_META_PATH = ROOT / "outputs" / "models" / "model_metadata.json"
METRICS_PATH = ROOT / "outputs" / "metrics" / "metrics.json"
REPORT_PATH = ROOT / "outputs" / "predictions" / "churn_report.csv"
SEGMENTS_PATH = ROOT / "outputs" / "predictions" / "segment_summary.csv"
EDA_DIR = ROOT / "outputs" / "eda"

LLM_MODEL = os.environ.get("CHURN_LLM_MODEL", "claude-haiku-5-5")
LLM_TIMEOUT_SECONDS = 20
LLM_MAX_RETRIES = 2
RANDOM_STATE = 42
