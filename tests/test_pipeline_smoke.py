import pandas as pd
import pytest

import config
from src.pipeline import run_pipeline

REQUIRED = ["customer_id", "churn_probability", "actual_churn", "contract", "tenure",
            "monthly_charges", "reason_1", "reason_2", "reason_3", "primary_driver",
            "recommendation", "recommendation_source", "evaluation_split"]


@pytest.mark.skipif(not config.RAW_DATA_PATH.exists(), reason="Telco CSV not downloaded")
def test_pipeline_writes_top_50(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    report_path, seg_path = tmp_path / "report.csv", tmp_path / "segments.csv"
    run_pipeline(report_path=report_path, segments_path=seg_path)
    report = pd.read_csv(report_path)
    assert len(report) == 50
    assert list(report.columns) == REQUIRED
    assert (report["evaluation_split"] == "test").all()
    segments = pd.read_csv(seg_path)
    assert (segments["basis"] == "actual_churn_all_customers").all()
