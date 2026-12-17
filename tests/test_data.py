from pathlib import Path

import pandas as pd
import pytest

from src.data import load_telco

FIXTURE = Path(__file__).parent / "fixtures" / "telco_sample.csv"


def test_load_telco_cleans_fixture():
    df = load_telco(FIXTURE)
    assert len(df) == 6
    assert df["TotalCharges"].isna().sum() == 0
    assert (df["TotalCharges"] == 0.0).sum() == 1  # the blank value
    assert set(df["Churn"].unique()) == {0, 1}
    assert "customerID" not in df.columns


def test_missing_column_raises(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.read_csv(FIXTURE).drop(columns=["Contract"]).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="Contract"):
        load_telco(bad)
