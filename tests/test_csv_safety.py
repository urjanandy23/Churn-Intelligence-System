import pandas as pd

from src.pipeline import sanitize_csv


def test_formula_cells_prefixed():
    df = pd.DataFrame({"a": ["=1+1", "+x", "-y", "@z", "\tt", "safe"], "n": [1, 2, 3, 4, 5, 6]})
    out = sanitize_csv(df)
    assert out["a"].tolist() == ["'=1+1", "'+x", "'-y", "'@z", "'\tt", "safe"]
    assert out["n"].tolist() == [1, 2, 3, 4, 5, 6]
