import pandas as pd

from src import recommend

CUSTOMER = pd.Series({"tenure": 3, "MonthlyCharges": 80.0, "Contract": "Month-to-month",
                      "TechSupport": "No", "OnlineSecurity": "No",
                      "InternetService": "Fiber optic", "PaymentMethod": "Electronic check"})


def test_rule_based_month_to_month(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    text, source = recommend.generate_recommendation(CUSTOMER, 0.85, ["On a month-to-month contract"])
    assert source == "rule_based"
    assert "annual-contract" in text
    assert "Immediate outreach" in text


def test_llm_exception_falls_back(monkeypatch):
    class Boom:
        class messages:
            @staticmethod
            def create(**kwargs):
                raise TimeoutError("simulated")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-real-key")
    monkeypatch.setattr(recommend, "_get_client", lambda: Boom())
    text, source = recommend.generate_recommendation(CUSTOMER, 0.5, ["x"])
    assert source == "rule_based"
    assert text


def test_empty_reasons_still_returns_text(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    text, _ = recommend.generate_recommendation(CUSTOMER, 0.2, [])
    assert text.endswith("Routine engagement campaign.")
