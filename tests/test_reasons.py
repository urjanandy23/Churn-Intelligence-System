import pandas as pd

from src.explain import reasons_from_shap

CUSTOMER = pd.Series({"tenure": 5, "MonthlyCharges": 95.5, "TotalCharges": 477.5,
                      "SeniorCitizen": 0, "Contract": "Month-to-month",
                      "InternetService": "Fiber optic", "TechSupport": "No",
                      "PaymentMethod": "Electronic check"})


def test_only_positive_contributions_and_max_three():
    names = ["tenure", "MonthlyCharges", "TotalCharges", "Contract_Month-to-month",
             "InternetService_Fiber optic", "TechSupport_No", "PaymentMethod_Electronic check"]
    shap_row = [0.20, 0.05, -0.30, 0.15, 0.10, -0.02, 0.01]
    reasons, driver = reasons_from_shap(names, shap_row, CUSTOMER)
    assert reasons == ["Only 5 months as a customer", "On a month-to-month contract",
                       "Fiber optic internet service"]
    assert driver == "Tenure"


def test_protective_features_excluded_and_not_padded():
    names = ["tenure", "TotalCharges", "Contract_Month-to-month"]
    reasons, _ = reasons_from_shap(names, [-0.4, -0.1, 0.05], CUSTOMER)
    assert reasons == ["On a month-to-month contract"]
    assert not any("Lifetime spend" in r or "months" in r for r in reasons)


def test_one_hot_not_matching_customer_is_skipped():
    names = ["Contract_Two year", "TechSupport_No"]
    reasons, driver = reasons_from_shap(names, [0.3, 0.1], CUSTOMER)
    assert reasons == ["No tech support add-on"]
    assert driver == "Tech support"


def test_no_positive_contributions():
    assert reasons_from_shap(["tenure"], [-0.5], CUSTOMER) == ([], "None")


def test_tenure_pluralisation():
    def reason(n):
        customer = CUSTOMER.copy()
        customer["tenure"] = n
        return reasons_from_shap(["tenure"], [0.1], customer)[0][0]
    assert reason(1) == "Only 1 month as a customer"
    assert reason(2) == "Only 2 months as a customer"
    assert reason(13) == "Tenure of 13 months"
