"""
Generates a retention recommendation for a customer.

Uses the Anthropic API if ANTHROPIC_API_KEY is set and the `anthropic` package is installed.
Any failure (missing package, timeout, API error, bad output) falls back to a rule-based
recommendation, so the pipeline always runs offline.
"""
import logging
import os
import re

import pandas as pd

import config

log = logging.getLogger(__name__)

HIGH_MONTHLY_CHARGE = 70.0  # roughly the Telco median MonthlyCharges
MAX_LEN = 300


def _get_client():
    import anthropic
    return anthropic.Anthropic(timeout=config.LLM_TIMEOUT_SECONDS,
                               max_retries=config.LLM_MAX_RETRIES)


def generate_recommendation(customer_row: pd.Series, churn_prob: float,
                            reasons: list[str]) -> tuple[str, str]:
    """Returns (text, source) where source is 'llm' or 'rule_based'."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            text = _llm_recommendation(churn_prob, reasons)
            if text:
                return text, "llm"
            log.warning("LLM output rejected (empty or over %d chars); using rule-based", MAX_LEN)
        except Exception as exc:  # any failure must not crash the run
            log.warning("LLM recommendation failed (%s); using rule-based", type(exc).__name__)
    return rule_based_recommendation(customer_row, churn_prob), "rule_based"


def _llm_recommendation(churn_prob: float, reasons: list[str]) -> str:
    prompt = (
        f"A telecom customer has a {churn_prob:.0%} predicted probability of churning.\n"
        f"Risk factors: {'; '.join(reasons) if reasons else 'none listed'}.\n"
        "In 1-2 sentences of plain text (no markdown), recommend one concrete action a "
        "customer-success rep can take today. Use no facts beyond the risk factors listed."
    )
    msg = _get_client().messages.create(
        model=config.LLM_MODEL, max_tokens=150,
        messages=[{"role": "user", "content": prompt}],
    )
    text = re.sub(r"\s+", " ", msg.content[0].text).strip()
    return text if 0 < len(text) <= MAX_LEN else ""


def rule_based_recommendation(c: pd.Series, churn_prob: float) -> str:
    """Deterministic fallback: first matching action, plus an urgency note."""
    if c["Contract"] == "Month-to-month":
        action = "Offer an annual-contract discount."
    elif c["TechSupport"] == "No" or c["OnlineSecurity"] == "No":
        addon = "tech support" if c["TechSupport"] == "No" else "online security"
        action = f"Offer a free trial of the {addon} add-on."
    elif c["InternetService"] == "Fiber optic" or c["MonthlyCharges"] >= HIGH_MONTHLY_CHARGE:
        action = "Review their plan pricing for a better-fit option."
    elif c["PaymentMethod"] == "Electronic check":
        action = "Offer an autopay discount."
    elif c["tenure"] <= 12:
        action = "Book a new-customer onboarding call."
    else:
        action = "Schedule a routine check-in."

    if churn_prob >= 0.7:
        urgency = "Immediate outreach recommended."
    elif churn_prob >= 0.4:
        urgency = "Follow up within 2 weeks."
    else:
        urgency = "Routine engagement campaign."
    return f"{action} {urgency}"
