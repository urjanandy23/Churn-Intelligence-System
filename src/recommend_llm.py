"""
Generates a personalized retention recommendation for a customer.

Uses the Anthropic API if ANTHROPIC_API_KEY is set in the environment,
otherwise falls back to a rule-based recommender so the whole pipeline
still runs end-to-end for free / offline (good for demos and CI).
"""
import os

USE_LLM = bool(os.environ.get("ANTHROPIC_API_KEY"))

if USE_LLM:
    import anthropic
    _client = anthropic.Anthropic()


def generate_recommendation(customer_id: int, churn_prob: float, reasons: list[str]) -> str:
    if USE_LLM:
        return _llm_recommendation(customer_id, churn_prob, reasons)
    return _rule_based_recommendation(churn_prob, reasons)


def _llm_recommendation(customer_id: int, churn_prob: float, reasons: list[str]) -> str:
    prompt = (
        f"Customer {customer_id} has a {churn_prob:.0%} probability of churning.\n"
        f"Top drivers: {'; '.join(reasons)}.\n"
        "In 1-2 sentences, recommend a specific, actionable retention strategy "
        "a customer success rep could apply today. Be concrete, not generic."
    )
    msg = _client.messages.create(
        model="claude-haiku-4-5-20251001",  # cheap + fast; plenty for a 1-2 sentence recommendation
        max_tokens=100,
        messages=[{"role": "user", "content": prompt}],
    )
    return msg.content[0].text.strip()


def _rule_based_recommendation(churn_prob: float, reasons: list[str]) -> str:
    """Deterministic fallback so the pipeline works without an API key."""
    reason_text = " ".join(reasons).lower()
    actions = []

    if "complaint" in reason_text:
        actions.append("prioritize a proactive support call to resolve open issues")
    if "price increase" in reason_text:
        actions.append("offer a loyalty discount or price-lock for their next renewal")
    if "usage changed by -" in reason_text or "usage" in reason_text:
        actions.append("send a re-engagement offer highlighting underused features")
    if "satisfaction score" in reason_text:
        actions.append("assign a dedicated account manager for a check-in call")
    if "month-to-month" in reason_text:
        actions.append("incentivize an upgrade to an annual contract with a discount")

    if not actions:
        actions.append("schedule a standard check-in and monitor engagement")

    urgency = "Immediate outreach recommended." if churn_prob >= 0.7 else \
              "Monitor and follow up within 2 weeks." if churn_prob >= 0.4 else \
              "Low urgency — include in routine engagement campaigns."

    return f"{actions[0].capitalize()}. {urgency}"
