# AI-Powered Customer Churn Intelligence System

An end-to-end system that doesn't just predict which customers will churn —
it explains **why**, in plain English, and recommends **what to do about it**.
Built to mirror the real workflow a data analyst hands off to a retention team:
**prediction → explanation → recommended action.**

Customer ID: 40527
Churn Probability: 88%
Main Reasons:

Usage changed by -51% (increases churn risk)
Satisfaction score of 1/5
Contract type: Month-to-month

AI Recommendation: "Send a re-engagement offer highlighting underused
features. Immediate outreach recommended."

*(Real output from an actual run of this pipeline — not a mockup.)*

---

## Executive summary

| | |
|---|---|
| **Dataset** | 1,500 customers, 8 numeric + 2 categorical features |
| **Churn rate** | 24.1% (362 churned / 1,138 retained) |
| **Model** | Random Forest classifier, 300 trees |
| **ROC-AUC** | 0.698 |
| **Recall on churners** | 56% |
| **Top churn driver** | Usage change (%) — 21.1% of model's decision weight |
| **Explainability** | Per-customer SHAP breakdown (not a black box) |
| **Output** | AI-generated retention recommendation per at-risk customer |

---

## Business problem
Companies typically know their churn rate, but not *why* individual
customers are leaving or *what to do* about it before they do. This project
closes that gap: it scores every customer's churn risk, decomposes that
score into the top 3 drivers for that specific customer using SHAP, and
generates a concrete retention action — output that a customer-success rep
can act on immediately, and that a data analyst can hand to a business
stakeholder without translation.

## Skills demonstrated
| Layer | Tools / techniques |
|---|---|
| Data & SQL | Churn-rate, revenue-at-risk, and cohort queries (`sql/churn_queries.sql`) |
| EDA | pandas, seaborn, matplotlib — distributions, correlations, segment analysis |
| Machine learning | scikit-learn Random Forest, stratified train/test split, class balancing |
| Model evaluation | Precision, recall, F1, ROC-AUC, confusion matrix |
| Explainable AI | SHAP (Shapley values) — global + per-customer explanations |
| Generative AI | Anthropic Claude API for natural-language recommendations, with a deterministic rule-based fallback |
| BI / storytelling | Power BI / Tableau-ready CSV output (`dashboard/`) |

---

## Results (from an actual run)
All figures below came from running `python main.py --step all`. Numbers
shift slightly each time the synthetic dataset is regenerated, but stay in
the same range — this is real, reproducible output, not fabricated numbers.

### 1. Dataset overview
| Metric | Value |
|---|---|
| Total customers | 1,500 |
| Churned | 362 (24.1%) |
| Retained | 1,138 (75.9%) |
| Train / test split | 80% / 20%, stratified (1,200 / 300 rows) |

### 2. Churn by contract type
![Churn by contract type](outputs/eda/churn_by_contract.png)

| Contract type | Churn rate |
|---|---|
| Month-to-month | 29.8% |
| Two year | 18.3% |
| One year | 16.6% |

**Insight:** month-to-month customers churn at **~1.8x** the rate of
one-year customers — the clearest single segmentation cut in the data, and
the kind of finding that translates directly into a business recommendation
(incentivize longer contracts).

### 3. Churn by complaint volume
![Churn by complaints](outputs/eda/churn_by_complaints.png)

### 4. Usage change: churned vs. retained
![Usage change by churn](outputs/eda/usage_change_by_churn.png)

| Segment | Avg. usage change |
|---|---|
| Retained customers | −2.3% |
| Churned customers | −14.0% |

Churners' usage drops roughly **6x more** than retained customers' before
they leave — a leading indicator, not just a symptom.

### 5. Feature correlation heatmap
![Correlation heatmap](outputs/eda/correlation_heatmap.png)

**Pearson correlation with churn** (−1 to +1 scale, measures linear
relationship strength and direction):
| Feature | r |
|---|---|
| usage_change_pct | −0.203 |
| satisfaction_score | −0.171 |
| tenure_months | −0.135 |
| total_charges | −0.118 |
| num_complaints_60d | +0.126 |
| price_increase_flag | +0.078 |
| support_calls | +0.067 |
| monthly_charges | +0.025 |

Each feature individually has only a weak-to-moderate correlation — which
is exactly why a multivariate model outperforms any single-variable rule
(see Model section below).

### 6. Model performance
**Algorithm:** Random Forest (scikit-learn) — 300 trees, max depth 8,
`min_samples_leaf=5`, `class_weight="balanced"` to correct for the 24%/76%
class imbalance, `random_state=42` for reproducibility.

**Test-set metrics (n=300 held-out customers):**
| Metric | Stayed | Churned |
|---|---|---|
| Precision | 0.84 | 0.41 |
| Recall | 0.75 | 0.56 |
| F1-score | 0.79 | 0.47 |

**Accuracy:** 70% &nbsp;&nbsp;|&nbsp;&nbsp; **ROC-AUC:** 0.698

**Confusion matrix:**
| | Predicted: Stay | Predicted: Churn |
|---|---|---|
| **Actual: Stay** | 170 (TN) | 58 (FP) |
| **Actual: Churn** | 32 (FN) | 40 (TP) |

**How to interpret this (interview-ready explanation):**
- **Precision (0.41)** = TP/(TP+FP) = 40/(40+58). Of everyone flagged as
  "will churn," 41% actually do.
- **Recall (0.56)** = TP/(TP+FN) = 40/(40+32). The model catches 56% of
  customers who actually churn. `class_weight="balanced"` deliberately
  trades some precision for recall, because in retention, **missing a
  churner (false negative) is usually costlier than a false alarm** — a
  missed churner is lost revenue, a false alarm is just an unnecessary
  discount offer.
- **ROC-AUC (0.698)** = the probability that a randomly chosen churner is
  ranked higher-risk than a randomly chosen non-churner, averaged across
  every possible decision threshold. 0.5 = random guessing, 1.0 = perfect.
  0.70 is an honest, solid result for 8 features on synthetic data — real
  production datasets with deeper behavioral/transaction history typically
  reach 0.80–0.85.

### 7. Feature importance (Gini importance)
Gini importance measures how much each feature reduces classification
uncertainty across all 300 trees, normalized to sum to 100%:

| Rank | Feature | Importance |
|---|---|---|
| 1 | Usage change (%) | 21.1% |
| 2 | Tenure (months) | 15.5% |
| 3 | Total charges | 12.3% |
| 4 | Monthly charges | 11.6% |
| 5 | Satisfaction score | 9.9% |
| 6 | Complaints (60 days) | 6.8% |
| 7 | Contract = month-to-month | 5.3% |
| 8 | Support calls | 5.0% |
| 9 | Price increase flag | 3.2% |
| — | Other categorical dummies | 8.6% combined |

**Usage change alone drives over 1 in 5 of the model's decisions** — the
single strongest churn signal, consistent with its leading Pearson
correlation above.

### 8. SHAP — explaining individual predictions
![SHAP summary](outputs/eda/shap_summary.png)

Feature importance (above) explains the model *globally*. SHAP explains
**one specific customer's prediction** — this is what makes the output
usable by a non-technical stakeholder instead of a black-box score.

**How SHAP works:** it's built on Shapley values from cooperative game
theory. For a given customer, each feature is treated as a "player"
contributing to the final prediction; SHAP computes each feature's average
marginal contribution across every possible order in which features could
be added to the model. The output is a signed number per feature — exactly
how many percentage points it pushed *this customer's* churn probability up
or down relative to the average.

**Real example (customer 40527, 87.8% churn probability):**
| SHAP-ranked reason | Effect |
|---|---|
| Usage changed by −51% | ↑ increases risk |
| Satisfaction score of 1/5 | ↑ increases risk |
| Contract type: Month-to-month | ↑ increases risk |

### 9. Retention output (business-facing deliverable)
`outputs/predictions/churn_report.csv` — top 10 highest-risk customers,
each with churn probability, top 3 SHAP-ranked reasons, and an AI-generated
recommendation. Real row:

customer_id: 40527
churn_probability: 0.8778
reason_1: Usage changed by -51% (increases churn risk)
reason_2: Satisfaction score of 1/5
reason_3: Contract type: Month-to-month
ai_recommendation: "Send a re-engagement offer highlighting underused
features. Immediate outreach recommended."

This CSV is the handoff artifact — designed to drop straight into Power BI
or Tableau (see `dashboard/powerbi_tableau_guide.md`).

---

## How to talk about this project in an interview
**In one sentence:** "I built an end-to-end churn intelligence pipeline
that predicts risk, explains the top drivers per customer using SHAP, and
generates a specific retention action — closing the loop from prediction to
business decision."

**Likely follow-up questions and how the numbers back you up:**
- *"How good is your model?"* → ROC-AUC of 0.698 on held-out test data,
  with recall on churners intentionally prioritized (56%) over precision
  (41%) because false negatives (losing a customer) are costlier than false
  positives (an unnecessary offer) — a deliberate business tradeoff via
  `class_weight="balanced"`, not an accident.
- *"What drives churn most?"* → Usage change (21.1% of model importance,
  r = −0.203), followed by tenure and satisfaction score. Month-to-month
  customers churn at 1.8x the rate of annual customers.
- *"How do you explain predictions to non-technical stakeholders?"* → SHAP
  decomposes each prediction into the top 3 contributing factors in plain
  English, which then feeds directly into a specific recommendation — e.g.,
  a customer whose usage dropped 51% gets a re-engagement offer, not a
  generic "at risk" flag.
- *"Why Random Forest and not something fancier?"* → Interpretable via
  Gini + SHAP, robust to the mixed numeric/categorical features here, and
  strong baseline before reaching for gradient boosting (XGBoost/LightGBM)
  — a natural "next iteration" to mention if asked how you'd improve it.
- *"How would you improve this?"* → More behavioral/transactional history,
  gradient boosting comparison, threshold tuning by cost-of-false-negative
  vs cost-of-false-positive, and A/B testing the recommended actions
  against actual retention outcomes.

---

## Project structure

churn-intelligence-system/
├── README.md
├── requirements.txt
├── main.py # single CLI entry point
├── data/
│ ├── generate_data.py # synthetic dataset generator (swap for a real CSV)
│ └── customers.csv # generated on first run
├── sql/
│ └── churn_queries.sql # churn rate, revenue-at-risk, cohort queries
├── src/
│ ├── eda.py # exploratory analysis + charts
│ ├── train_model.py # preprocessing + Random Forest training
│ ├── explain_shap.py # SHAP explanations (per-customer + global)
│ ├── recommend_llm.py # Claude API recommendation generator + fallback
│ └── pipeline.py # orchestrates predict -> explain -> recommend
├── outputs/
│ ├── eda/ # saved charts (.png)
│ ├── models/ # saved trained model (.joblib)
│ └── predictions/ # final churn_report.csv (Power BI/Tableau input)
└── dashboard/
└── powerbi_tableau_guide.md


> **No real dataset needed to run this.** `data/generate_data.py` creates a
> realistic 1,500-row synthetic telecom dataset shaped like the classic
> Kaggle "Telco Customer Churn" dataset. To use real data, drop a CSV at
> `data/customers.csv` with matching columns (see `src/train_model.py` →
> `FEATURE_COLS`).

---

## Running this locally

### 1. Prerequisites
- [VS Code](https://code.visualstudio.com/) with the Python extension
- Python 3.10+

### 2. Setup
```bash
cd churn-intelligence-system
python -m venv venv

# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 3. (Optional) Enable AI-written recommendations
By default this runs completely free with a rule-based recommender. To use
Claude-generated recommendations instead:
```bash
# macOS/Linux
export ANTHROPIC_API_KEY="your-key-here"
# Windows (PowerShell)
$env:ANTHROPIC_API_KEY="your-key-here"
```

### 4. Run everything
```bash
python main.py --step all
```
Generates the dataset → runs EDA → trains the model → scores customers,
explains the top 10 highest-risk with SHAP, generates recommendations, and
saves `outputs/predictions/churn_report.csv`.

Run individual stages instead with `--step data`, `--step eda`,
`--step train`, or `--step pipeline`.

### 5. SQL layer
```bash
sqlite3 outputs/churn.db
.mode csv
.import data/customers.csv customers
.read sql/churn_queries.sql
```

### 6. Dashboard
Open `outputs/predictions/churn_report.csv` in Power BI or Tableau — see
`dashboard/powerbi_tableau_guide.md` for a suggested layout.

## License
This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
