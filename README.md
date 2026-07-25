# AI-Powered Customer Churn Intelligence System

Predicts customer churn, explains *why* each customer is at risk (SHAP), and
generates a personalized, AI-written retention recommendation — turning a
prediction into an action a customer-success rep can use today.

```
Customer ID: 45892
Churn Probability: 87%
Main Reasons:
- Usage dropped by 45%
- Multiple complaints in the last 60 days
- Subscription price increased

AI Recommendation: "Offer loyalty benefits and proactive customer support."
```

## Why this project stands out
Most churn projects stop at a probability score. This one closes the loop:
**prediction → explanation → recommended action** — the same workflow a
data analyst would be expected to deliver to a retention/CS team.

## Tech stack / skills demonstrated
| Layer | Tools |
|---|---|
| Data & SQL | SQLite/Postgres-compatible queries (`sql/churn_queries.sql`) |
| EDA | pandas, seaborn, matplotlib |
| ML | scikit-learn (Random Forest, ROC-AUC, classification report) |
| Explainability (AI) | SHAP (per-customer + global feature importance) |
| GenAI | Anthropic Claude API for natural-language retention recommendations (with an offline rule-based fallback) |
| BI | Power BI / Tableau-ready CSV output (`dashboard/`) |

## Results & statistics (from an actual run)
These are real numbers produced by running `python main.py --step all` on the
1,500-row synthetic dataset — not placeholders. Your numbers will vary
slightly each time you regenerate the data (it's randomly sampled), but will
be in the same range.

### Dataset
| Metric | Value |
|---|---|
| Total customers | 1,500 |
| Churned | 362 (24.1%) |
| Retained | 1,138 (75.9%) |
| Features | 8 numeric + 2 categorical (contract type, payment method) |
| Train / test split | 80% / 20%, stratified (1,200 / 300 rows) |

### Churn rate by contract type
| Contract type | Churn rate |
|---|---|
| Month-to-month | 29.8% |
| Two year | 18.3% |
| One year | 16.6% |

Month-to-month customers churn at roughly **1.8x the rate** of one-year
customers — the single clearest segmentation cut in the data.

### Feature averages: churned vs. retained customers
| Feature | Retained (avg) | Churned (avg) | Difference |
|---|---|---|---|
| Usage change (%) | −2.3% | −14.0% | Churners' usage drops ~6x more |
| Satisfaction score (1–5) | 3.08 | 2.51 | −0.57 points |
| Tenure (months) | 38.3 | 32.0 | −6.3 months |
| Total charges ($) | $2,609 | $2,148 | −$461 |
| Complaints (last 60d) | 0.72 | 0.98 | +0.26 |
| Support calls | 1.46 | 1.66 | +0.20 |
| Price increase flag | 33% had one | 41% had one | +8 pts |

### Correlation with churn (Pearson's r)
Pearson correlation measures the linear relationship between a feature and
churn, from −1 (strong negative) to +1 (strong positive):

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

Negative r means the feature falls as churn risk rises (e.g., usage and
satisfaction drop before a customer leaves). These are individually weak-to-moderate
correlations, which is exactly why a multivariate model (below) outperforms
any single rule.

### Model
**Algorithm:** Random Forest (scikit-learn), 300 trees, max depth 8,
`min_samples_leaf=5`, `class_weight="balanced"` to correct for the 24%/76%
class imbalance, `random_state=42` for reproducibility.

**Test-set performance (n=300 held-out customers):**
| Metric | Stayed | Churned |
|---|---|---|
| Precision | 0.84 | 0.41 |
| Recall | 0.75 | 0.56 |
| F1-score | 0.79 | 0.47 |

- **Accuracy:** 70%
- **ROC-AUC:** 0.698

**Confusion matrix (test set):**
|  | Predicted: Stay | Predicted: Churn |
|---|---|---|
| **Actual: Stay** | 170 (TN) | 58 (FP) |
| **Actual: Churn** | 32 (FN) | 40 (TP) |

**How to read this:**
- **Precision (churn class) = 0.41** → TP / (TP + FP) = 40 / (40 + 58). Of everyone the model flags as "will churn," 41% actually do. This is intentionally biased toward *catching* churners over precision — see recall below.
- **Recall (churn class) = 0.56** → TP / (TP + FN) = 40 / (40 + 32). The model catches 56% of customers who actually churn. `class_weight="balanced"` is what pushes recall up, since missing a churner (losing a customer) is usually costlier to a business than a false alarm (an unnecessary retention offer).
- **ROC-AUC = 0.698** → the probability that a randomly chosen churner is ranked as higher-risk than a randomly chosen non-churner, averaged across every possible decision threshold. 0.5 = random guessing, 1.0 = perfect ranking. 0.70 is a reasonable, honest result for a synthetic dataset with only 8 features and no deep behavioral/transaction history — real telecom datasets with richer features typically reach 0.80–0.85.

### Feature importance (Random Forest, Gini importance)
Gini importance measures how much each feature reduces classification
uncertainty (impurity) across all 300 trees, averaged and normalized to
sum to 100%:

| Rank | Feature | Importance |
|---|---|---|
| 1 | Usage change (%) | 21.1% |
| 2 | Tenure (months) | 15.5% |
| 3 | Total charges | 12.3% |
| 4 | Monthly charges | 11.6% |
| 5 | Satisfaction score | 9.9% |
| 6 | Complaints (60d) | 6.8% |
| 7 | Contract = month-to-month | 5.3% |
| 8 | Support calls | 5.0% |
| 9 | Price increase flag | 3.2% |
| — | All other categorical dummies | 8.6% combined |

**Usage change alone accounts for over 1 in 5 "decision points"** the model
uses — it's the single strongest churn signal in this dataset, which lines
up with its correlation coefficient being the largest in magnitude.

### SHAP (SHapley Additive exPlanations)
Feature importance (above) tells you what matters *globally*, across all
customers. SHAP tells you what matters *for one specific customer* — this
is the "explain the prediction" piece.

Mechanically, SHAP is built on Shapley values from cooperative game theory:
for a given customer, it treats each feature as a "player" contributing to
the final prediction, and computes that feature's average marginal
contribution across every possible ordering in which features could be
"added" to the model. The result: each feature gets a signed number showing
exactly how many percentage points it pushed *this customer's* churn
probability up or down relative to the average prediction.

Example output from an actual run (customer 40527, 87.8% churn probability):
| SHAP-ranked reason | Effect |
|---|---|
| Usage changed by −51% | Pushes risk up |
| Satisfaction score of 1/5 | Pushes risk up |
| Contract type: Month-to-month | Pushes risk up |

This is what makes the output explainable rather than a black-box number —
`src/explain_shap.py` computes this per-customer breakdown, and
`outputs/eda/shap_summary.png` shows the global SHAP summary plot (feature
impact distribution across all customers).

### Retention report output
`outputs/predictions/churn_report.csv` contains the 10 highest-risk
customers with their churn probability, top 3 SHAP reasons, and a
recommendation. Real row from an actual run:
```
customer_id: 40527
churn_probability: 0.8778
reason_1: Usage changed by -51% (increases churn risk)
reason_2: Satisfaction score of 1/5
reason_3: Contract type: Month-to-month
ai_recommendation: "Send a re-engagement offer highlighting underused
                     features. Immediate outreach recommended."
```

## Project structure
```
churn-intelligence-system/
├── README.md
├── requirements.txt
├── main.py                      # single CLI entry point
├── data/
│   ├── generate_data.py         # synthetic dataset generator (swap for a real CSV)
│   └── customers.csv            # generated on first run
├── sql/
│   └── churn_queries.sql        # churn rate, revenue-at-risk, cohort queries
├── src/
│   ├── eda.py                   # exploratory analysis + 4 charts
│   ├── train_model.py           # preprocessing + Random Forest training
│   ├── explain_shap.py          # SHAP explanations (per-customer + global)
│   ├── recommend_llm.py         # Claude API recommendation generator + fallback
│   └── pipeline.py              # orchestrates predict -> explain -> recommend
├── outputs/
│   ├── eda/                     # saved charts (.png)
│   ├── models/                  # saved trained model (.joblib)
│   └── predictions/             # final churn_report.csv (Power BI/Tableau input)
└── dashboard/
    └── powerbi_tableau_guide.md
```

> **No real dataset needed to run this.** `data/generate_data.py` creates a
> realistic 1,500-row synthetic telecom dataset with the same shape as the
> classic Kaggle "Telco Customer Churn" dataset. To use a real dataset,
> drop your CSV at `data/customers.csv` with matching column names (see
> `src/train_model.py` → `FEATURE_COLS`).

---

## Step-by-step: running this in VS Code

### 1. Prerequisites
- [VS Code](https://code.visualstudio.com/) with the **Python extension** installed
- Python 3.10+ installed and on your PATH

### 2. Get the project into VS Code
```bash
# unzip the project, then:
cd churn-intelligence-system
code .
```

### 3. Create and activate a virtual environment
Open a terminal inside VS Code (`` Ctrl+` `` / `` Cmd+` ``):
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```
In VS Code, select this interpreter: `Ctrl+Shift+P` → **Python: Select Interpreter** → choose `.venv`.

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. (Optional) Enable AI-written recommendations
By default the project uses a smart rule-based recommender so it runs
completely free and offline. To get Claude-generated recommendations instead:
```bash
# macOS/Linux
export ANTHROPIC_API_KEY="your-key-here"

# Windows (PowerShell)
$env:ANTHROPIC_API_KEY="your-key-here"
```

### 6. Run the whole pipeline with one command
```bash
python main.py --step all
```
This will:
1. Generate `data/customers.csv` (synthetic dataset)
2. Run EDA and save charts to `outputs/eda/`
3. Train the model and save it to `outputs/models/churn_model.joblib`
4. Score every customer, explain the top 10 highest-risk with SHAP, generate
   retention recommendations, and save `outputs/predictions/churn_report.csv`
5. Print one example customer to the terminal in the exact format above

### 7. Run individual steps (optional)
```bash
python main.py --step data       # just generate the dataset
python main.py --step eda        # just run EDA
python main.py --step train      # just train the model
python main.py --step pipeline   # just score + explain + recommend
```

### 8. Explore the SQL layer
Load the CSV into SQLite and run the queries in `sql/churn_queries.sql`:
```bash
sqlite3 outputs/churn.db
.mode csv
.import data/customers.csv customers
.read sql/churn_queries.sql
```

### 9. Build the dashboard
Open `outputs/predictions/churn_report.csv` in Power BI or Tableau — see
`dashboard/powerbi_tableau_guide.md` for a suggested layout.

---

## Putting this on GitHub
```bash
git init
git add .
git commit -m "AI-powered customer churn intelligence system"
git branch -M main
git remote add origin https://github.com/<your-username>/churn-intelligence-system.git
git push -u origin main
```
`.gitignore` already excludes the virtual environment, generated model, and
generated predictions — so your repo stays lightweight. Consider committing
one sample `outputs/predictions/churn_report.csv` and the `outputs/eda/*.png`
charts so recruiters can see results without running the code.

## Suggested README/portfolio talking points
- "Built an end-to-end churn intelligence pipeline that doesn't just predict
  churn but explains *why* (SHAP) and recommends *what to do* (LLM)."
- "Reduced a black-box ML score into a plain-English brief a non-technical
  CS rep can act on in seconds."
- "Designed the output as a Power BI/Tableau-ready table, mirroring how
  data analysts hand off ML results to business stakeholders."
