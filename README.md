# AI-Powered Customer Churn Intelligence System

A churn-scoring pipeline on a Telco customer churn dataset. It trains a
RandomForest, explains each high-risk customer with SHAP (risk-increasing factors only),
suggests a retention action (rule-based, or via the Anthropic API if a key is set), and
writes CSVs for a Power BI or Tableau dashboard.

## Dataset

- The file is the Telco customer churn data (`WA_Fn-UseC_-Telco-Customer-Churn.csv`) with
  7,043 rows and 21 columns; churn rate 26.54%.
- Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- SHA-256 verified against the Kaggle download: `88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a`
- 11 rows have a blank `TotalCharges` (customers with 0 months tenure); they are filled with 0.0.
- File details and SHA-256: [data/README.md](data/README.md). The CSV is not committed.

## Results

All numbers below come from `outputs/metrics/metrics.json` (stratified 80/20 split,
`random_state=42`, decision threshold 0.5).

| Metric | Value |
|---|---|
| Test ROC-AUC | 0.842 |
| 5-fold CV ROC-AUC on the train split | 0.848 ± 0.0094 |
| Test accuracy | 0.7502 |
| Churner precision | 0.5192 |
| Churner recall | 0.7941 |
| Churner F1 | 0.6279 |

Confusion matrix on the 1,409 test customers (rows = actual, columns = predicted):

| | Predicted stayed | Predicted churned |
|---|---|---|
| **Actual stayed** | 760 | 275 |
| **Actual churned** | 77 | 297 |

`class_weight="balanced"` favours recall on churners at the cost of precision: about half of
the customers flagged as churners did not churn.

The churn_report.csv probabilities are out-of-sample (test split only).

## Explanations

For each of the top 50 customers in the held-out test split, SHAP values for the churn class are computed and **only
features with a positive contribution (pushing the churn score up) are listed**, up to three.
Protective factors such as long tenure are never shown as churn reasons, and the list is not
padded if fewer than three exist.

Example, the first row of the generated `churn_report.csv`:

```
customer_id: 0295-PPHDO   churn_probability: 0.9272   actual_churn: Yes
contract: Month-to-month   tenure: 1   monthly_charges: 95.45
reason_1: Only 1 month as a customer
reason_2: On a month-to-month contract
reason_3: Fiber optic internet service
primary_driver: Tenure
recommendation: Offer an annual-contract discount. Immediate outreach recommended.
recommendation_source: rule_based   evaluation_split: test
```

`outputs/eda/shap_summary.png` and `outputs/predictions/global_importance.csv` (mean |SHAP| per
feature) are computed on 300 test rows.

## Architecture

### Pipeline overview

This diagram shows the end-to-end flow from raw data to the dashboard CSVs.

```mermaid
flowchart LR
    A["Telco data<br/>7,043 customers"] --> B["Clean and<br/>explore"]
    B --> C["Train Random Forest<br/>5-fold CV"]
    C --> D["Score held-out<br/>test customers"]
    D --> E["Explain with SHAP<br/>top 3 risk drivers"]
    E --> F["Recommend a<br/>retention action"]
    F --> G["CSV reports for<br/>Power BI"]
```

### How one customer is scored

This diagram shows how the model is obtained and how a customer's probability, reasons and recommendation are produced.

```mermaid
flowchart TD
    A["Check saved model"] --> B{"File hashes<br/>match?"}
    B -- No --> C["Retrain"]
    B -- Yes --> D["Predict churn probability"]
    C --> D
    D --> E["Keep only features that<br/>increase risk (SHAP)"]
    E --> F{"API key set?"}
    F -- Yes --> G["LLM recommendation"]
    F -- No --> H["Rule-based recommendation"]
    G -. "on failure" .-> H
```

Only features that increase churn risk are shown as reasons, so protective factors such as long tenure never appear as a reason to churn.
The saved model is loaded only after its SHA-256 hash is verified, because loading an untrusted model file can run code.

`main.py` is the single entry point; paths and settings live in `config.py`.

## How to run

```bash
python -m venv venv
# Windows: venv\Scripts\activate    macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
# place the dataset at data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv (see data/README.md)
python main.py --step all     # eda, train, pipeline
pytest -q                     # or: python main.py --step test
```

Other steps: `--step eda`, `--step train`, `--step pipeline`. Works from any working directory.

Optional LLM recommendations: `pip install anthropic`, then set `ANTHROPIC_API_KEY` (and
optionally `CHURN_LLM_MODEL`) in the environment. See `.env.example`. Without a key the
rule-based recommender is used and labelled `rule_based`.

SQL: `sql/churn_queries.sql` runs on SQLite after importing the CSV as table `customers`.

## Outputs

| File | Contents |
|---|---|
| `outputs/eda/churn_by_contract.png`, `churn_by_tenure_bucket.png`, `churn_by_internet_service.png`, `monthly_charges_by_churn.png` | EDA charts |
| `outputs/eda/shap_summary.png` | SHAP summary on 300 test rows |
| `outputs/models/churn_model.joblib`, `model_metadata.json` | Model, versions, SHA-256 hashes |
| `outputs/metrics/metrics.json` | All evaluation metrics |
| `outputs/predictions/churn_report.csv` | Top 50 test-split customers: `customer_id, churn_probability, actual_churn, contract, tenure, monthly_charges, reason_1, reason_2, reason_3, primary_driver, recommendation, recommendation_source, evaluation_split` |
| `outputs/predictions/segment_summary.csv` | All customers, actual churn: `segment_type, segment, customers, churned, churn_rate, avg_monthly_charges, revenue_at_risk, basis` |
| `outputs/predictions/global_importance.csv` | Mean absolute SHAP per feature |

## Dashboard

See [dashboard/powerbi_tableau_guide.md](dashboard/powerbi_tableau_guide.md). No dashboard
file is included. Screenshot: TODO (user to create).

## Limitations

- Results on this public sample dataset say nothing about how this model would
  generalise to a real business.
- The top-50 report covers only the 1,409 test-split customers, so customers in the training
  split never appear in it.
- The 0.5 threshold is a trade-off: it gives high churner recall with low precision. A different
  threshold would change the confusion matrix.
- Recommendations (rule-based or LLM) are unvalidated suggestions; no A/B test has been run.
- SHAP explains the model's behaviour, not causes of churn.
- With `ANTHROPIC_API_KEY` set, each top-50 customer's churn probability and reasons are sent
  to a third-party API.

## Security notes

- The saved model is loaded only if the raw CSV and the model file both match the SHA-256
  hashes recorded at training time; otherwise the model is retrained. (Unpickling can run code.)
- No secrets in the repo: the API key is read only from the environment.
- CSV cells starting with `=`, `+`, `-`, `@`, tab or carriage return are prefixed with `'`
  to block spreadsheet formula injection.

## Project structure

```
├── main.py                     # CLI entry point
├── config.py                   # paths and settings
├── src/
│   ├── data.py                 # load and clean Telco data
│   ├── eda.py                  # EDA charts
│   ├── train_model.py          # train, evaluate, verified load
│   ├── explain.py              # SHAP reasons
│   ├── recommend.py            # LLM / rule-based recommendations
│   └── pipeline.py             # scoring and reports
├── tests/                      # pytest suite + fixtures/telco_sample.csv
├── sql/churn_queries.sql
├── dashboard/powerbi_tableau_guide.md
├── data/README.md              # dataset download steps (data/raw/ is git-ignored)
├── scripts/legacy/generate_data.py   # old synthetic generator, unused
├── requirements.txt, pytest.ini, .env.example
└── LICENSE
```

`scripts/legacy/generate_data.py` is the original synthetic data generator. It is no longer used.

## License

MIT, see [LICENSE](LICENSE).
