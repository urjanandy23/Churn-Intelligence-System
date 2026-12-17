# Building a Churn Dashboard (Power BI or Tableau)

No `.pbix` or `.twbx` file is included. This guide explains how to build one from the CSVs
that `python main.py --step all` writes.

## Input files

### `outputs/predictions/churn_report.csv` — top 50 test-split customers by churn probability

| Column | Meaning |
|---|---|
| customer_id | Telco `customerID` |
| churn_probability | Model score, 0-1 |
| actual_churn | `Yes`/`No` label in the dataset |
| contract, tenure, monthly_charges | Customer attributes |
| reason_1..reason_3 | Risk-increasing SHAP reasons only; may be blank if fewer exist |
| primary_driver | Feature group of `reason_1` (Tenure, Contract, Charges, Internet service, Tech support, Payment method, Other) |
| recommendation | Suggested next action |
| recommendation_source | `llm` or `rule_based` |
| evaluation_split | Always `test`: only held-out test customers are scored, so probabilities are out-of-sample |

### `outputs/predictions/segment_summary.csv` — actual churn by segment, all customers

| Column | Meaning |
|---|---|
| segment_type | `Contract`, `InternetService`, `PaymentMethod` or `tenure_bucket` |
| segment | Value within that type |
| customers, churned, churn_rate | Counts and rate from the actual `Churn` label |
| avg_monthly_charges | Mean `MonthlyCharges` |
| revenue_at_risk | Sum of `MonthlyCharges` for customers with `Churn = Yes` |
| basis | Always `actual_churn_all_customers`: these figures use actual labels, not model predictions |

## Suggested visuals

1. **KPI cards** (from `segment_summary.csv`, filtered to one `segment_type` so customers are not
   double counted): total customers, churned, churn rate, monthly revenue at risk.
2. **Top-50 table** (from `churn_report.csv`): customer_id, churn_probability, reasons,
   recommendation. Conditional formatting on churn_probability (e.g. red at >= 0.7, amber at >= 0.4).
3. **Churn rate by Contract** bar chart: `segment_summary.csv` filtered to `segment_type = Contract`.
4. **Primary driver** bar chart: count of customers by `primary_driver` in `churn_report.csv`.

## Power BI steps

1. Get Data → Text/CSV → load both files.
2. Set `churn_rate` and `churn_probability` to Percentage format.
3. Add a slicer on `segment_type` for the segment visuals.
4. Export a screenshot to `dashboard/` and link it from the README.
