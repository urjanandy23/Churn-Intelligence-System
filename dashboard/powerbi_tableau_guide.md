# Connecting the Churn Report to Power BI / Tableau

The pipeline outputs a single flat file that's already dashboard-ready:

```
outputs/predictions/churn_report.csv
```

Columns: `customer_id, churn_probability, reason_1, reason_2, reason_3, ai_recommendation`

## Power BI
1. **Get Data → Text/CSV** → select `outputs/predictions/churn_report.csv`.
2. Set `churn_probability` to **Decimal Number**, format as **Percentage**.
3. Suggested visuals:
   - Card: average churn probability of top-risk customers
   - Table: customer_id, churn_probability, reason_1, ai_recommendation (sorted descending)
   - Bar chart: count of customers by dominant reason (use `reason_1` split by keyword)
4. Set up a **scheduled refresh** pointing at the CSV (or a database table if you load
   `churn_report.csv` into SQL Server / Postgres first — see `sql/churn_queries.sql`).

## Tableau
1. **Connect → Text File** → `outputs/predictions/churn_report.csv`.
2. Drag `churn_probability` to Rows, `customer_id` to Columns → sort descending → this
   becomes your "Top At-Risk Customers" view.
3. Add `ai_recommendation` as a tooltip field so reps see the action on hover.
4. Optional: build a parameter-driven threshold slider (e.g. "show customers > 70% risk")
   using a calculated field: `[churn_probability] >= [Risk Threshold Parameter]`.

## Recommended dashboard layout
| Section | Visual |
|---|---|
| KPI row | Total customers, overall churn rate, revenue at risk (from `sql/churn_queries.sql` query 5) |
| Risk table | Sortable table of `outputs/predictions/churn_report.csv`, color-scaled by `churn_probability` |
| Driver breakdown | Bar chart of the most common `reason_1` values across at-risk customers |
| Trend | Churn rate by `contract_type` / tenure bucket (from EDA charts in `outputs/eda/`) |
