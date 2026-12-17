-- ============================================================
-- Churn SQL toolkit for the IBM Telco Customer Churn sample data
-- Target table: customers (loaded from data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv)
-- Written for SQLite. A CSV import stores every column as TEXT, so numeric
-- columns are CAST explicitly. TotalCharges is blank for 11 new customers,
-- hence NULLIF(TRIM(...), '').
-- Load into SQLite:
--   sqlite3 churn.db
--   .mode csv
--   .import data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv customers
-- ============================================================

-- 1. Overall churn rate
SELECT
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned,
    ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct
FROM customers;

-- 2. Churn rate by contract type
SELECT
    Contract,
    COUNT(*) AS customers,
    ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct
FROM customers
GROUP BY Contract
ORDER BY churn_rate_pct DESC;

-- 3. Churn rate by internet service
SELECT
    InternetService,
    COUNT(*) AS customers,
    ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct
FROM customers
GROUP BY InternetService
ORDER BY churn_rate_pct DESC;

-- 4. Churn rate by tenure bucket (in logical order)
SELECT
    CASE
        WHEN CAST(tenure AS INTEGER) <= 12 THEN '0-12'
        WHEN CAST(tenure AS INTEGER) <= 24 THEN '13-24'
        WHEN CAST(tenure AS INTEGER) <= 48 THEN '25-48'
        ELSE '49+'
    END AS tenure_bucket,
    COUNT(*) AS customers,
    ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct,
    ROUND(AVG(CAST(NULLIF(TRIM(TotalCharges), '') AS REAL)), 2) AS avg_total_charges
FROM customers
GROUP BY tenure_bucket
ORDER BY MIN(CAST(tenure AS INTEGER));

-- 5. Monthly revenue lost to actual churners
SELECT
    COUNT(*) AS churned_customers,
    ROUND(SUM(CAST(MonthlyCharges AS REAL)), 2) AS monthly_revenue_at_risk
FROM customers
WHERE Churn = 'Yes';

-- 6. High-risk cohort: month-to-month, no tech support, first 12 months
SELECT
    COUNT(*) AS customers,
    ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct,
    ROUND(SUM(CASE WHEN Churn = 'Yes' THEN CAST(MonthlyCharges AS REAL) ELSE 0 END), 2) AS monthly_revenue_lost
FROM customers
WHERE Contract = 'Month-to-month'
  AND TechSupport = 'No'
  AND CAST(tenure AS INTEGER) <= 12;
