-- ============================================================
-- Churn Intelligence SQL Toolkit
-- Target table: customers (loaded from data/customers.csv)
-- Run against SQLite/Postgres/MySQL — only minor syntax tweaks needed.
-- Load into SQLite quickly:
--   sqlite3 outputs/churn.db
--   .mode csv
--   .import data/customers.csv customers
-- ============================================================

-- 1. Overall churn rate
SELECT
    ROUND(100.0 * SUM(churn) / COUNT(*), 2) AS churn_rate_pct,
    COUNT(*) AS total_customers
FROM customers;

-- 2. Churn rate by contract type (which contracts leak the most revenue?)
SELECT
    contract_type,
    COUNT(*) AS customers,
    ROUND(100.0 * SUM(churn) / COUNT(*), 2) AS churn_rate_pct
FROM customers
GROUP BY contract_type
ORDER BY churn_rate_pct DESC;

-- 3. Impact of recent price increases on churn
SELECT
    price_increase_flag,
    ROUND(100.0 * SUM(churn) / COUNT(*), 2) AS churn_rate_pct
FROM customers
GROUP BY price_increase_flag;

-- 4. High-risk cohort: usage drop + complaints + low satisfaction
SELECT
    customer_id, tenure_months, usage_change_pct,
    num_complaints_60d, satisfaction_score, monthly_charges
FROM customers
WHERE usage_change_pct < -20
  AND num_complaints_60d >= 1
  AND satisfaction_score <= 2
ORDER BY usage_change_pct ASC;

-- 5. Revenue at risk (sum of monthly charges for predicted/likely churners)
SELECT
    ROUND(SUM(monthly_charges), 2) AS monthly_revenue_at_risk
FROM customers
WHERE churn = 1;

-- 6. Tenure buckets vs churn (early-life churn is usually the biggest lever)
SELECT
    CASE
        WHEN tenure_months <= 6 THEN '0-6 mo'
        WHEN tenure_months <= 12 THEN '7-12 mo'
        WHEN tenure_months <= 24 THEN '13-24 mo'
        ELSE '24+ mo'
    END AS tenure_bucket,
    COUNT(*) AS customers,
    ROUND(100.0 * SUM(churn) / COUNT(*), 2) AS churn_rate_pct
FROM customers
GROUP BY tenure_bucket
ORDER BY MIN(tenure_months);

-- 7. Support burden vs churn
SELECT
    support_calls,
    COUNT(*) AS customers,
    ROUND(100.0 * SUM(churn) / COUNT(*), 2) AS churn_rate_pct
FROM customers
GROUP BY support_calls
ORDER BY support_calls;
