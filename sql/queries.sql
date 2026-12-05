
-- ============================================================
-- Q1: SUCCESSFUL RECHARGE REVENUE PER PLAN
-- INNER JOIN subscribers, recharges and plans
-- ============================================================

SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue_inr,
    ROUND(AVG(r.amount_inr), 2) AS average_recharge_inr,
    COUNT(DISTINCT s.subscriber_id) AS unique_subscribers
FROM subscribers s
INNER JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE LOWER(r.status) = 'success'
GROUP BY p.plan_id, p.plan_name
ORDER BY total_revenue_inr DESC;


-- ============================================================
-- Q2: SUBSCRIBERS WITH NO SUCCESSFUL RECHARGES
-- LEFT JOIN is required to retain subscribers without matches
-- ============================================================

SELECT
    s.subscriber_id,
    s.city,
    s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND LOWER(r.status) = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;


-- ============================================================
-- Q3: RANK SUBSCRIBERS BY SUCCESSFUL RECHARGE SPENDING
-- RANK, DENSE_RANK and ROW_NUMBER by city
-- ============================================================

WITH subscriber_spending AS (
    SELECT
        s.subscriber_id,
        s.city,
        COALESCE(SUM(r.amount_inr), 0) AS total_successful_recharge_inr
    FROM subscribers s
    LEFT JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
        AND LOWER(r.status) = 'success'
    GROUP BY
        s.subscriber_id,
        s.city
),

ranked_spending AS (
    SELECT
        subscriber_id,
        city,
        total_successful_recharge_inr,

        RANK() OVER (
            PARTITION BY city
            ORDER BY total_successful_recharge_inr DESC
        ) AS spending_rank,

        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY total_successful_recharge_inr DESC
        ) AS spending_dense_rank,

        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY
                total_successful_recharge_inr DESC,
                subscriber_id ASC
        ) AS spending_row_number

    FROM subscriber_spending
)

SELECT *
FROM ranked_spending
ORDER BY city, spending_row_number;


-- ============================================================
-- Q4: RUNNING TOTAL OF SUCCESSFUL RECHARGES FOR TP00010
-- Order by recharge_date and recharge_id
-- ============================================================

SELECT
    recharge_id,
    subscriber_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        PARTITION BY subscriber_id
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010'
    AND LOWER(status) = 'success'
ORDER BY recharge_date, recharge_id;

