-- 1. Row counts across core tables
SELECT 'plans' AS table_name, COUNT(*) AS row_count FROM plans
UNION ALL
SELECT 'subscribers', COUNT(*) FROM subscribers
UNION ALL
SELECT 'recharges', COUNT(*) FROM recharges
UNION ALL
SELECT 'tickets', COUNT(*) FROM tickets;

-- 2. Subscriber ID uniqueness check
SELECT COUNT(*) AS total_rows, COUNT(DISTINCT subscriber_id) AS unique_ids
FROM subscribers;

-- 3. Recharge status breakdown & numeric amount check
SELECT status, COUNT(*) AS txn_count, ROUND(SUM(amount_inr), 2) AS total_amount_inr
FROM recharges
GROUP BY status
ORDER BY txn_count DESC;

-- 4. Orphan recharges (subscriber_id not in subscribers)
SELECT COUNT(*) AS orphan_recharge_rows
FROM recharges r
LEFT JOIN subscribers s ON r.subscriber_id = s.subscriber_id
WHERE s.subscriber_id IS NULL;

-- 5. Churn rate summary
SELECT churned, COUNT(*) AS sub_count, ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM subscribers), 2) AS pct
FROM subscribers
GROUP BY churned;
