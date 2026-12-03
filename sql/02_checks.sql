-- Step 1 sanity checks. Each query is named with "-- name: <key>" so Python can run them one by one.

-- name: row_counts
SELECT 'centers' AS tbl, COUNT(*) AS n_rows FROM centers
UNION ALL SELECT 'agents', COUNT(*) FROM agents
UNION ALL SELECT 'agent_weekly', COUNT(*) FROM agent_weekly
UNION ALL SELECT 'center_weekly', COUNT(*) FROM center_weekly
UNION ALL SELECT 'ab_agents', COUNT(*) FROM ab_agents
UNION ALL SELECT 'ab_agent_weekly', COUNT(*) FROM ab_agent_weekly;

-- name: network_summary
-- Network-wide totals for the year.
SELECT
    COUNT(DISTINCT center_id)                         AS centers,
    COUNT(DISTINCT agent_id)                          AS agents,
    CAST(SUM(calls) AS BIGINT)                        AS total_calls,
    ROUND(SUM(calls * aht_sec) / SUM(calls), 1)       AS aht_sec,
    ROUND(SUM(csat_satisfied) * 100.0 / SUM(csat_surveys), 1) AS csat_pct
FROM agent_weekly;

-- name: pilot_vs_rest_baseline
-- Pre-period (weeks 1-29) comparison: were pilot centers already different before the tool?
SELECT
    pilot,
    COUNT(DISTINCT center_id)                         AS centers,
    ROUND(AVG(aht_sec), 1)                            AS avg_center_week_aht_sec,
    ROUND(AVG(csat) * 100, 1)                         AS avg_csat_pct
FROM center_weekly
WHERE week < 30
GROUP BY pilot ORDER BY pilot;

-- name: naive_2x2
-- The raw 2x2 table behind diff-in-diff: mean center-week AHT by group and period.
SELECT
    pilot,
    ROUND(AVG(aht_sec) FILTER (WHERE week < 30), 1)   AS pre_aht_sec,
    ROUND(AVG(aht_sec) FILTER (WHERE week >= 30), 1)  AS post_aht_sec,
    ROUND(AVG(aht_sec) FILTER (WHERE week >= 30)
        - AVG(aht_sec) FILTER (WHERE week < 30), 1)   AS change_sec
FROM center_weekly
GROUP BY pilot ORDER BY pilot;

-- name: weekly_trend
-- Weekly mean center AHT for pilot vs non-pilot centers (used for the trend chart).
SELECT week, pilot, AVG(aht_sec) AS aht_sec, SUM(calls) AS calls
FROM center_weekly
GROUP BY week, pilot ORDER BY week, pilot;

-- name: ab_balance
-- A/B test: headcount, tenure and pre-period AHT by randomized group (should look similar).
WITH pre AS (   -- each agent's call-weighted AHT in the pre-period
    SELECT agent_id, SUM(calls * aht_sec) / SUM(calls) AS pre_aht_sec
    FROM ab_agent_weekly WHERE period = 'pre' GROUP BY agent_id
)
SELECT
    a."group",
    COUNT(*)                                          AS agents,
    ROUND(AVG(a.tenure_months), 1)                    AS avg_tenure_months,
    ROUND(AVG(p.pre_aht_sec), 1)                      AS avg_pre_aht_sec
FROM ab_agents a
LEFT JOIN pre p USING (agent_id)
GROUP BY a."group" ORDER BY a."group";
