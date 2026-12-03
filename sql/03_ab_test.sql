-- Step 2-3: agent-level outcomes for the randomized A/B test.
-- One row per agent: the unit that was randomized is the unit we analyze.

-- name: agent_outcomes
-- Each agent's call-weighted AHT in the pre-period (weeks 18-21, before anyone had the tool)
-- and in the test period (weeks 22-25, treatment agents have the tool).
SELECT
    a.agent_id,
    a."group",
    a.tenure_months,
    SUM(w.calls) FILTER (WHERE w.period = 'pre')                         AS pre_calls,
    SUM(w.calls * w.aht_sec) FILTER (WHERE w.period = 'pre')
        / SUM(w.calls) FILTER (WHERE w.period = 'pre')                   AS pre_aht_sec,
    SUM(w.calls) FILTER (WHERE w.period = 'test')                        AS test_calls,
    SUM(w.calls * w.aht_sec) FILTER (WHERE w.period = 'test')
        / SUM(w.calls) FILTER (WHERE w.period = 'test')                  AS test_aht_sec
FROM ab_agents a
LEFT JOIN ab_agent_weekly w USING (agent_id)
GROUP BY ALL
ORDER BY a.agent_id;

-- name: group_summary
-- Quick SQL view of the result before any statistics: mean, SD and count by group.
WITH agent AS (
    SELECT agent_id, "group",
           SUM(calls * aht_sec) / SUM(calls) AS test_aht_sec
    FROM ab_agent_weekly
    WHERE period = 'test'
    GROUP BY agent_id, "group"
)
SELECT "group",
       COUNT(*)                         AS agents,
       ROUND(AVG(test_aht_sec), 1)      AS mean_aht_sec,
       ROUND(STDDEV_SAMP(test_aht_sec), 1) AS sd_aht_sec
FROM agent
GROUP BY "group" ORDER BY "group";
