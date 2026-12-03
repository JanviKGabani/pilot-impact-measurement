-- Step 4: difference-in-differences inputs.

-- name: panel
-- Center-week panel: one row per center per week, with the flags the regression needs.
SELECT
    center_id,
    region,
    pilot,
    week,
    week >= 30                     AS post,
    treated,                       -- pilot AND post: the tool is live at this center this week
    calls,
    aht_sec,
    LN(aht_sec)                    AS log_aht,
    csat
FROM center_weekly
ORDER BY center_id, week;

-- name: did_2x2
-- The classic 2x2 table: mean AHT by group (pilot vs other) and period (before vs after week 30).
-- DiD = (pilot after - pilot before) - (other after - other before).
WITH m AS (
    SELECT pilot, week >= 30 AS post, AVG(aht_sec) AS aht
    FROM center_weekly GROUP BY ALL
)
SELECT
    MAX(aht) FILTER (WHERE pilot AND NOT post)       AS pilot_before,
    MAX(aht) FILTER (WHERE pilot AND post)           AS pilot_after,
    MAX(aht) FILTER (WHERE NOT pilot AND NOT post)   AS other_before,
    MAX(aht) FILTER (WHERE NOT pilot AND post)       AS other_after,
    (MAX(aht) FILTER (WHERE pilot AND post) - MAX(aht) FILTER (WHERE pilot AND NOT post))
  - (MAX(aht) FILTER (WHERE NOT pilot AND post) - MAX(aht) FILTER (WHERE NOT pilot AND NOT post)) AS did_sec
FROM m;
