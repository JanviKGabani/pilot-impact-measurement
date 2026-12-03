-- Step 7: Cookie Cats A/B test (public data).
-- {{PATH}} is replaced by the Python loader with the path to the verified CSV.

-- name: load
CREATE OR REPLACE TABLE cookie_cats AS
SELECT * FROM read_csv_auto('{{PATH}}');

-- name: group_summary
-- Players and retention by version. gate_30 = control (first gate at level 30), gate_40 = moved gate.
SELECT
    version,
    COUNT(*)                                        AS players,
    CAST(SUM(CAST(retention_1 AS INT)) AS BIGINT)  AS retained_1d,
    ROUND(AVG(CAST(retention_1 AS INT)) * 100, 2)   AS retention_1d_pct,
    CAST(SUM(CAST(retention_7 AS INT)) AS BIGINT)  AS retained_7d,
    ROUND(AVG(CAST(retention_7 AS INT)) * 100, 2)   AS retention_7d_pct,
    MEDIAN(sum_gamerounds)                          AS median_rounds,
    MAX(sum_gamerounds)                             AS max_rounds
FROM cookie_cats
GROUP BY version
ORDER BY version;
