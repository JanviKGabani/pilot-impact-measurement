-- Step 8: Card & Krueger (1994) Table 3, rows 1-5, computed in SQL from the store-level table `ck`.
-- fte1 / fte2 = full-time-equivalent employment in wave 1 (Feb-Mar 1992) / wave 2 (Nov-Dec 1992):
--   FTE = full-time + managers + 0.5 * part-time. Permanently closed stores have fte2 = 0;
--   temporarily closed stores have fte2 missing, and fte2_tc0 sets them to 0 (row 5 only).

-- name: table3
WITH rows AS (
    SELECT 1 AS row_num, 'FTE before, all available' AS row_label, nj,
           AVG(fte1) AS est, STDDEV_SAMP(fte1) / SQRT(COUNT(fte1)) AS se, COUNT(fte1) AS n
    FROM ck GROUP BY nj
    UNION ALL
    SELECT 2, 'FTE after, all available', nj,
           AVG(fte2), STDDEV_SAMP(fte2) / SQRT(COUNT(fte2)), COUNT(fte2)
    FROM ck GROUP BY nj
    UNION ALL
    SELECT 3, 'Change in mean FTE (row 2 - row 1)', nj,
           AVG(fte2) - AVG(fte1), NULL, NULL
    FROM ck GROUP BY nj
    UNION ALL
    SELECT 4, 'Change in mean FTE, balanced sample', nj,
           AVG(fte2 - fte1), STDDEV_SAMP(fte2 - fte1) / SQRT(COUNT(fte2 - fte1)), COUNT(fte2 - fte1)
    FROM ck GROUP BY nj
    UNION ALL
    SELECT 5, 'Change, temporarily closed set to 0', nj,
           AVG(fte2_tc0 - fte1), STDDEV_SAMP(fte2_tc0 - fte1) / SQRT(COUNT(fte2_tc0 - fte1)), COUNT(fte2_tc0 - fte1)
    FROM ck GROUP BY nj
)
SELECT * FROM rows ORDER BY row_num, nj;

-- name: table4_sample
-- Table 4 sample: stores with employment in both waves AND starting wages in both waves (or closed).
SELECT *, fte2 - fte1 AS d_fte
FROM ck
WHERE fte2 - fte1 IS NOT NULL
  AND (closed = 1 OR wage_st2 - wage_st IS NOT NULL);
