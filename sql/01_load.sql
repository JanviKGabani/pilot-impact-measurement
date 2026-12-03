-- Step 1: load the simulated CSVs into DuckDB tables.
-- {{SIM_DIR}} is replaced by the Python loader with the absolute path to data/sim.

CREATE OR REPLACE TABLE centers AS
SELECT * FROM read_csv_auto('{{SIM_DIR}}/centers.csv');

CREATE OR REPLACE TABLE agents AS
SELECT * FROM read_csv_auto('{{SIM_DIR}}/agents.csv');

CREATE OR REPLACE TABLE agent_weekly AS
SELECT * FROM read_csv_auto('{{SIM_DIR}}/agent_weekly.csv');

CREATE OR REPLACE TABLE ab_agents AS
SELECT * FROM read_csv_auto('{{SIM_DIR}}/ab_agents.csv');

CREATE OR REPLACE TABLE ab_agent_weekly AS
SELECT * FROM read_csv_auto('{{SIM_DIR}}/ab_agent_weekly.csv');

-- Center-week view: the unit of analysis for diff-in-diff and synthetic control.
-- AHT is call-weighted (total handle seconds / total calls), which is how contact centers report it.
CREATE OR REPLACE VIEW center_weekly AS
SELECT
    w.center_id,
    c.region,
    c.pilot,
    w.week,
    MIN(w.week_start)                                   AS week_start,
    BOOL_OR(w.treated)                                  AS treated,
    COUNT(*)                                            AS agents_active,
    CAST(SUM(w.calls) AS BIGINT)                        AS calls,
    SUM(w.calls * w.aht_sec) / SUM(w.calls)             AS aht_sec,
    SUM(w.csat_satisfied) * 1.0 / SUM(w.csat_surveys)   AS csat
FROM agent_weekly w
JOIN centers c USING (center_id)
GROUP BY ALL;
