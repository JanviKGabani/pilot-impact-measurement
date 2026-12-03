-- Step 9: California Proposition 99 (Abadie, Diamond & Hainmueller 2010), state x year panel 1970-2000.
-- {{PATH}} is replaced by the Python loader with the path to the verified CSV.
-- cigsale = cigarette packs sold per person; retprice = retail price (cents); lnincome = log income per
-- person; beer = beer gallons per person; age15to24 = share of population aged 15-24.

-- name: load
CREATE OR REPLACE TABLE smoking AS
SELECT state, CAST(year AS INTEGER) AS year, cigsale, lnincome, beer, age15to24, retprice
FROM read_csv_auto('{{PATH}}');

-- name: panel
SELECT state, year, cigsale FROM smoking ORDER BY state, year;

-- name: predictors
-- The seven predictors of the paper's Table 1, one row per state. AVG ignores missing years.
SELECT
    state,
    AVG(lnincome)        FILTER (WHERE year BETWEEN 1980 AND 1988) AS ln_income,
    100 * AVG(age15to24) FILTER (WHERE year BETWEEN 1980 AND 1988) AS pct_age_15_24,
    AVG(retprice)        FILTER (WHERE year BETWEEN 1980 AND 1988) AS retail_price,
    AVG(beer)            FILTER (WHERE year BETWEEN 1984 AND 1988) AS beer,
    MAX(cigsale)         FILTER (WHERE year = 1988)                AS cigsale_1988,
    MAX(cigsale)         FILTER (WHERE year = 1980)                AS cigsale_1980,
    MAX(cigsale)         FILTER (WHERE year = 1975)                AS cigsale_1975
FROM smoking
GROUP BY state
ORDER BY state;
