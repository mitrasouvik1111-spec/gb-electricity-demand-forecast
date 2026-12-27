-- 01. Load NESO historic demand (half-hourly, 2020-2026) and NESO's own day-ahead forecasts.
-- File layouts and date formats change between years, so dates are parsed per format.

CREATE OR REPLACE TABLE demand AS
WITH raw AS (
    SELECT replace(SETTLEMENT_DATE, '"', '') AS sd, *
    FROM read_csv({demand_files}, union_by_name = true, all_varchar = true)
)
SELECT
    CASE
        WHEN sd LIKE '____-__-__'  THEN strptime(sd, '%Y-%m-%d')
        WHEN length(sd) = 9        THEN strptime(sd, '%d-%b-%y')     -- 01-Jan-23
        ELSE                            strptime(sd, '%d-%b-%Y')     -- 01-JAN-2024
    END::DATE                                      AS dt,
    CAST(SETTLEMENT_PERIOD AS INTEGER)             AS sp,           -- 1..48 (46/50 on clock-change days)
    CAST(ND AS INTEGER)                            AS nd,           -- national demand, MW
    CAST(EMBEDDED_SOLAR_CAPACITY AS INTEGER)       AS solar_cap,
    CAST(EMBEDDED_WIND_CAPACITY AS INTEGER)        AS wind_cap,
    CAST(EMBEDDED_SOLAR_GENERATION AS INTEGER)     AS solar_gen,       -- NESO estimate of rooftop/small solar
    CAST(EMBEDDED_WIND_GENERATION AS INTEGER)      AS wind_gen
FROM raw
WHERE TRY_CAST(ND AS INTEGER) > 0
QUALIFY row_number() OVER (PARTITION BY dt, sp ORDER BY 1) = 1;

-- NESO day-ahead forecast published ~09:45 the day before, with NESO's own outturn
CREATE OR REPLACE TABLE neso_forecast AS
SELECT
    CAST("Date" AS DATE)                  AS dt,
    CAST(Settlement_Period AS INTEGER)    AS sp,
    CAST(Demand_Forecast AS INTEGER)      AS neso_fc,
    CAST(Demand_Outturn AS INTEGER)       AS outturn
FROM read_csv({perf_file}, all_varchar = true)
QUALIFY row_number() OVER (PARTITION BY dt, sp ORDER BY Publish_Datetime DESC) = 1;

-- Underlying demand = national demand + small solar and wind that sit "behind the meter" of the grid.
-- It has no solar-driven trend, so it can be forecast separately from solar and wind output.
-- Lags: two days back and a week back, same half-hour (known at 09:00 the day before).
CREATE OR REPLACE TABLE demand_lags AS
WITH u AS (SELECT *, nd + solar_gen + wind_gen AS und FROM demand)
SELECT
    d.dt, d.sp, d.nd, d.und, d.solar_cap, d.wind_cap, d.solar_gen, d.wind_gen,
    l2.und                                                         AS und_lag2,
    l7.und                                                         AS und_lag7,
    avg(l2.und) OVER (PARTITION BY d.dt)                           AS und_lag2_daymean,
    l7.nd                                                          AS nd_lag7
FROM u d
LEFT JOIN u l2 ON l2.dt = d.dt - INTERVAL 2 DAY AND l2.sp = d.sp
LEFT JOIN u l7 ON l7.dt = d.dt - INTERVAL 7 DAY AND l7.sp = d.sp;
