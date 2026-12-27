# Forecasting Great Britain's electricity demand a day ahead, against the grid operator

Every morning the National Energy System Operator (NESO) publishes a forecast of electricity demand for every half-hour of the next day. I built my own day-ahead forecast from open data only, then tested both on **23 months (Jan 2025 – Nov 2026) that my model never saw**, scoring every half-hour against NESO's own measured demand.

The test is strict: my forecast only uses information available at 09:00 the day before, including **the weather *forecast* issued that day, not the weather that actually happened**.

**Tools:** SQL (DuckDB) to load and align six years of half-hourly demand files and NESO's published forecasts. Python (LightGBM, pandas, matplotlib) for a three-part forecasting model, benchmarks and charts.

---

## Key findings

| | Result |
|---|---|
| Naive benchmark (same half-hour last week) | 8.44% average error |
| **My model** | **4.23%** |
| **Grid operator (NESO)** | **2.90%** |
| My model if rooftop solar and small wind output were known | **2.91%**, level with NESO |
| Average of my forecast and NESO's, at the **daily peak** | **1.93%** vs NESO's 2.19%: **12% less error** at the half-hour that matters most for the grid |
| Rooftop solar capacity, 2020 → 2026 | 13.5 GW → 25.0 GW; summer midday demand on the grid fell 18% since 2022 |
| Cold weather | Each 1°C colder adds about **1 GW** to weekday teatime demand (below 12°C) |

**The honest headline:** NESO's forecast is better overall, and it beat mine in every one of the 23 months. But the breakdown shows *why*. On underlying demand (people, homes and businesses) my model matches NESO. Almost all of the gap comes from estimating how much **rooftop solar and small wind** will generate, from just five weather points.

---

## 1. What the forecasts look like

![Two weeks of forecasts](reports/1_forecast_fortnight.png)

Two weeks in January 2026, each forecast made the morning before. Both track the daily shape, the evening peak and the weekend dip. My model misses more on individual peaks and troughs.

## 2. Accuracy on 23 unseen months

![Accuracy](reports/2_accuracy.png)

| Forecast | Mean absolute % error | Mean absolute error |
|---|---|---|
| Same half-hour last week | 8.44% | 2,146 MW |
| My model | 4.23% | 1,033 MW |
| Grid operator (NESO) | **2.90%** | **721 MW** |
| Average of mine and NESO's | 2.98% | 733 MW |

Averaging the two forecasts doesn't beat NESO across all half-hours. It does at the **daily peak** (1.93% vs 2.19%) and over **bank holidays and Christmas** (3.15% vs 3.21%), where an independent second opinion helps most.

![Monthly error](reports/3_monthly_error.png)

## 3. Where the error comes from

![Error sources](reports/6_error_sources_and_solar.png)

I forecast demand in three parts, then combine them:

1. **Underlying demand**: what homes and businesses use, before any small-scale generation.
2. **Small solar output**, as a share of installed capacity.
3. **Small wind output**, as a share of installed capacity.

Demand on the grid = underlying demand − small solar − small wind.

Building up the error step by step (left chart):
- **Underlying demand alone: 2.91%**, the same as NESO's whole forecast.
- **Estimating solar and wind output** from five cities' sunshine and wind adds **0.72 points**.
- **Using the weather forecast** instead of actual weather adds **0.60 points**, even though the day-ahead temperature forecast was off by only 0.78°C on average.

Why it matters (right chart): rooftop and small solar capacity nearly **doubled from 13.5 GW to 25 GW**, so demand on the grid on summer middays fell from 24.1 GW (2022) to 19.8 GW (2026). A cloudy day now changes midday demand by several gigawatts.

![Time of day](reports/4_time_of_day_and_drivers.png)

- **Midday is the hardest time to forecast** for both NESO and me, because of rooftop solar. My error peaks near 7% around 1pm; NESO's near 4.8%.
- The strongest drivers of underlying demand are **demand a week ago** (same weekday), demand two days ago, time of day and the last 24 hours' temperature.

## 4. Temperature: the main driver of winter demand

![Temperature response](reports/5_temperature_response.png)

On weekday early evenings (4:30–7pm, 2023–2024), each **1°C colder adds about 1 GW** of demand below 12°C, roughly the output of a large power station.

---

## Method

| Step | Detail |
|---|---|
| Demand data | NESO Historic Demand Data, half-hourly, 2020 – Dec 2026: national demand plus NESO's estimates of small solar and wind generation and their installed capacity |
| Benchmark | NESO's day-ahead half-hourly forecasts as published (~09:45 the day before), with NESO's own outturn. Every forecast is scored against that outturn |
| Weather | Open-Meteo: observed (reanalysis) weather for training; for the test period, the **forecast issued the day before** (`previous_day1`). Temperature, sunshine and wind for London, Birmingham, Manchester, Bristol and Glasgow, weighted roughly by population |
| Information cut-off | Only data known at 09:00 the day before: demand two days ago and a week ago (same half-hour), yesterday morning's demand up to 08:00, calendar, bank holidays, and the weather forecast |
| Models | Three LightGBM models: underlying demand (absolute-error loss), plus solar and wind output as a share of installed capacity, so they scale up as capacity grows |
| Training | 2020 – 2024, excluding the first Covid lockdown (Mar–Jul 2020). Mid-2024 onward used for early stopping, then the models are refitted on all training data |
| SQL | Six yearly files with three different date formats, harmonised and joined to NESO's forecasts in [`sql/01_load.sql`](sql/01_load.sql) |

## Limitations

- **NESO has more information**, including near-real-time demand, detailed solar and wind forecasts, and many weather stations. My model uses five weather points and published data. This compares open data with the operator's full system, not like with like.
- **The "solar and wind known" figure** uses NESO's own estimates of small solar and wind output, which are themselves estimates rather than metered values.
- **One train/test split.** A rolling-origin test would give a range rather than one number.
- **Clock-change days:** the extra or missing half-hours on the two clock-change days each year are dropped.

## Run it yourself

```bash
pip install -r requirements.txt
# 1. Demand: NESO "Historic Demand Data" yearly CSVs (2020-2026) saved as d2020.csv ... d2026.csv
#    https://www.neso.energy/data-portal/historic-demand-data
#    NESO forecasts: "Day Ahead Half Hourly Demand Forecast Performance" saved as perf.csv
#    Bank holidays: https://www.gov.uk/bank-holidays.json saved as bank_holidays.json
# 2. Weather (free API, no key):
python fetch_weather.py --out path/to/folder/weather
# 3. Run (about 1 minute):
python run.py --data path/to/folder
```

Raw data isn't committed. Charts and tables in `reports/` are rebuilt by `run.py`, with headline numbers in [`reports/summary.json`](reports/summary.json).

*Data: National Energy System Operator, licensed under the NESO Open Data Licence; weather from [Open-Meteo](https://open-meteo.com) (CC BY 4.0); bank holidays from GOV.UK (Open Government Licence).*
