"""Day-ahead forecast of Great Britain's half-hourly electricity demand, benchmarked against
the grid operator (NESO).

Training uses observed weather (2020-2024). The test period (2025 - Nov 2026) uses only the weather
forecast issued the day before, so the comparison with NESO's published day-ahead forecast is fair.

Usage: python run.py --data path/to/folder   (see README for the files it expects)
"""
import argparse
import json
import warnings
from pathlib import Path

import duckdb
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
REPORTS = ROOT / "reports"
RED, NAVY, GREY, TEAL, GOLD = "#c0392b", "#1b365d", "#8a8f98", "#16a085", "#d68910"
TEST_START, TEST_END = pd.Timestamp("2025-01-01"), pd.Timestamp("2026-11-30")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 110, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 11,
                     "axes.grid": True, "grid.alpha": .25})

CAL = ["sp", "dow", "doy_sin", "doy_cos", "holiday", "xmas"]
UF = CAL + ["temp", "temp_24h", "temp_min_day", "solar_rad", "wind",
            "und_lag2", "und_lag7", "und_lag2_daymean", "d1_morning", "d1_morning_ratio"]   # underlying demand
SF = ["sp", "doy_sin", "doy_cos", "solar_rad", "temp"]                                     # solar capacity factor
WF = ["sp", "doy_sin", "doy_cos", "wind", "temp"]                                          # wind capacity factor
FEATURES = sorted(set(UF + SF + WF))


def save(fig, name):
    fig.savefig(REPORTS / name, bbox_inches="tight"); plt.close(fig)


def mape(y, f):
    return float(np.mean(np.abs(f - y) / y))


# ---------------------------------------------------------------- weather
def load_weather(folder):
    """Population-weighted average of 5 cities, hourly -> half-hourly (UTC)."""
    obs, fc, wsum = None, None, 0
    for f in sorted(Path(folder).glob("weather_*.json")):
        j = json.loads(f.read_text())
        w = j["weight"]; wsum += w
        a = pd.DataFrame(j["archive"]).set_index("time")
        b = pd.DataFrame(j["forecast"]).set_index("time")
        b.columns = [c.replace("_previous_day1", "") for c in b.columns]
        obs = a * w if obs is None else obs + a * w
        fc = b * w if fc is None else fc + b * w
    out = {}
    for name, df in [("obs", obs), ("fc", fc)]:
        df = (df / wsum).rename(columns={"temperature_2m": "temp", "shortwave_radiation": "solar_rad",
                                         "wind_speed_10m": "wind"})
        df.index = pd.to_datetime(df.index)
        df = df.resample("30min").interpolate()
        df["temp_24h"] = df["temp"].rolling(48, min_periods=1).mean()
        df["temp_min_day"] = df.groupby(df.index.date)["temp"].transform("min")
        out[name] = df
    return out


def settlement_time(dt, sp):
    """UK settlement period 1 starts at 00:00 local time. Convert to UTC start time."""
    local = pd.to_datetime(dt) + pd.to_timedelta((sp - 1) * 30, unit="min")
    return local.dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC").dt.tz_localize(None)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True)
    data = Path(ap.parse_args().data); REPORTS.mkdir(exist_ok=True)

    con = duckdb.connect()
    sql = (ROOT / "sql" / "01_load.sql").read_text(encoding="utf-8")
    files = "[" + ", ".join(f"'{p.as_posix()}'" for p in sorted(data.glob("d20*.csv"))) + "]"
    con.execute(sql.replace("{demand_files}", files).replace("{perf_file}", f"'{(data / 'perf.csv').as_posix()}'"))
    df = con.execute("select * from demand_lags order by dt, sp").df()
    neso = con.execute("select * from neso_forecast").df()
    df["dt"] = pd.to_datetime(df["dt"]); neso["dt"] = pd.to_datetime(neso["dt"])

    # calendar
    hols = json.loads((data / "bank_holidays.json").read_text(encoding="utf-8"))
    hol = {pd.Timestamp(e["date"]) for e in hols["england-and-wales"]["events"]}
    # gov.uk file starts in 2018-2019; add earlier England & Wales holidays used in training
    hol |= {pd.Timestamp(d) for d in ["2020-01-01", "2020-04-10", "2020-04-13", "2020-05-08", "2020-05-25",
                                       "2020-08-31", "2020-12-25", "2020-12-28"]}
    df["dow"] = df["dt"].dt.dayofweek
    doy = df["dt"].dt.dayofyear
    df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    df["holiday"] = df["dt"].isin(hol).astype(int)
    md = df["dt"].dt.month * 100 + df["dt"].dt.day
    df["xmas"] = ((md >= 1222) | (md <= 102)).astype(int)
    df["ts"] = settlement_time(df["dt"], df["sp"])
    # D-1 morning (SP 1-16, to 08:00): known when the forecast is made at 09:00 the day before
    morn = df[df["sp"] <= 16].groupby("dt")["und"].mean()
    df["d1_morning"] = (df["dt"] - pd.Timedelta(days=1)).map(morn)
    df["d1_morning_ratio"] = df["d1_morning"] / (df["dt"] - pd.Timedelta(days=2)).map(morn)
    df = df.dropna(subset=["ts", "und_lag2", "und_lag7", "d1_morning_ratio"])
    df = df[df["sp"] <= 48]

    W = load_weather(data / "weather")
    wcols = ["temp", "temp_24h", "temp_min_day", "solar_rad", "wind"]
    obs = df.join(W["obs"][wcols], on="ts")
    fcw = df.join(W["fc"][wcols], on="ts")

    # exclude the first Covid lockdown from training
    lock = (obs["dt"] >= "2020-03-23") & (obs["dt"] <= "2020-07-31")
    train = obs[(obs["dt"] < TEST_START) & ~lock].dropna(subset=FEATURES)
    valid_cut = pd.Timestamp("2024-07-01")
    tr, va = train[train["dt"] < valid_cut], train[train["dt"] >= valid_cut]

    params = dict(objective="regression_l1", learning_rate=0.03, num_leaves=63, min_data_in_leaf=50,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=7)

    def fit(feats, y_fn, obj):
        p = params | {"objective": obj}
        m = lgb.train(p, lgb.Dataset(tr[feats], y_fn(tr)), 4000, valid_sets=[lgb.Dataset(va[feats], y_fn(va))],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
        return lgb.train(p, lgb.Dataset(train[feats], y_fn(train)), m.best_iteration), m.best_iteration

    # three parts: underlying demand, rooftop/small solar output, small wind output.
    # Solar and wind are modelled as a share of installed capacity, so the forecast scales as capacity grows.
    mu, it_u = fit(UF, lambda d: d["und"], "regression_l1")
    ms, it_s = fit(SF, lambda d: d["solar_gen"] / d["solar_cap"], "regression")
    mw, it_w = fit(WF, lambda d: d["wind_gen"] / d["wind_cap"], "regression")
    best = {"underlying": it_u, "solar": it_s, "wind": it_w}

    def predict(d):
        u = mu.predict(d[UF])
        s_ = np.clip(ms.predict(d[SF]), 0, 1) * d["solar_cap"].to_numpy()
        w_ = np.clip(mw.predict(d[WF]), 0, 1) * d["wind_cap"].to_numpy()
        return u - s_ - w_, u, s_, w_

    test = fcw[(fcw["dt"] >= TEST_START) & (fcw["dt"] <= TEST_END)].dropna(subset=FEATURES).copy()
    test_obs = obs.loc[test.index]
    test["lgb"], test["u_hat"], test["s_hat"], test["w_hat"] = predict(test)
    test["lgb_perfect_weather"] = predict(test_obs)[0]
    # if solar and wind output were known exactly, only the underlying-demand error would remain
    test["lgb_known_solar_wind"] = test["u_hat"] - test["solar_gen"] - test["wind_gen"]
    test["naive"] = test["nd_lag7"]
    test = test.merge(neso, on=["dt", "sp"], how="inner")
    # score everything against NESO's own published outturn
    y = test["outturn"].to_numpy()

    R = {"train_rows": len(train), "test_rows": len(test), "best_iterations": best,
         "test_start": str(TEST_START.date()), "test_end": str(test["dt"].max().date())}
    R["mape"] = {k: round(mape(y, test[k].to_numpy()), 5) for k in ["naive", "neso_fc", "lgb", "lgb_perfect_weather", "lgb_known_solar_wind"]}
    test["blend"] = (test["lgb"] + test["neso_fc"]) / 2
    R["mape"]["blend"] = round(mape(y, test["blend"].to_numpy()), 5)
    R["mae_mw"] = {k: round(float(np.mean(np.abs(test[k] - y)))) for k in ["naive", "neso_fc", "lgb", "blend"]}

    test["month"] = test["dt"].dt.to_period("M").dt.to_timestamp()
    for k in ["naive", "neso_fc", "lgb", "blend"]:
        test[f"ape_{k}"] = np.abs(test[k] - test["outturn"]) / test["outturn"]
    monthly = test.groupby("month")[[f"ape_{k}" for k in ["naive", "neso_fc", "lgb", "blend"]]].mean()
    monthly.to_csv(REPORTS / "monthly_mape.csv")
    R["months_lgb_beats_neso"] = int((monthly["ape_lgb"] < monthly["ape_neso_fc"]).sum())
    R["months_total"] = int(len(monthly))
    by_sp = test.groupby("sp")[["ape_neso_fc", "ape_lgb"]].mean()
    by_sp.to_csv(REPORTS / "mape_by_half_hour.csv")

    # daily peak
    pk = test.loc[test.groupby("dt")["outturn"].idxmax()]
    R["peak_mape"] = {k: round(mape(pk["outturn"].to_numpy(), pk[k].to_numpy()), 5) for k in ["neso_fc", "lgb", "blend"]}
    # where errors concentrate
    test["dtype"] = np.where(test["holiday"] + test["xmas"] > 0, "Holidays & Christmas",
                             np.where(test["dow"] >= 5, "Weekends", "Weekdays"))
    R["mape_by_daytype"] = test.groupby("dtype")[["ape_neso_fc", "ape_lgb", "ape_blend"]].mean().round(4).to_dict("index")
    # weather forecast cost
    R["weather_forecast_cost_pp"] = round((R["mape"]["lgb"] - R["mape"]["lgb_perfect_weather"]) * 100, 3)
    temp_err = (W["fc"]["temp"] - W["obs"]["temp"]).loc[str(TEST_START.date()):str(TEST_END.date())]
    R["temp_forecast_mae_c"] = round(float(temp_err.abs().mean()), 2)
    R["solar_wind_cost_pp"] = round((R["mape"]["lgb_perfect_weather"] - R["mape"]["lgb_known_solar_wind"]) * 100, 3)
    R["solar_mae_mw"] = round(float(np.mean(np.abs(test["s_hat"] - test["solar_gen"]))))
    R["wind_mae_mw"] = round(float(np.mean(np.abs(test["w_hat"] - test["wind_gen"]))))
    sc = obs.groupby(obs["dt"].dt.year)["solar_cap"].max()
    R["solar_capacity_mw"] = {int(k): int(v) for k, v in sc.items()}
    mid = obs[(obs["sp"].between(25, 27)) & (obs["dt"].dt.month.isin([6, 7]))]
    R["midday_june_july_nd_mw"] = {int(k): round(float(v)) for k, v in mid.groupby(mid["dt"].dt.year)["nd"].mean().items()}

    imp = pd.Series(mu.feature_importance("gain"), index=UF).sort_values()
    imp = imp / imp.sum()
    imp.to_csv(REPORTS / "feature_importance.csv")

    # ---------------- charts
    # 1. a fortnight of forecasts
    wk = test[(test["dt"] >= "2026-01-05") & (test["dt"] < "2026-01-19")].sort_values("ts")
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.plot(wk["ts"], wk["outturn"] / 1000, color="black", lw=2, label="Actual demand")
    ax.plot(wk["ts"], wk["neso_fc"] / 1000, color=GOLD, lw=1.4, label="Grid operator (NESO) day-ahead")
    ax.plot(wk["ts"], wk["lgb"] / 1000, color=RED, lw=1.4, ls="--", label="My model (LightGBM) day-ahead")
    ax.set_ylabel("GW"); ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.set_title("Two weeks in January 2026: forecasts made the morning before, half-hour by half-hour")
    save(fig, "1_forecast_fortnight.png")

    # 2. accuracy league table
    names = {"naive": "Same time last week", "lgb": "My model (LightGBM)", "neso_fc": "Grid operator (NESO)",
             "blend": "Average of mine + NESO"}
    order = ["naive", "lgb", "neso_fc", "blend"]
    vals = [R["mape"][k] for k in order]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    bars = ax.barh([names[k] for k in order][::-1], vals[::-1], color=[GREY, RED, GOLD, TEAL][::-1])
    for b, v in zip(bars, vals[::-1]):
        ax.text(v + .0008, b.get_y() + b.get_height() / 2, f"{v:.2%}", va="center", fontweight="bold")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel(f"Mean absolute % error, every half-hour {R['test_start']} to {R['test_end']}")
    ax.set_title("Day-ahead accuracy on 23 months the model never saw")
    save(fig, "2_accuracy.png")

    # 3. monthly
    fig, ax = plt.subplots(figsize=(12, 4))
    for k, c in [("neso_fc", GOLD), ("lgb", RED), ("blend", TEAL)]:
        ax.plot(monthly.index, monthly[f"ape_{k}"], marker="o", ms=4, color=c, lw=2, label=names[k])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.set_title("Month by month: errors rise in winter and at Christmas for everyone")
    ax.legend(frameon=False)
    save(fig, "3_monthly_error.png")

    # 4. time of day + feature importance
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axs[0]
    hrs = (by_sp.index - 1) / 2
    ax.plot(hrs, by_sp["ape_neso_fc"], color=GOLD, lw=2, label=names["neso_fc"])
    ax.plot(hrs, by_sp["ape_lgb"], color=RED, lw=2, label=names["lgb"])
    ax.set_xticks(range(0, 25, 3)); ax.set_xlabel("Hour of day (UK time)")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.set_title("Error by time of day: midday is hardest (rooftop solar)"); ax.legend(frameon=False)
    ax = axs[1]
    nice = {"sp": "Half-hour of day", "dow": "Day of week", "doy_sin": "Season (sin)", "doy_cos": "Season (cos)",
            "holiday": "Bank holiday", "xmas": "Christmas period", "temp": "Temperature", "temp_24h": "Temperature, 24h avg",
            "temp_min_day": "Day's minimum temperature", "solar_rad": "Sunshine", "solar_x_cap": "Sunshine x solar capacity",
            "wind": "Wind speed", "wind_x_cap": "Wind x wind capacity", "nd_lag2": "Demand 2 days ago",
            "und_lag7": "Demand a week ago", "und_lag2_daymean": "Daily demand 2 days ago",
            "und_lag2": "Demand 2 days ago", "d1_morning": "Yesterday morning's demand", "d1_morning_ratio": "Yesterday morning vs day before"}
    top = imp.tail(10)
    ax.barh([nice[i] for i in top.index], top.values, color=NAVY)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_title("What drives underlying demand (share of model gain)")
    save(fig, "4_time_of_day_and_drivers.png")

    # 5. temperature response
    s = obs[(obs["dt"] >= "2023-01-01") & (obs["dt"] < "2025-01-01") & (obs["sp"].between(34, 38))
            & (obs["dow"] < 5) & (obs["holiday"] == 0) & (obs["xmas"] == 0)]
    daily = s.groupby("dt").agg(nd=("nd", "mean"), temp=("temp_24h", "mean")).dropna()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.scatter(daily["temp"], daily["nd"] / 1000, s=9, alpha=.5, color=NAVY)
    b = np.polyfit(daily["temp"], daily["nd"] / 1000, 2); xs = np.linspace(daily["temp"].min(), daily["temp"].max(), 100)
    ax.plot(xs, np.polyval(b, xs), color=RED, lw=2)
    cold = daily[daily["temp"] < 12]
    slope = np.polyfit(cold["temp"], cold["nd"], 1)[0]
    R["mw_per_degree_below_12c"] = round(float(-slope))
    ax.set_xlabel("Average temperature over the previous 24h (°C)"); ax.set_ylabel("Weekday early-evening demand (GW)")
    ax.set_title(f"Each 1°C colder adds about {-slope / 1000:.1f} GW at teatime (below 12°C)")
    save(fig, "5_temperature_response.png")

    # 6. where the gap to NESO comes from
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"wspace": .35})
    ax = axs[0]
    steps = [("Underlying\ndemand only", R["mape"]["lgb_known_solar_wind"], NAVY),
             ("+ estimate solar\n& wind output", R["mape"]["lgb_perfect_weather"], RED),
             ("+ weather\nforecast error", R["mape"]["lgb"], RED),
             ("Grid operator\n(NESO)", R["mape"]["neso_fc"], GOLD)]
    bars = ax.bar([x[0] for x in steps], [x[1] for x in steps], color=[x[2] for x in steps])
    for b_, (_, v, _) in zip(bars, steps):
        ax.text(b_.get_x() + b_.get_width() / 2, v + .0005, f"{v:.2%}", ha="center", fontweight="bold")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1)); ax.tick_params(axis="x", labelsize=9)
    ax.set_title("Building up my error: the gap is rooftop solar and wind")
    ax = axs[1]
    yrs = sorted(R["solar_capacity_mw"])
    ax.bar([str(y) for y in yrs], [R["solar_capacity_mw"][y] / 1000 for y in yrs], color=GOLD, label="Small solar capacity (GW)")
    ax2 = ax.twinx()
    ax2.plot([str(y) for y in yrs], [R["midday_june_july_nd_mw"][y] / 1000 for y in yrs], color=NAVY, marker="o", lw=2,
             label="Midday demand on the grid, Jun-Jul (GW)")
    ax.set_ylabel("Solar capacity, GW"); ax2.set_ylabel("Midday grid demand, GW"); ax2.grid(False)
    ax.set_title("More rooftop solar, less midday demand on the grid")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="lower left", fontsize=8)
    save(fig, "6_error_sources_and_solar.png")

    (REPORTS / "summary.json").write_text(json.dumps(R, indent=1, default=float), encoding="utf-8")
    print(json.dumps(R, indent=1, default=float))


if __name__ == "__main__":
    main()
