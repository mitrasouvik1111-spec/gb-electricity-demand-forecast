"""Download hourly weather for 5 GB cities from Open-Meteo (free, no key).

- archive:  observed (reanalysis) weather 2020 onwards, used for training
- forecast: the forecast issued the day before (previous_day1), used for the test period,
            so the model only sees weather that was known when a day-ahead forecast is made

Usage: python fetch_weather.py --out path/to/folder
"""
import argparse, json, time, urllib.request
from pathlib import Path

CITIES = {  # name: (lat, lon, weight ~ share of GB population in the surrounding region)
    "London": (51.51, -0.13, 0.35), "Birmingham": (52.48, -1.90, 0.20), "Manchester": (53.48, -2.24, 0.20),
    "Bristol": (51.45, -2.59, 0.13), "Glasgow": (55.86, -4.25, 0.12),
}
VARS = ["temperature_2m", "shortwave_radiation", "wind_speed_10m"]


def get(url):
    for i in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.load(r)
        except Exception:
            time.sleep(10 * (i + 1))
    raise RuntimeError(url)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--end", default="2026-12-20")
    out = Path(ap.parse_args().out); args = ap.parse_args(); out.mkdir(parents=True, exist_ok=True)
    for name, (lat, lon, w) in CITIES.items():
        a = get(f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
                f"&start_date=2020-01-01&end_date={args.end}&hourly={','.join(VARS)}&timezone=UTC")
        f = get(f"https://previous-runs-api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
                f"&start_date=2024-06-01&end_date={args.end}&hourly={','.join(v + '_previous_day1' for v in VARS)}&timezone=UTC")
        (out / f"weather_{name}.json").write_text(json.dumps({"weight": w, "archive": a["hourly"], "forecast": f["hourly"]}))
        print(name, len(a["hourly"]["time"]), len(f["hourly"]["time"]))
        time.sleep(3)


if __name__ == "__main__":
    main()
