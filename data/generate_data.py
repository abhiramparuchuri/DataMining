"""
Generate a realistic but intentionally *messy* dataset for the refresher.

Domain: daily ride-share / bike-share demand for a city over ~2 years.

We bake in real signal (seasonality, weather effects, weekday patterns) so the
EDA and machine-learning notebooks have something genuine to find, then we dirty
the data on purpose (missing values, duplicates, inconsistent labels, impossible
values) so the cleaning notebook has real work to do.

Run:  python data/generate_data.py
Output: data/raw_rides.csv
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)  # reproducible

START = "2023-01-01"
N_DAYS = 731  # two full years incl. a leap-ish span


def build_clean_frame() -> pd.DataFrame:
    dates = pd.date_range(START, periods=N_DAYS, freq="D")
    doy = dates.dayofyear.to_numpy()

    # Season from month (meteorological)
    month = dates.month.to_numpy()
    season = np.select(
        [np.isin(month, [12, 1, 2]), np.isin(month, [3, 4, 5]),
         np.isin(month, [6, 7, 8]), np.isin(month, [9, 10, 11])],
        ["winter", "spring", "summer", "fall"],
        default="winter",
    )

    # Temperature: smooth yearly sinusoid (peak ~ mid-July) + noise, in Celsius
    temp = 15 + 12 * np.sin(2 * np.pi * (doy - 105) / 365) + RNG.normal(0, 2.5, N_DAYS)

    # Humidity loosely tied to season + noise (0-100)
    humidity = np.clip(60 + 15 * np.sin(2 * np.pi * (doy - 200) / 365)
                       + RNG.normal(0, 8, N_DAYS), 20, 100)

    # Windspeed (km/h)
    windspeed = np.clip(RNG.gamma(2.0, 6.0, N_DAYS), 0, None)

    # Weather category, biased by humidity
    weather_roll = RNG.random(N_DAYS) + (humidity - 60) / 200
    weather = np.select(
        [weather_roll < 0.45, weather_roll < 0.75, weather_roll < 0.93],
        ["clear", "cloudy", "rain"],
        default="heavy_rain",
    )

    dow = dates.dayofweek.to_numpy()  # 0=Mon ... 6=Sun
    workingday = ((dow < 5)).astype(int)

    # A few fixed public holidays (month, day)
    holidays = {(1, 1), (7, 4), (12, 25), (11, 23), (5, 29)}
    holiday = np.array([(m, d) in holidays for m, d in zip(month, dates.day)]).astype(int)
    workingday = np.where(holiday == 1, 0, workingday)

    # ---- Demand model (the "truth" the ML notebook tries to recover) ----
    temp_effect = -3.0 * (temp - 24) ** 2 + 1500          # peaks near 24C
    weather_penalty = pd.Series(weather).map(
        {"clear": 0, "cloudy": -120, "rain": -450, "heavy_rain": -900}
    ).to_numpy()
    humidity_effect = -4.0 * (humidity - 50)
    wind_effect = -8.0 * windspeed

    base = 1800 + temp_effect + weather_penalty + humidity_effect + wind_effect

    # Registered commuters ride more on working days; casual riders on days off
    registered = np.clip(
        base * (0.85 + 0.30 * workingday) + RNG.normal(0, 120, N_DAYS), 50, None
    )
    casual = np.clip(
        base * (0.55 - 0.30 * workingday + 0.20 * holiday) + RNG.normal(0, 90, N_DAYS),
        10, None,
    )

    df = pd.DataFrame({
        "date": dates,
        "season": season,
        "holiday": holiday,
        "workingday": workingday,
        "weather": weather,
        "temp": np.round(temp, 1),
        "humidity": np.round(humidity, 0),
        "windspeed": np.round(windspeed, 1),
        "casual_riders": casual.round().astype(int),
        "registered_riders": registered.round().astype(int),
    })
    df["total_riders"] = df["casual_riders"] + df["registered_riders"]
    return df


def make_messy(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    n = len(df)

    # 1) Inconsistent season label casing/spelling
    mask = RNG.random(n) < 0.15
    df.loc[mask, "season"] = df.loc[mask, "season"].str.upper()
    mask = RNG.random(n) < 0.05
    df.loc[mask, "season"] = df.loc[mask, "season"].str.capitalize()

    # 2) Missing values scattered through measured columns
    for col, frac in [("temp", 0.03), ("humidity", 0.04),
                      ("windspeed", 0.03), ("weather", 0.02)]:
        idx = RNG.choice(n, size=int(n * frac), replace=False)
        df.loc[idx, col] = np.nan

    # 3) Impossible / outlier sensor readings
    bad_hum = RNG.choice(n, size=6, replace=False)
    df.loc[bad_hum, "humidity"] = RNG.choice([-5, 0, 150, 999], size=6)
    bad_temp = RNG.choice(n, size=4, replace=False)
    df.loc[bad_temp, "temp"] = RNG.choice([-99.0, 250.0], size=4)

    # 4) A handful of exact duplicate rows
    dups = df.sample(8, random_state=1)
    df = pd.concat([df, dups], ignore_index=True)

    # 5) Whitespace noise in a text column
    mask = RNG.random(len(df)) < 0.05
    df.loc[mask, "weather"] = " " + df.loc[mask, "weather"].astype(str) + " "

    # 6) Shuffle so duplicates aren't conveniently at the end
    df = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    return df


if __name__ == "__main__":
    clean = build_clean_frame()
    messy = make_messy(clean)
    out = "data/raw_rides.csv"
    messy.to_csv(out, index=False)
    print(f"Wrote {out}: {messy.shape[0]} rows x {messy.shape[1]} cols")
    print(f"Missing values per column:\n{messy.isna().sum()}")
