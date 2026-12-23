"""Turns the bike sharing data of Washington, D.C. into assets/data/bikes.csv.

    python3 training/build_bikes.py day.csv

day.csv comes from the UCI Machine Learning Repository (https://doi.org/10.24432/C5W894, CC BY 4.0,
Hadi Fanaee-T, 2013). The original stores scaled weather. Here it is in degrees, percent and km/h.
"""
import pathlib
import sys

import pandas as pd

day = pd.read_csv(sys.argv[1])
table = pd.DataFrame({
    "date": day.dteday,
    "rides": day.cnt,
    "temp": (day.temp * 47 - 8).round(1),
    "humidity": (day.hum * 100).round().astype(int),
    "wind": (day.windspeed * 67).round(1),
    "sky": day.weathersit.map({1: "clear", 2: "cloudy", 3: "wet"}),
    "workday": day.workingday,
})
table.to_csv(pathlib.Path(__file__).parent.parent / "assets/data/bikes.csv", index=False)
print(table.describe().round(1).to_string())
