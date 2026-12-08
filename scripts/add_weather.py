import json
import os

import numpy as np
import requests


data_path = "data/processed/nypd_2012_2013.npz"
meta_path = "data/processed/nypd_2012_2013_meta.json"
out_path = "data/processed/nypd_weather_2012_2013.npz"
out_meta_path = "data/processed/nypd_weather_2012_2013_meta.json"

if os.path.exists(out_path):
    raise ValueError("weather data already exists")
if os.path.exists(out_meta_path):
    raise ValueError("weather metadata already exists")

data = np.load(data_path)
counts = data["y"]
f = open(meta_path, "r")
meta = json.load(f)
f.close()
dates = meta["dates"]

url = "https://www.ncei.noaa.gov/access/services/data/v1"
params = {}
params["dataset"] = "daily-summaries"
params["stations"] = "USW00094728"
params["startDate"] = dates[0]
params["endDate"] = dates[len(dates) - 1]
params["dataTypes"] = "TMAX,TMIN,PRCP"
params["format"] = "json"
r = requests.get(url, params=params, timeout=60)
r.raise_for_status()
vals = r.json()

weather = {}
for val in vals:
    day = val["DATE"]
    if day in weather:
        raise ValueError("duplicate weather date")
    if "TMAX" not in val:
        raise ValueError("missing weather value")
    if "TMIN" not in val:
        raise ValueError("missing weather value")
    if "PRCP" not in val:
        raise ValueError("missing weather value")
    high = float(val["TMAX"]) / 10
    low = float(val["TMIN"]) / 10
    rain = float(val["PRCP"]) / 10
    weather[day] = [high, low, rain]

out = np.zeros((len(meta["dates"]), len(meta["cell_ids"]), 4), dtype=np.float32)
for i in range(len(dates)):
    day = dates[i]
    if day not in weather:
        raise ValueError("missing weather date " + day)
    vals = weather[day]
    for j in range(len(meta["cell_ids"])):
        out[i, j, 0] = counts[i, j]
        out[i, j, 1] = vals[0]
        out[i, j, 2] = vals[1]
        out[i, j, 3] = vals[2]

meta["feature_names"] = ["crime_count", "tmax_c", "tmin_c", "precip_mm"]
meta["weather_station"] = "USW00094728"
meta["weather_note"] = "daily observed weather; use only after observation is available"
np.savez_compressed(out_path, x=out, y=counts)
f = open(out_meta_path, "x")
json.dump(meta, f)
f.close()
num_days = len(weather)
shape = out.shape
print("weather days", num_days)
print("features", shape)
