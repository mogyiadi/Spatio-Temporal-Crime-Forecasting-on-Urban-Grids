# prototype; the full 311 download has not been verified

import json
import os
import time

import numpy as np
import requests


url = "https://data.cityofnewyork.us/resource/76ig-c548.json"
data_path = "data/processed/nypd_weather_2012_2013.npz"
meta_path = "data/processed/nypd_weather_2012_2013_meta.json"
out_path = "data/processed/nypd_weather_311_2012_2013.npz"
out_meta_path = "data/processed/nypd_weather_311_2012_2013_meta.json"

if os.path.exists(out_path):
    raise ValueError("311 data already exists")
if os.path.exists(out_meta_path):
    raise ValueError("311 metadata already exists")

if os.path.isdir("data/raw") == False:
    os.mkdir("data/raw")

data = np.load(data_path)
features = data["x"]
counts = data["y"]
f = open(meta_path, "r")
meta = json.load(f)
f.close()

dates = [
    "2012-07-01", "2012-08-01", "2012-09-01", "2012-10-01",
    "2012-11-01", "2012-12-01", "2013-01-01", "2013-02-01",
    "2013-03-01", "2013-04-01", "2013-05-01", "2013-06-01",
    "2013-07-01",
]
vals = {}
total = 0
missing = 0

for i in range(len(dates) - 1):
    start = dates[i] + "T00:00:00"
    end = dates[i + 1] + "T00:00:00"
    month_name = dates[i]
    path = "data/raw/311_grid_" + month_name[:7] + ".json"

    if os.path.exists(path):
        f = open(path, "r")
        month = json.load(f)
        f.close()
    else:
        where = "created_date >= '" + start + "' AND created_date < '" + end + "'"

        params = {}
        params["$select"] = "count(*) as n"
        params["$where"] = where
        for attempt in range(4):
            try:
                r = requests.get(url, params=params, timeout=60)
            except requests.exceptions.RequestException:
                if attempt == 3:
                    raise
                time.sleep(3)
                continue
            if r.status_code != 429:
                if r.status_code < 500:
                    break
            if attempt < 3:
                time.sleep(3)
        r.raise_for_status()
        response = r.json()
        first = response[0]
        expected = int(first["n"])

        params = {}
        params["$select"] = "date_trunc_ymd(created_date) as day, floor((x_coordinate_state_plane-900000)/6561.68) as col, floor((y_coordinate_state_plane-110000)/6561.68) as row, count(*) as n"
        params["$where"] = where
        params["$group"] = "day,col,row"
        params["$limit"] = 50000
        for attempt in range(4):
            try:
                r = requests.get(url, params=params, timeout=60)
            except requests.exceptions.RequestException:
                if attempt == 3:
                    raise
                time.sleep(3)
                continue
            if r.status_code != 429:
                if r.status_code < 500:
                    break
            if attempt < 3:
                time.sleep(3)
        r.raise_for_status()
        rows = r.json()
        if len(rows) >= 50000:
            raise ValueError("too many grouped rows")

        n = 0
        for row in rows:
            n = n + int(row["n"])
        if n != expected:
            raise ValueError("311 grouped count does not match source")

        month = {}
        month["expected"] = expected
        month["rows"] = rows
        f = open(path, "x")
        json.dump(month, f)
        f.close()

    n = 0
    for row in month["rows"]:
        n = n + int(row["n"])
        if row.get("row") is None:
            missing = missing + int(row["n"])
            continue
        if row.get("col") is None:
            missing = missing + int(row["n"])
            continue
        day = row["day"]
        day = day[:10]
        cell = (int(row["row"]), int(row["col"]))
        key = (day, cell)
        if key in vals:
            raise ValueError("duplicate 311 group")
        vals[key] = int(row["n"])
    if n != month["expected"]:
        raise ValueError("saved 311 count does not match")
    total = total + n

out = np.zeros((len(meta["dates"]), len(meta["cell_ids"]), 5), dtype=np.float32)
included = 0
days = meta["dates"]
coords = meta["grid_coords"]
for i in range(len(days)):
    day = days[i]
    for j in range(len(meta["cell_ids"])):
        for k in range(4):
            out[i, j, k] = features[i, j, k]
        cell = tuple(coords[j])
        key = (day, cell)
        if key in vals:
            out[i, j, 4] = vals[key]
            included = included + vals[key]

meta["feature_names"].append("311_count")
meta["311_source"] = "NYC 311 Service Requests from 2010 to 2019, 76ig-c548"
meta["311_total_records"] = total
meta["311_missing_coordinates"] = missing
meta["311_with_coordinates"] = total - missing
meta["311_included_records"] = included
outside = total - missing - included
meta["311_outside_grid"] = outside
meta["311_note"] = "counts by created date; excluded missing coordinates and cells outside the grid"
np.savez_compressed(out_path, x=out, y=counts)
f = open(out_meta_path, "x")
json.dump(meta, f)
f.close()
print("311 total records", total)
print("311 missing coordinates", missing)
print("311 included records", included)
print("311 outside grid", outside)
shape = out.shape
print("features", shape)
