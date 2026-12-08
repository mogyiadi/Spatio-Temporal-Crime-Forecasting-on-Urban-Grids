import csv
import json
import os

import numpy as np
import pandas as pd

from src.evaluation import armse


path = "results/initial_metrics.csv"
if os.path.exists(path):
    raise ValueError("results file already exists")

data = np.load("data/processed/nypd_2012_2013.npz")
counts = data["y"]
f = open("data/processed/nypd_2012_2013_meta.json", "r")
meta = json.load(f)
f.close()
dates = meta["dates"]

rows = []
test_start = int(len(counts) * 0.85)
for h in [1, 7]:
    days = []
    actual = []
    last = []
    week = []
    means = []
    for origin in range(test_start + 7 + 5 - 1, len(counts) - h):
        target = origin + h
        days.append(dates[target])
        actual.append(counts[target])
        last.append(counts[origin])
        week.append(counts[target - 7])
        avg = []
        for j in range(len(meta["cell_ids"])):
            total = 0
            for i in range(origin + 1):
                total = total + counts[i, j]
            val = total / (origin + 1)
            avg.append(val)
        means.append(avg)

    actual = pd.DataFrame(actual, index=days, columns=meta["cell_ids"])
    last = pd.DataFrame(last, index=days, columns=meta["cell_ids"])
    week = pd.DataFrame(week, index=days, columns=meta["cell_ids"])
    means = pd.DataFrame(means, index=days, columns=meta["cell_ids"])
    baselines = ["last_observed", "previous_week", "historical_mean"]
    scores = [armse(actual, last), armse(actual, week), armse(actual, means)]
    for i in range(len(baselines)):
        rows.append([baselines[i], "crime", h, days[0], days[len(days) - 1], len(days), scores[i], "", "", ""])

    for data_name in ["crime", "weather"]:
        features = data_name
        if data_name == "weather":
            features = "crime_and_weather"
        for variant in ["base", "calendar", "week_lag", "two_branch"]:
            folder = "runs/" + data_name + "_" + variant + "_h" + str(h)
            f = open(folder + "/metrics.json", "r")
            metrics = json.load(f)
            f.close()
            pred = pd.read_csv(folder + "/test_predictions.csv", index_col="day")
            if list(pred.index) != days:
                raise ValueError("model prediction dates do not match: " + folder)
            if list(pred.columns) != meta["cell_ids"]:
                raise ValueError("model prediction cells do not match: " + folder)
            if np.isfinite(pred.to_numpy()).all() == False:
                raise ValueError("invalid model predictions: " + folder)
            score = armse(actual, pred)
            if abs(score - metrics["test_armse"]) > 0.0001:
                raise ValueError("model score does not match: " + folder)
            rows.append([variant, features, h, days[0], days[len(days) - 1], len(days), score, metrics["best_val_armse"], metrics["best_epoch"], 69])

if os.path.isdir("results") == False:
    os.mkdir("results")
f = open(path, "x", newline="")
writer = csv.writer(f, lineterminator="\n")
writer.writerow(["model", "features", "horizon", "first_day", "last_day", "test_days", "test_armse", "validation_armse", "best_epoch", "seed"])
for row in rows:
    writer.writerow(row)
f.close()
print("saved results", path)
