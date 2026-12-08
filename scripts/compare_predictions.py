import json
import sys

import numpy as np
import pandas as pd

from src.evaluation import armse


if len(sys.argv) != 3:
    raise ValueError("use: python scripts/compare_predictions.py predictions.csv horizon")

path = sys.argv[1]
h = int(sys.argv[2])
if h not in [1, 7]:
    raise ValueError("horizon must be 1 or 7")

data = np.load("data/processed/nypd_2012_2013.npz")
counts = data["y"]
f = open("data/processed/nypd_2012_2013_meta.json", "r")
meta = json.load(f)
f.close()
pred = pd.read_csv(path, index_col="day")

if list(pred.columns) != meta["cell_ids"]:
    raise ValueError("prediction cells do not match the dataset")
if pred.index.is_unique == False:
    raise ValueError("duplicate prediction dates")
if len(pred) == 0:
    raise ValueError("no prediction dates")
if np.isfinite(pred.to_numpy()).all() == False:
    raise ValueError("predictions contain invalid values")

actual = []
last = []
week = []
means = []
days = []
test_start = int(len(counts) * 0.85)

for day in pred.index:
    if day not in meta["dates"]:
        raise ValueError("prediction date not in dataset")
    target = meta["dates"].index(day)
    origin = target - h
    if origin < test_start:
        raise ValueError("forecast origin must be in the test split")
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
    days.append(day)

actual = pd.DataFrame(actual, index=days, columns=meta["cell_ids"])
last = pd.DataFrame(last, index=days, columns=meta["cell_ids"])
week = pd.DataFrame(week, index=days, columns=meta["cell_ids"])
means = pd.DataFrame(means, index=days, columns=meta["cell_ids"])

score = armse(actual, pred)
score_last = armse(actual, last)
score_week = armse(actual, week)
score_mean = armse(actual, means)
first_day = days[0]
last_day = days[len(days) - 1]
num_days = len(days)
print("horizon", h)
print("first target day", first_day)
print("last target day", last_day)
print("target days", num_days)
print("model armse", score)
print("last observed armse", score_last)
print("previous week armse", score_week)
print("historical mean armse", score_mean)
