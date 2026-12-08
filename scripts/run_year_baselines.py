import json

import numpy as np
import pandas as pd

from src.evaluation import armse
from src.data.window_dataset import WindowConfig


data = np.load("data/processed/nypd_2012_2013.npz")
counts = data["y"]
f = open("data/processed/nypd_2012_2013_meta.json", "r")
meta = json.load(f)
f.close()
dates = meta["dates"]

cfg = WindowConfig()
history = cfg.history_len
test_start = int(len(counts) * (0.70 + 0.15))

for h in [1, 7]:
    actual = []
    last = []
    week = []
    means = []
    days = []

    for origin in range(test_start + 7 + history - 1, len(counts) - h):
        target = origin + h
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
        days.append(dates[target])

    if len(days) == 0:
        raise ValueError("not enough test days")

    actual = pd.DataFrame(actual, index=days, columns=meta["cell_ids"])
    last = pd.DataFrame(last, index=days, columns=meta["cell_ids"])
    week = pd.DataFrame(week, index=days, columns=meta["cell_ids"])
    means = pd.DataFrame(means, index=days, columns=meta["cell_ids"])

    first_day = days[0]
    last_day = days[len(days) - 1]
    num_days = len(days)
    score_last = armse(actual, last)
    score_week = armse(actual, week)
    score_mean = armse(actual, means)
    print("horizon", h)
    print("first target day", first_day)
    print("last target day", last_day)
    print("target days", num_days)
    print("last observed armse", score_last)
    print("previous week armse", score_week)
    print("historical mean armse", score_mean)
