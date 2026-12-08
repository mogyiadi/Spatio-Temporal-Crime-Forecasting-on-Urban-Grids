# exploratory implementation; this is not a verified tcp reproduction

import json
import os

import numpy as np
import pandas as pd

from src.evaluation import armse
from src.tcp import make_problem
from src.tcp import predict
from src.tcp import spatial_matrix


data = np.load("data/processed/nypd_2012_2013.npz")
counts = data["y"]
f = open("data/processed/nypd_2012_2013_meta.json", "r")
meta = json.load(f)
f.close()

for h in [1, 7]:
    out = "runs/tcp_h" + str(h)
    if os.path.exists(out):
        raise ValueError("run folder already exists: " + out)

spatial = spatial_matrix(meta, 0.5)
for h in [1, 7]:
    path = "runs/crime_base_h" + str(h) + "/test_predictions.csv"
    ref = pd.read_csv(path, index_col="day")
    if list(ref.columns) != meta["cell_ids"]:
        raise ValueError("reference cells do not match")

    problem, w, x, y = make_problem(len(meta["cell_ids"]), 5, spatial, 1.0)
    values = []
    actual = []
    days = []
    for day in ref.index:
        target = meta["dates"].index(day)
        origin = target - h
        start = origin - 4
        if start - h < 0:
            raise ValueError("not enough past data")
        x.value = counts[start - h:origin - h + 1]
        y.value = counts[start:origin + 1]
        problem.solve(solver="CLARABEL", warm_start=True)
        if problem.status != "optimal":
            raise ValueError("tcp optimisation did not converge")
        out = predict(w.value, x.value, y.value, counts[origin])
        if np.isfinite(out).all() == False:
            raise ValueError("invalid tcp prediction")
        values.append(out)
        actual.append(counts[target])
        days.append(day)

    pred = pd.DataFrame(values, index=days, columns=meta["cell_ids"])
    pred.index.name = "day"
    actual = pd.DataFrame(actual, index=days, columns=meta["cell_ids"])
    score = armse(actual, pred)
    negative = int((pred.to_numpy() < 0).sum())
    out = "runs/tcp_h" + str(h)
    os.makedirs(out)
    pred.to_csv(out + "/test_predictions.csv")
    summary = {}
    summary["method"] = "unverified crime-only tcp adaptation using clarabel"
    summary["note"] = "two weight lags from the paper example; seven-day forecasts are adapted"
    summary["horizon"] = h
    summary["test_armse"] = score
    summary["negative_predictions"] = negative
    summary["history_days"] = 5
    summary["temporal_weight"] = 1.0
    summary["spatial_power"] = 0.5
    summary["weight_prediction_lags"] = 2
    summary["lstsq_rcond"] = 1e-8
    summary["validated_reproduction"] = False
    f = open(out + "/metrics.json", "x")
    json.dump(summary, f)
    f.close()
    print("horizon", h)
    print("exploratory armse", score)
    print("negative predictions", negative)
    warning = "exploratory tcp is not a validated reproduction"
    print("warning", warning)
