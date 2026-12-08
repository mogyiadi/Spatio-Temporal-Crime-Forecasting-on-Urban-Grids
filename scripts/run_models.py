import os

import torch

from src.model.train import TrainConfig
from src.model.train import run_training


torch.set_num_threads(1)
datasets = ["crime", "weather"]
variants = ["base", "calendar", "week_lag", "two_branch"]
horizons = [1, 7]

for data_name in datasets:
    for variant in variants:
        for h in horizons:
            out = "runs/" + data_name + "_" + variant + "_h" + str(h)
            if os.path.exists(out):
                metrics = out + "/metrics.json"
                predictions = out + "/test_predictions.csv"
                if os.path.exists(metrics) == False:
                    raise ValueError("incomplete run folder: " + out)
                if os.path.exists(predictions) == False:
                    raise ValueError("incomplete run folder: " + out)

for data_name in datasets:
    if data_name == "crime":
        data_path = "data/processed/nypd_2012_2013.npz"
        meta_path = "data/processed/nypd_2012_2013_meta.json"
    else:
        data_path = "data/processed/nypd_weather_2012_2013.npz"
        meta_path = "data/processed/nypd_weather_2012_2013_meta.json"

    for variant in variants:
        for h in horizons:
            out = "runs/" + data_name + "_" + variant + "_h" + str(h)
            if os.path.exists(out):
                print("already finished", out)
                continue
            cfg = TrainConfig(
                npz_path=data_path,
                meta_path=meta_path,
                output_dir=out,
                variant=variant,
                horizon=h,
            )
            result = run_training(cfg)
            print("result", result)
