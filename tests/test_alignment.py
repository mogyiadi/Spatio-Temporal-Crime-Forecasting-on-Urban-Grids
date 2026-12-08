import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


PROJECT = Path(__file__).resolve().parents[1]


def test_comparison_uses_prediction_dates(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "processed").mkdir(parents=True)
    counts = np.arange(365, dtype=np.float32).reshape(365, 1)
    np.savez_compressed("data/processed/nypd_2012_2013.npz", y=counts)
    dates = []
    for day in pd.date_range("2012-07-01", "2013-06-30"):
        dates.append(day.strftime("%Y-%m-%d"))
    f = open("data/processed/nypd_2012_2013_meta.json", "w")
    json.dump({"dates": dates, "cell_ids": ["r0_c0"]}, f)
    f.close()
    pred = pd.DataFrame({"r0_c0": [0, 0]}, index=[dates[330], dates[340]])
    pred.index.name = "day"
    pred.to_csv("predictions.csv")
    monkeypatch.setattr(sys, "argv", ["compare_predictions.py", "predictions.csv", "7"])

    runpy.run_path(str(PROJECT / "scripts" / "compare_predictions.py"))
    out = capsys.readouterr().out
    assert "target days 2" in out
    assert "last observed armse 7.0" in out
    assert "previous week armse 7.0" in out


def test_all_variants_match_baseline_dates(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch_geometric_temporal")
    from src.data.window_dataset import CrimeWindowDataModule
    from src.data.window_dataset import WindowConfig
    from src.model.model_variants import build_variant_dataset

    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "processed").mkdir(parents=True)
    counts = np.arange(365, dtype=np.float32).reshape(365, 1)
    features = np.zeros((365, 1, 2), dtype=np.float32)
    for i in range(len(counts)):
        features[i, 0, 0] = counts[i, 0]
        features[i, 0, 1] = counts[i, 0] * 10
    np.savez_compressed("data/processed/nypd_2012_2013.npz", x=features, y=counts)
    dates = []
    for day in pd.date_range("2012-07-01", "2013-06-30"):
        dates.append(day.strftime("%Y-%m-%d"))
    meta = {"dates": dates, "cell_ids": ["r0_c0"], "grid_coords": [[0, 0]]}
    f = open("data/processed/nypd_2012_2013_meta.json", "w")
    json.dump(meta, f)
    f.close()

    cfg = WindowConfig()
    module = CrimeWindowDataModule(
        "data/processed/nypd_2012_2013.npz",
        "data/processed/nypd_2012_2013_meta.json",
        cfg,
    )
    for h in [1, 7]:
        cfg.horizon = h
        first = None
        for variant in ["base", "calendar", "week_lag", "two_branch"]:
            split = build_variant_dataset(module, "test", variant)
            if first is None:
                first = split.target_dates
            assert split.target_dates == first
            sample = split[0]
            inputs = sample[0]
            if variant == "two_branch":
                inputs = inputs[0]
            daily = inputs[:, :, :2].numpy()
            expected_x = module.x_scaled[module.val_end + 7:module.val_end + 12]
            assert np.allclose(daily, expected_x)
        expected = dates[int(365 * 0.85) + 7 + cfg.history_len - 1 + h]
        assert first[0] == expected

    result = runpy.run_path(str(PROJECT / "scripts" / "run_year_baselines.py"))
    assert result["days"] == first
