import json
import runpy
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import requests


PROJECT = Path(__file__).resolve().parents[1]


def test_weather_keeps_counts_and_uses_same_day(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "processed").mkdir(parents=True)
    counts = np.array([[1, 2], [3, 4]], dtype=np.float32)
    np.savez_compressed("data/processed/nypd_2012_2013.npz", y=counts)
    meta = {"dates": ["2012-07-01", "2012-07-02"], "cell_ids": ["a", "b"]}
    f = open("data/processed/nypd_2012_2013_meta.json", "w")
    json.dump(meta, f)
    f.close()

    vals = [
        {"DATE": "2012-07-02", "TMAX": "300", "TMIN": "200", "PRCP": "10"},
        {"DATE": "2012-07-01", "TMAX": "250", "TMIN": "150", "PRCP": "5"},
    ]
    response = Mock()
    response.json.return_value = vals
    monkeypatch.setattr(requests, "get", Mock(return_value=response))
    runpy.run_path(str(PROJECT / "scripts" / "add_weather.py"))

    out = np.load("data/processed/nypd_weather_2012_2013.npz")
    x = out["x"]
    assert x.shape == (2, 2, 4)
    assert np.array_equal(out["y"], counts)
    assert x[0, 0, 1] == 25
    assert x[1, 1, 1] == 30
    assert x[0, 1, 3] == 0.5
