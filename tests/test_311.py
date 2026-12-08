import json
import runpy
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import requests


PROJECT = Path(__file__).resolve().parents[1]


def test_311_counts_match_dates_and_cells(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "processed").mkdir()
    dates = []
    for day in pd.date_range("2012-07-01", "2013-06-30"):
        dates.append(day.strftime("%Y-%m-%d"))
    x = np.zeros((365, 2, 4), dtype=np.float32)
    y = np.ones((365, 2), dtype=np.float32)
    np.savez_compressed("data/processed/nypd_weather_2012_2013.npz", x=x, y=y)
    meta = {"dates": dates, "cell_ids": ["r1_c2", "r2_c3"], "grid_coords": [[1, 2], [2, 3]], "feature_names": ["crime_count", "tmax_c", "tmin_c", "precip_mm"]}
    f = open("data/processed/nypd_weather_2012_2013_meta.json", "w")
    json.dump(meta, f)
    f.close()

    def get_data(url, params, timeout):
        out = Mock()
        out.status_code = 200
        if "$group" in params:
            parts = params["$where"].split("'")
            day = parts[1]
            day = day[:10]
            vals = [{"day": day, "row": "1", "col": "2", "n": "2"}, {"day": day, "row": "9", "col": "9", "n": "1"}, {"day": day, "n": "1"}]
        else:
            vals = [{"n": "4"}]
        out.json.return_value = vals
        return out

    monkeypatch.setattr(requests, "get", get_data)
    runpy.run_path(str(PROJECT / "scripts" / "add_311.py"))
    out = np.load("data/processed/nypd_weather_311_2012_2013.npz")
    f = open("data/processed/nypd_weather_311_2012_2013_meta.json", "r")
    meta = json.load(f)
    f.close()
    x = out["x"]
    assert x.shape == (365, 2, 5)
    assert x[0, 0, 4] == 2
    assert x[0, 1, 4] == 0
    assert x[1, 0, 4] == 0
    assert np.array_equal(out["y"], y)
    assert meta["311_with_coordinates"] == 36
    assert meta["311_total_records"] == 48
    assert meta["311_missing_coordinates"] == 12
    assert meta["311_included_records"] == 24
    assert meta["311_outside_grid"] == 12
