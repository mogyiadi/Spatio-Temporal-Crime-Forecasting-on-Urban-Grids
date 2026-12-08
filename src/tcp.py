import cvxpy as cp
import numpy as np
from pyproj import Geod
from pyproj import Transformer
from scipy.sparse import coo_matrix


def spatial_matrix(meta, power):
    coords = meta["grid_coords"]
    x0, y0 = meta["grid_origin_feet"]
    side = meta["grid_side_feet"]
    tr = Transformer.from_crs("EPSG:2263", "EPSG:4326", always_xy=True)
    geod = Geod(ellps="WGS84")
    points = []

    for cell in coords:
        row, col = cell
        x = x0 + (col + 0.5) * side
        y = y0 + (row + 0.5) * side
        lon, lat = tr.transform(x, y)
        points.append((lon, lat))

    rows = []
    cols = []
    vals = []
    pair = 0
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            lon1, lat1 = points[i]
            lon2, lat2 = points[j]
            angle1, angle2, dist = geod.inv(lon1, lat1, lon2, lat2)
            km = dist / 1000
            if km <= 0:
                raise ValueError("grid cells must have different centres")
            weight = km ** (-power)
            rows.append(i)
            cols.append(pair)
            vals.append(weight)
            rows.append(j)
            cols.append(pair)
            vals.append(-weight)
            pair = pair + 1

    out = coo_matrix((vals, (rows, cols)), shape=(len(coords), pair))
    out = out.tocsr()
    return out


def make_problem(n, k, spatial, lam):
    w = cp.Variable((k, n))
    x = cp.Parameter((k, n))
    y = cp.Parameter((k, n))
    loss = cp.sum_squares(cp.multiply(x, w) - y)
    spatial_loss = cp.norm1(w @ spatial)
    temporal_loss = lam * cp.norm1(w[1:, :] - w[:-1, :])
    objective = cp.Minimize(loss + spatial_loss + temporal_loss)
    problem = cp.Problem(objective)
    out = (problem, w, x, y)
    return out


def predict(w, x, y, current):
    k, n = w.shape
    if k != 5:
        raise ValueError("expected five training days")
    out = np.zeros(n)

    for j in range(n):
        a = np.zeros((3, 2))
        b = np.zeros(3)
        for i in range(2, 5):
            a[i - 2, 0] = x[i, j] * w[i - 2, j]
            a[i - 2, 1] = x[i, j] * w[i - 1, j]
            b[i - 2] = y[i, j]
        result = np.linalg.lstsq(a, b, rcond=1e-8)
        alpha = result[0]
        next_w = alpha[0] * w[3, j] + alpha[1] * w[4, j]
        out[j] = current[j] * next_w

    return out
