import numpy as np
import pytest
from scipy.sparse import csr_matrix

pytest.importorskip("cvxpy")

from src.tcp import make_problem
from src.tcp import predict
from src.tcp import spatial_matrix


def test_tcp_objective_for_two_cells():
    spatial = csr_matrix([[1], [-1]])
    problem, w, x, y = make_problem(2, 5, spatial, 0)
    x.value = np.ones((5, 2))
    y.value = np.tile([0, 2], (5, 1))
    problem.solve(solver="CLARABEL")
    assert problem.status == "optimal"
    assert np.allclose(w.value[:, 0], 0.5, atol=0.001)
    assert np.allclose(w.value[:, 1], 1.5, atol=0.001)


def test_tcp_predicts_constant_values():
    w = np.ones((5, 2))
    x = np.full((5, 2), 5.0)
    y = np.full((5, 2), 5.0)
    current = np.full(2, 5.0)
    out = predict(w, x, y, current)
    assert np.allclose(out, current)


def test_spatial_matrix_connects_cells():
    meta = {}
    meta["grid_coords"] = [[0, 0], [0, 1], [1, 0]]
    meta["grid_origin_feet"] = [900000, 110000]
    meta["grid_side_feet"] = 6561.68
    out = spatial_matrix(meta, 0.5)
    assert out.shape == (3, 3)
    assert np.allclose(np.asarray(out.sum(axis=0)), 0)
    assert np.all(np.asarray(abs(out).sum(axis=0)) > 0)
