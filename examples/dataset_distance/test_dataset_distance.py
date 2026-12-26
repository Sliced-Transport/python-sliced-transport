# SPDX-License-Identifier: MIT
"""Checks of the example dataset_distance."""

import importlib.util
from math import factorial
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
spec = importlib.util.spec_from_file_location("dataset_distance_example", Path(__file__).with_name("dataset_distance.py"))
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)


def test_projection_matches_the_definition():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(12, 4)), np.repeat([3, 7, 9], 4)
    theta, psi, orders = D.draw_slices(6, 4, rng)
    assert orders.min() >= 1 and orders.shape == (6, 5)
    got = D.project(X, y, theta, psi, orders)
    for s in range(6):
        for n in range(12):
            z = X[y == y[n]] @ theta[s]
            want = psi[s, 0] * (theta[s] @ X[n])
            want += sum(psi[s, i + 1] * np.mean(z ** int(k)) / factorial(int(k)) for i, k in enumerate(orders[s]))
            assert got[s, n] == pytest.approx(want, rel=1e-12, abs=1e-14)


def test_names_of_the_classes_do_not_matter():
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(30, 3)), rng.integers(0, 3, 30)
    assert D.s_otdd(X, y, X, y + 10, L=50) == 0 and D.otdd(X, y, X, y + 10) < 1e-7
    assert D.s_otdd(X, y, X, rng.permutation(y), L=50) > 0


def test_quick(tmp_path):
    result = D.main(["--quick", "--out", str(tmp_path)])
    assert result["spearman with OTDD"]["s-OTDD"] > 0.6
    assert result["growth with all labels shuffled"]["s-OTDD"] > 1.3
    assert result["growth with all labels shuffled"]["SW"] == pytest.approx(1.0)
