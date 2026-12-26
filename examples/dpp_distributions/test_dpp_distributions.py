# SPDX-License-Identifier: MIT
"""Checks of the example dpp_distributions (quick settings)."""

import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")

spec = importlib.util.spec_from_file_location("dpp_distributions_dpp", Path(__file__).with_name("dpp.py"))
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_quick_run(tmp_path):
    res = script.main(["--quick", "--out", str(tmp_path)])
    assert list(tmp_path.glob("*.png"))
    low = res["ellipses"]["smallest_distance"]
    assert low["k-DPP"] > low["uniform"]


def test_kdpp_probabilities_are_determinants():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(5, 5))
    K = A @ A.T
    subsets = list(itertools.combinations(range(5), 2))
    want = np.array([np.linalg.det(K[np.ix_(s, s)]) for s in subsets])
    draws = [tuple(int(i) for i in s) for s in script.sample_kdpp(K, 2, rng, size=20_000)]
    got = np.array([draws.count(s) for s in subsets]) / 20_000
    np.testing.assert_allclose(got, want / want.sum(), atol=0.018)


def test_mean_size_of_the_dpp():
    K = np.diag([0.5, 1.0, 4.0]) + 0.1
    subsets = [s for k in range(4) for s in itertools.combinations(range(3), k)]
    weights = np.array([np.linalg.det(K[np.ix_(s, s)]) for s in subsets])
    assert script.mean_size(K) == pytest.approx(weights @ [len(s) for s in subsets] / weights.sum())
