# SPDX-License-Identifier: MIT
"""Fast headless checks of the domain-adaptation example (CPU): ``pytest test_domain_adaptation.py``."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import domain_adaptation as D


def test_domains_deterministic_and_rotated():
    Xs, ys, Xt, yt = D.make_domains(100, 40.0, seed=3)
    Xs2, _, Xt2, _ = D.make_domains(100, 40.0, seed=3)
    np.testing.assert_array_equal(Xs, Xs2)
    np.testing.assert_array_equal(Xt, Xt2)
    assert Xs.shape == Xt.shape == (100, 2) and set(ys) == set(yt) == {0, 1}
    _, _, Xt0, _ = D.make_domains(100, 0.0, seed=3, shift=(0.0, 0.0))
    assert not np.allclose(Xs, Xt0)


def test_label_propagation_and_barycentric_map_identity_plan():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 2))
    y = rng.integers(0, 2, 20)
    P = np.eye(20) / 20
    np.testing.assert_array_equal(D.label_propagation(P, y), y)
    np.testing.assert_allclose(D.barycentric_map(P, X), X)


def test_plans_are_couplings():
    args = D.parse_args(["--device", "cpu", "--n", "60", "--n-projections", "20", "--n-iter", "3000"])
    Xs, ys, Xt, yt = D.make_domains(60, 30.0, seed=0)
    plans = D.all_plans(Xs, Xt, args, seed=0, eps_list=[0.1])
    for key, P in plans.items():
        assert P.shape == (60, 60), key
        np.testing.assert_allclose(P.sum(1), 1 / 60, atol=1e-6, err_msg=str(key))
        np.testing.assert_allclose(P.sum(0), 1 / 60, atol=1e-6, err_msg=str(key))
        assert P.min() >= 0


def test_tiny_end_to_end(tmp_path):
    summary = D.main(["--device", "cpu", "--n", "60", "--angles", "30", "--seeds", "1", "--eps", "0.1",
                      "--n-projections", "20", "--n-iter", "2000", "--out", str(tmp_path)])
    s = summary["30.0"]
    assert s["exact"]["lp"][0] > s["no-adapt"]["lp"][0] - 0.2
    for name in ("results.md", "results.json", "accuracy_vs_eps.png", "methods_30.png", "domains_30.png"):
        assert (tmp_path / name).is_file(), name
    assert 0.0 <= s["srot eps=0.1"]["lp"][0] <= 1.0


def test_best_eps_takes_the_highest_accuracy():
    summary = {"srot eps=0.1": {"lp": (0.8, 0)}, "srot eps=1": {"lp": (0.9, 0)}}
    assert D.best_eps(summary, "srot", "lp", [0.1, 1.0]) == (1.0, 0.9)


@pytest.mark.parametrize("n", [1, 7])
def test_random_moons_classes(n):
    X, y = D.random_moons(n, 0.0, np.random.default_rng(0))
    assert X.shape == (n, 2) and y.shape == (n,)
