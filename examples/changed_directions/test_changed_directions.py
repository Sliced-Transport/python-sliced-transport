# SPDX-License-Identifier: MIT
"""Checks of the example changed_directions (quick settings)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("matplotlib")

spec = importlib.util.spec_from_file_location("changed_directions_changed", Path(__file__).with_name("changed.py"))
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_quick_run(tmp_path):
    res = script.main(["--quick", "--repeats", "4", "--out", str(tmp_path)])
    assert (tmp_path / "changed_directions.png").exists() and (tmp_path / "results.json").exists()
    spread, none = res["synthetic"]["spread"], res["synthetic"]["none"]
    assert spread["rejection_rate"]["max-SW"] >= 0.75
    assert spread["max_slice_in_changed_subspace"] > 0.5
    found = spread["share_of_the_changed_subspace_found"]
    assert found["OSW, 2 projections"] > found["max-SW"] > 0.2
    assert none["rejection_rate"][script.IN_SAMPLE] == 1
    assert none["max_sw_squared_in_sample"] > 3 * none["max_sw_squared_held_out"]


def test_slice_costs_match_direct_calls():
    rng = np.random.default_rng(0)
    X, Y = rng.standard_normal((2, 30, 4))
    theta, order = rng.standard_normal((3, 4)), script.shuffles(30, 5, rng)
    costs, Z = script.slice_costs(X, Y, theta, order), np.concatenate([X, Y])
    assert costs.shape == (6, 3)
    for row, cost in zip(order, costs):
        A, B = np.sort(Z[row[:30]] @ theta.T, axis=0), np.sort(Z[row[30:]] @ theta.T, axis=0)
        np.testing.assert_allclose(cost, np.mean((A - B) ** 2, axis=0))


def test_halves_split_the_points():
    rng = np.random.default_rng(0)
    X, Y = rng.standard_normal((2, 20, 3))
    Xl, Yl, Xt, Yt, scale = script.halves(X, Y, rng)
    for learn, test, full in ((Xl, Xt, X), (Yl, Yt, Y)):
        both = np.concatenate([learn, test]) * scale
        np.testing.assert_allclose(np.sort(both, axis=0), np.sort(full, axis=0))


def test_subspace_found():
    basis = np.eye(4)[:2]
    assert script.subspace_found(np.array([[1.0, 1, 0, 0], [0, 2, 0, 0]]), np.ones(4), basis) == pytest.approx(1)
    assert script.subspace_found(np.array([[0, 3.0, 0, 0]]), np.ones(4), basis) == pytest.approx(0.5)
    assert script.subspace_found(np.array([[0, 0, 1.0, 0]]), np.ones(4), basis) == pytest.approx(0)


def test_p_values():
    assert script.p_value(np.array([3.0, 1.0, 2.0, 4.0])) == 0.5
    assert script.p_value(np.array([5.0, 1.0, 2.0, 4.0])) == 0.25
    costs = np.random.default_rng(0).random((100, 3))
    costs[0, 1] = 50.0
    p = script.slice_p_values(costs)
    assert p[1] == 0.01 and p[[0, 2]].min() > 0.05
