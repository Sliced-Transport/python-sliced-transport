# SPDX-License-Identifier: MIT
"""Checks of the example optimized_slicing (quick settings)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")


def load(name):
    spec = importlib.util.spec_from_file_location(f"optimized_slicing_{name}", Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script, held_out = load("optimized"), load("held_out")


def test_quick_run(tmp_path):
    res = script.main(["--quick", "--out", str(tmp_path)])
    assert (tmp_path / "lower_bounds.png").exists()
    for name in script.PAIRS:
        share = res[name]["share_of_exact"]
        assert max(share.values()) <= 1 + 1e-6
        assert share["max-SW"] > share["SW, random"]
        assert share["OSW, L = 10"] >= share["d x SW, random"]
    assert abs(res["same mean and covariance"]["share_of_exact"]["Gaussian bound"]) < 1e-8


def test_gaussian_bound_is_exact_after_a_shift_and_a_scaling():
    X = np.random.default_rng(0).standard_normal((40, 3))
    Y = 2 * X + [1, 0, 0]
    assert script.gaussian_bound(X, Y) == pytest.approx(script.exact_cost(X, Y))


def test_pair_differs_only_in_the_plane():
    plane = held_out.hidden_plane(10, 1)
    np.testing.assert_allclose(plane.T @ plane, np.eye(2), atol=1e-12)
    X, Y = held_out.sample_pair(20000, 10, plane, np.random.default_rng(0))
    outside = np.eye(10) - plane @ plane.T
    np.testing.assert_allclose(np.cov((Y @ outside).T), np.cov((X @ outside).T), atol=0.05)
    np.testing.assert_allclose((Y @ plane).mean(0), [1, 0], atol=0.03)
    np.testing.assert_allclose((Y @ plane).std(0), [1, 0.5], atol=0.03)


def test_held_out_quick_run(tmp_path):
    res = held_out.main(["--quick", "--out", str(tmp_path)])
    assert (tmp_path / "held_out.png").exists()
    for name in ("OSW, 2 projections", "max-SW", "learned distribution"):
        assert res["dimensions"]["50"]["ratio"][name] > res["dimensions"]["50"]["ratio"]["random"]
