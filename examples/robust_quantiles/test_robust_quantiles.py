# SPDX-License-Identifier: MIT
"""Checks of the example robust_quantiles (quick settings)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ot")
pytest.importorskip("torch")
pytest.importorskip("sklearn")

spec = importlib.util.spec_from_file_location("robust_script", Path(__file__).with_name("robust_quantiles.py"))
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_quick_run(tmp_path):
    res = script.main(["--quick", "--out", str(tmp_path)])
    assert all((tmp_path / f).exists() for f in ("robust_quantiles.png", "small_samples.png", "results.json"))
    for pair in ("shift", "spread"):
        rmse = {name: r["rmse"] for name, r in res["outliers"][pair]["0.05"]["rules"].items()}
        assert 10 * rmse["TrimmedQuantile(0.1)"] < rmse["default"]
    clean = {name: r["rmse"] for name, r in res["outliers"]["spread"]["0.0"]["rules"].items()}
    assert clean["TrimmedQuantile(0.1)"] > clean["default"]
    fit = res["map"]["0.05"]
    assert fit["trimmed SW2"]["mean"] < 0.5 * fit["SW2"]["mean"]


def test_true_distance_matches_a_large_sample():
    theta, rng = script.slices(20), np.random.default_rng(0)
    for pair, (shift, scale) in script.PAIRS.items():
        X, Y = script.draw(pair, 50_000, 1, 0.0, rng)
        value = script.st.sliced_wasserstein(X[0], Y[0], theta=theta)
        np.testing.assert_allclose(value, script.true_distance(shift, scale, theta), atol=0.03)


def test_draw_replaces_the_stated_share():
    X, Y = script.draw("equal", 200, 3, 0.05, np.random.default_rng(0))
    assert X.shape == Y.shape == (3, 200, script.DIM)
    assert np.all((Y.mean(-1) > 7).sum(1) == 10) and not np.any(X.mean(-1) > 7)


def test_template_and_data():
    X, Y = script.template_and_data(0.05, np.random.default_rng(0))
    assert X.shape == (300, 2) and Y.shape == (500, 2) and np.sum(Y[:, 1] > 2.7) == 25


def test_fit_map_finds_the_map_on_clean_data():
    X, Y = script.pairs(0.0, 2, seed=0)
    Z = script.fit_map(X, Y, script.LOSSES["SW2"], steps=100, seed=0)
    np.testing.assert_allclose(Z, script.true_map(X), atol=0.1)
