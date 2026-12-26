# SPDX-License-Identifier: MIT
"""Checks of the example gromov_spaces (quick settings)."""

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("gromov_spaces_gromov", Path(__file__).with_name("gromov.py"))
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_quick_run(tmp_path):
    res = script.main(["--quick", "--n-seeds", "2", "--out", str(tmp_path)])
    assert (tmp_path / "gromov_spaces.png").exists() and (tmp_path / "matching.png").exists()
    assert res["mean_distance_within_a_family"] < res["mean_distance_between_families"]
    assert all(len(v) == 2 and max(v) <= res["clouds"] for v in res["correct_nearest_neighbours_per_seed"].values())
    shares = res["matching"]["share_at_the_right_place"]["lifted sliced Gromov-Wasserstein"]
    assert np.mean(shares["helix"]) > 0.5


def test_right_place():
    X, Y, truth = script.shuffled_copy("helix", 50, np.random.default_rng(0))
    np.testing.assert_allclose(np.linalg.norm(Y[truth], axis=1), np.linalg.norm(X, axis=1), atol=0.2)
    assert script.right_place(X, truth, truth, k=0).all()
    assert script.right_place(X, np.random.default_rng(1).permutation(50), truth).mean() < 0.5


def test_eigenvalues_do_not_depend_on_the_space():
    rng = np.random.default_rng(0)
    X = script.shape("helix", 50, rng)
    Q = np.linalg.qr(rng.standard_normal((6, 3)))[0]
    assert script.eigenvalue_distances([X, X @ Q.T])[0, 1] < 1e-12
