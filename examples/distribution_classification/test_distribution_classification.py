# SPDX-License-Identifier: MIT
"""Fast headless checks of the classification of 3D objects."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import distribution_classification as example

import sliced_transport as st


def test_objects_are_centered_scaled_and_reproducible():
    clouds, labels = example.dataset(2, 0)
    again, _ = example.dataset(2, 0)
    assert len(clouds) == len(labels) == 16
    for X, Y in zip(clouds, again, strict=True):
        np.testing.assert_array_equal(X, Y)
        assert 150 <= len(X) <= 500
        np.testing.assert_allclose(X.mean(0), 0, atol=1e-12)
        np.testing.assert_allclose((X**2).sum(1).mean(), 1)


def test_points_are_on_the_surface():
    rng = np.random.default_rng(0)
    X = example.sample_part(example.box((1, 2, 3), (0.2, 0.4, 0.6)), rng)
    np.testing.assert_allclose((np.abs(X - [1, 2, 3]) / [0.1, 0.2, 0.3]).max(1), 1)
    X = example.sample_part(example.tube((0, 0, 0), 0.5, 1, top_radius=0.25), rng)
    side = X[:, 2] > -0.5
    np.testing.assert_allclose(np.hypot(*X[side, :2].T), 0.375 - 0.25 * X[side, 2])


def test_distances_between_vectors_are_close_to_sliced_wasserstein():
    clouds, _ = example.dataset(1, 0)
    E = example.describe(clouds)["SW vectors"]
    D = st.pairwise_sliced_wasserstein(clouds, n_projections=50, rng=0)
    np.testing.assert_allclose(np.linalg.norm(E[:, None] - E[None], axis=-1), D, atol=0.02 * D.max())


def test_quick_run(tmp_path):
    results = example.main(["--quick", "--out", str(tmp_path)])
    assert (tmp_path / "objects.png").exists()
    assert np.mean(results["accuracy"]["SW vectors"]["4"]) > 0.5
