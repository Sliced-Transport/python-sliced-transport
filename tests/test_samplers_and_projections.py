# SPDX-License-Identifier: MIT
"""Samplers with every projection that takes them, and projections of integer or invalid inputs."""

import numpy as np
import pytest

import sliced_transport as st

RNG = np.random.default_rng(0)


@pytest.mark.parametrize("projection", [st.projections.Circular(), st.projections.Poincare("busemann"), st.Linear()])
@pytest.mark.parametrize("L", [63, 64, 500])
def test_directions_of_the_plane_with_projections_that_are_not_symmetric(projection, L):
    X, Y = 0.3 * RNG.normal(size=(30, 2)), 0.1 * RNG.normal(size=(20, 2)) + 0.3
    X, Y = (0.95 * z / np.maximum(1, np.linalg.norm(z, axis=1, keepdims=True)) for z in (X, Y))
    a = 2 * np.pi * (np.arange(4000) + 0.5) / 4000
    exact = st.sliced_cost(X, Y, projection=projection, theta=np.stack([np.cos(a), np.sin(a)], 1))
    got = st.sliced_cost(X, Y, projection=projection, sampler=st.EnergyQMC(), n_projections=L)
    np.testing.assert_allclose(got, exact, rtol=0.02)


def test_circle_frames_are_refused_as_directions():
    X = np.eye(3)
    for projection in (st.Linear(), st.projections.Stereographic()):
        with pytest.raises(ValueError, match="does not follow the distribution"):
            st.sliced_wasserstein(X, X, projection=projection, sampler=st.StiefelQMC())


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_integer_arrays(backend):
    ints = {"numpy": np.asarray, "torch": lambda x: pytest.importorskip("torch").tensor(x),
            "jax": lambda x: pytest.importorskip("jax.numpy").asarray(x)}[backend]([[1, 2, 3]])
    for sampler in (st.SpiralQMC(), st.EnergyQMC(), st.GaussianQMC(), st.SphereIID(), st.SphereOrthogonal()):
        theta = np.asarray(sampler.sample(16, 3, like=ints, rng=0))
        np.testing.assert_allclose(np.linalg.norm(theta, axis=1), 1, atol=1e-6)
    P = st.projections.Mahalanobis(np.array([[2.5, 0.5, 0], [0.5, 0.9, 0], [0, 0, 1]]))
    theta = P.draw(8, 3, rng=0, like=ints)
    np.testing.assert_allclose(np.asarray(P(ints, theta)), np.asarray(P(ints * 1.0, theta)), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(P(ints, 0 * theta + 1.0)), 3.0 + 2 * 1.4 + 3, rtol=1e-6)


def test_covariances_of_gaussians_are_checked():
    good = np.array([[[1.0, 1], [1, 1]], [[2, 0], [0, 0]], [[1, 0.2], [0.2, 1]]])
    for matrix, message in (([[1.0, 2], [2, 1]], "positive semidefinite"), ([[1.0, 0.5], [0, 1]], "not a symmetric")):
        means, bad = np.zeros((3, 2)), np.concatenate([good[:2], [matrix]])
        X, Y = st.encode_gaussians(means, good), np.concatenate([means, bad.reshape(3, 4)], axis=1)
        for P in (st.projections.GaussianBusemann(), st.projections.GaussianBusemann1D()):
            assert np.isfinite(st.sliced_wasserstein(X, X + 0, projection=P, rng=0))
            with pytest.raises(ValueError, match=message):
                st.sliced_wasserstein(X, Y, projection=P, rng=0)


def test_smallest_costs_with_an_infinite_one():
    costs = np.array([1.0, np.inf, 0.5, 2.0])
    np.testing.assert_array_equal(st.SmallestK(2).weights(costs), [0.5, 0, 0.5, 0])
