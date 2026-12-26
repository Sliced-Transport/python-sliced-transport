# SPDX-License-Identifier: MIT
"""Values that need care in rounding: clouds far from 0 in single precision, and points that are very close."""

import numpy as np
import pytest

import sliced_transport as st


def _far_clouds():
    rng = np.random.default_rng(0)
    return [(rng.normal(size=(50, 3)) + 1000 + 1e-3 * k).astype(np.float32) for k in range(3)]


def test_pairwise_distances_of_far_clouds_in_float32():
    clouds = _far_clouds()
    theta = st.SphereIID().sample(20, 3, rng=0, like=clouds[0])
    exact = st.pairwise_sliced_wasserstein([x.astype(float) for x in clouds], theta=theta.astype(float), split_mean=True)
    value = st.pairwise_sliced_wasserstein(clouds, theta=theta, split_mean=True)
    np.testing.assert_allclose(value, exact, rtol=2e-5)


def test_multimarginal_distance_of_far_clouds_in_float32():
    clouds = _far_clouds()
    theta = st.SphereIID().sample(20, 3, rng=0, like=clouds[0])
    exact = st.sliced_multimarginal_wasserstein([x.astype(float) for x in clouds], theta=theta.astype(float),
                                                split_mean=True)
    np.testing.assert_allclose(st.sliced_multimarginal_wasserstein(clouds, theta=theta, split_mean=True), exact,
                               rtol=2e-5)


@pytest.mark.parametrize("gap", [1e-3, 1e-6, 1e-9])
def test_hyperbolic_distance_of_close_points(gap):
    """At the origin of the ball the distance is 2 arctanh(|x|)."""
    x, y = np.zeros((1, 2)), np.array([[gap, 0.0]])
    np.testing.assert_allclose(st.lifted.PoincareDistance(p=1)(x, y), 2 * np.arctanh(gap), rtol=1e-12)


@pytest.mark.parametrize("dtype, radius, tol", [(np.float32, 8, 1e-3), (np.float64, 15, 1e-8)])
@pytest.mark.parametrize("curvature", [-1.0, -0.25])
def test_hyperboloid_distance_far_from_the_origin(dtype, radius, tol, curvature):
    r = radius + np.random.default_rng(0).uniform(-0.5, 0.5, (2, 1000))
    x, y = np.stack([np.cosh(r), np.sinh(r), 0 * r], -1) / (-curvature) ** 0.5
    d = st.lifted.LorentzDistance(1, curvature)(x.astype(dtype), y.astype(dtype))
    np.testing.assert_allclose(d, abs(r[0] - r[1]) / (-curvature) ** 0.5, atol=tol)


def test_the_two_hyperbolic_distances_agree():
    rng = np.random.default_rng(0)
    p, q = (0.9 * z / (1 + np.linalg.norm(z, axis=1, keepdims=True)) for z in rng.normal(size=(2, 50, 3)) * 5)
    x, y = (np.c_[1 + (z**2).sum(1), 2 * z] / (1 - (z**2).sum(1))[:, None] for z in (p, q))
    np.testing.assert_allclose(st.lifted.LorentzDistance(1)(x, y), st.lifted.PoincareDistance(1)(p, q), rtol=1e-12)


def test_points_too_close_to_the_edge_of_the_ball():
    X, Y = np.zeros((4, 2), np.float32), np.zeros((4, 2), np.float32)
    X[2] = [1 - 6e-8, 0]
    options = dict(projection=st.projections.Poincare(), rng=0)
    with pytest.raises(ValueError, match="row 2 of X is too close to the boundary of the Poincare ball for float32"):
        st.sliced_wasserstein(X, Y, **options)
    assert st.sliced_wasserstein(Y.astype(int), Y, **options) == 0


def test_absolute_tolerance_of_the_vertical_distance(monkeypatch):
    """The tolerance is on the returned value: sqrt(2 * n_features) = 8 times the distance between the features."""
    import sliced_transport.vertical as vertical

    used, inner = [], vertical.sliced_wasserstein
    monkeypatch.setattr(vertical, "sliced_wasserstein",
                        lambda *args, **kw: (used.append(kw["n_projections"]), inner(*args, **kw))[1])
    Xs, Ys = np.random.default_rng(0).normal(size=(2, 6, 20, 2))
    auto = st.AutoProjections(rtol=0, atol=0.08, n_max=20_000)
    st.vertical_sliced_wasserstein(Xs, Ys, bandwidth=1.0, n_features=32, rng=0, n_projections=auto)
    assert used[0].atol == pytest.approx(0.01)
