# SPDX-License-Identifier: MIT
"""Iterative distribution transfer: exact on the line, inverse, new points, gradients, errors."""

import numpy as np
import pytest
from _arrays import BACKENDS, convert

import sliced_transport as st


def clouds(seed=0, n=300, m=200):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 2)), rng.normal(size=(m, 2)) @ [[2.0, 0.5], [0.0, 0.5]] + 3


def test_increasing_map_on_the_line():
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(50, 1)), rng.exponential(size=(50, 1))
    T = st.SliceMatchingMap(1, n_quantiles=50, rng=0).fit(X, Y)
    np.testing.assert_allclose(T.transform(np.sort(X, 0)), np.sort(Y, 0), atol=1e-12)
    half = st.SliceMatchingMap(1, n_quantiles=50, step=0.5, rng=0).fit(X, Y)
    np.testing.assert_allclose(half.transform(X), (X + T.transform(X)) / 2, atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_match_new_points_and_round_trip(backend):
    X, Y = clouds()
    new, target = (z[:150] for z in clouds(1))
    X, Y, new = convert(backend, X, Y, new)
    T = st.SliceMatchingMap(20, n_quantiles=50, rng=0)
    moved = T.fit_transform(X, Y)
    assert type(moved) is type(X)
    assert st.sliced_cost(np.asarray(moved), np.asarray(Y), rng=0) < 0.01
    image = T.transform(new)
    assert st.sliced_cost(np.asarray(image), target, rng=0) < 0.02 * st.sliced_cost(np.asarray(new), target, rng=0)
    np.testing.assert_allclose(np.asarray(T.transform(new[:3])), np.asarray(image[:3]), atol=1e-12)
    np.testing.assert_allclose(np.asarray(T.inverse_transform(image)), np.asarray(new), atol=1e-8)


@pytest.mark.parametrize("backend", BACKENDS)
def test_points_without_weight_are_ignored(backend):
    X, Y = clouds(2, 40, 30)
    a, b = (np.random.default_rng(n).uniform(0.5, 1.5, n) / n for n in (40, 30))
    far = np.array([[1e3, -1e3]])
    X, Y, a, b, X2, Y2, a2, b2 = convert(backend, X, Y, a, b, np.r_[far, X], np.r_[Y, -far], np.r_[0, a], np.r_[b, 0])
    want = st.SliceMatchingMap(5, n_quantiles=15, rng=0).fit(X, Y, a, b).transform(X)
    got = st.SliceMatchingMap(5, n_quantiles=15, rng=0).fit(X2, Y2, a2, b2).transform(X)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=1e-9)


def test_fewer_directions():
    rng = np.random.default_rng(3)
    X, Y = rng.normal(size=(2, 200, 5))
    T = st.SliceMatchingMap(40, n_directions=2, rng=0).fit(X, Y + 2)
    assert T.maps[0][0].shape == (2, 5)
    assert st.sliced_cost(T.transform(X), Y + 2, rng=0) < 0.02 * st.sliced_cost(X, Y + 2, rng=0)


def test_torch_gradcheck():
    torch = pytest.importorskip("torch")
    X, Y = convert("torch", *clouds(4, 40, 30))
    T = st.SliceMatchingMap(3, n_quantiles=10, rng=0).fit(X, Y)
    Z = (1.5 * X[:6]).requires_grad_()
    assert torch.autograd.gradcheck(T.transform, Z)
    assert torch.autograd.gradcheck(T.inverse_transform, (Y[:6] + 0.1).requires_grad_())


def test_jax_transform_runs_under_jit_but_fit_does_not():
    jax = pytest.importorskip("jax")
    X, Y = convert("jax", *clouds(5, 40, 30))
    T = st.SliceMatchingMap(3, rng=0).fit(X, Y)
    np.testing.assert_allclose(jax.jit(T.transform)(X), T.transform(X), atol=1e-12)
    with pytest.raises(ValueError, match="jit"):
        jax.jit(lambda X: st.SliceMatchingMap(3, rng=0).fit_transform(X, Y))(X)


def test_errors():
    X, Y = clouds(6, 10, 10)
    for kw in ({"n_steps": 0}, {"n_quantiles": 1}, {"step": 0}, {"step": 1.5}):
        with pytest.raises(ValueError, match=next(iter(kw))):
            st.SliceMatchingMap(**kw)
    T = st.SliceMatchingMap(2, rng=0)
    for call in (T.transform, T.inverse_transform):
        with pytest.raises(ValueError, match="call fit"):
            call(X)
    with pytest.raises(ValueError, match="X and Y must have shapes"):
        T.fit(X, Y[:, :1])
    with pytest.raises(ValueError, match="9 weights for 10 points"):
        T.fit(X, Y, np.ones(9))
    with pytest.raises(ValueError, match="3 orthonormal vectors in dimension 2"):
        st.SliceMatchingMap(2, n_directions=3, rng=0).fit(X, Y)
    with pytest.raises(ValueError, match="expected points of shape"):
        T.fit(X, Y).transform(X[:, :1])


def test_repeated_source_points_go_to_the_mean_of_the_target():
    X, Y = np.zeros((50, 2)), np.random.default_rng(1).normal(size=(500, 2)) + [3, 0]
    T = st.SliceMatchingMap(rng=0).fit(X, Y)
    np.testing.assert_allclose(T.transform(X), np.tile(Y.mean(0), (50, 1)), atol=0.05)
    np.testing.assert_allclose(T.transform(X[:1]), T.transform(X)[:1], atol=1e-9)
