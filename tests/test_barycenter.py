# SPDX-License-Identifier: MIT
"""Sliced Wasserstein barycenters: exact cases, weights, the fair version, errors."""

import numpy as np
import pytest
from _arrays import BACKENDS, convert

import sliced_transport as st


def exact_on_the_line(clouds, share, n):
    """Mean of the quantile functions over n equal pieces, for clouds whose sizes divide 60, as n does."""
    fine = sum(w * np.repeat(np.sort(x[:, 0]), 60 // len(x)) for w, x in zip(share, clouds))
    return fine.reshape(n, -1).mean(1)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("share", [None, [2.0, 1.0, 5.0]])
def test_exact_on_the_line(backend, share):
    rng = np.random.default_rng(0)
    clouds = [rng.normal(size=(n, 1)) + n for n in (12, 6, 20)]
    Z = st.sliced_wasserstein_barycenter(convert(backend, *clouds), weights=share, n_points=15, n_iter=3, rng=0)
    share = np.ones(3) / 3 if share is None else np.array(share) / 8
    assert type(Z) is type(convert(backend, clouds[0])[0])
    np.testing.assert_allclose(np.sort(np.asarray(Z)[:, 0]), exact_on_the_line(clouds, share, 15), rtol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_translated_copies(backend):
    """The barycenter of translated copies is the copy at the mean translation."""
    X = np.random.default_rng(1).normal(size=(30, 3))
    shifts, share = np.array([[0.0, 0, 0], [4, 0, 2], [0, -8, 1]]), np.array([0.5, 0.25, 0.25])
    clouds = convert(backend, *(X + s for s in shifts))
    Z = st.sliced_wasserstein_barycenter(clouds, weights=share, init=clouds[1], n_iter=10, rng=0)
    np.testing.assert_allclose(np.asarray(Z), X + share @ shifts, atol=1e-10)


def test_default_start_reaches_a_single_cloud():
    X = np.random.default_rng(2).normal(size=(40, 2))
    Z = st.sliced_wasserstein_barycenter([X], n_iter=200, rng=0, init=np.random.default_rng(3).normal(size=(40, 2)) + 5)
    assert st.sliced_cost(X, Z, rng=0) < 1e-3
    clouds = [X, X[:25] + 3]
    a, b = (st.sliced_wasserstein_barycenter(clouds, n_iter=5, rng=0) for _ in range(2))
    np.testing.assert_array_equal(a, b)
    assert a.shape == (40, 2)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("fair", [False, True])
def test_points_without_weight_are_ignored(backend, fair):
    rng = np.random.default_rng(4)
    X, Y, a = rng.normal(size=(20, 2)), rng.normal(size=(15, 2)) + 2, rng.dirichlet(np.ones(20))
    far = np.concatenate([[[1e3, -1e3]], X, [[-1e3, 1e3]]])
    X, Y, a, far, b, Z0 = convert(backend, X, Y, a, far, np.r_[0, a, 0], X[:10])
    kw = dict(init=Z0, n_iter=10, n_projections=10, rng=0, fair=fair)
    want = st.sliced_wasserstein_barycenter([X, Y], [a, None], **kw)
    np.testing.assert_allclose(np.asarray(st.sliced_wasserstein_barycenter([far, Y], [b, None], **kw)),
                               np.asarray(want), atol=1e-9)
    start = st.sliced_wasserstein_barycenter([far, Y], [b, None], n_iter=1, rng=0)
    assert np.abs(np.asarray(start)).max() < 50


def test_fair_lowers_the_largest_cost():
    rng = np.random.default_rng(5)
    clouds = [rng.normal(size=(40, 2)) + s for s in ([0, 0], [0.5, 0], [0, 0.5], [6, 6])]
    costs = {}
    for fair in (False, True):
        Z = st.sliced_wasserstein_barycenter(clouds, fair=fair, rng=0)
        costs[fair] = np.array([st.sliced_cost(Z, X, rng=1, n_projections=500) for X in clouds])
    assert costs[True].max() < 0.7 * costs[False].max()
    assert np.ptp(costs[True]) < np.ptp(costs[False])
    assert costs[False].mean() < costs[True].mean()


def test_torch_keeps_the_dtype_and_gives_no_gradient():
    torch = pytest.importorskip("torch")
    X = torch.randn(10, 2, dtype=torch.float32, generator=torch.Generator().manual_seed(0), requires_grad=True)
    Z = st.sliced_wasserstein_barycenter([X, X + 1], n_iter=2, rng=0)
    assert Z.dtype == torch.float32 and not Z.requires_grad


def test_errors():
    X = np.random.default_rng(6).normal(size=(10, 2))
    for message, Xs, kw in [("at least one cloud", [], {}),
                            ("same d", [X, X[:, :1]], {}),
                            ("same d", [X, X[:0]], {}),
                            ("one entry per cloud", [X, X], {"a": [None]}),
                            ("9 weights for 10 points", [X, X], {"a": [np.ones(9) / 9, None]}),
                            ("takes no weights", [X, X], {"fair": True, "weights": [1, 2]}),
                            ("nonnegative numbers", [X, X], {"weights": [1, -1]}),
                            ("nonnegative numbers", [X, X], {"weights": [0, 0]}),
                            ("nonnegative numbers", [X, X], {"weights": [1, 1, 1]}),
                            ("n_iter", [X, X], {"n_iter": 0}),
                            ("init must have shape", [X, X], {"init": X[:, :1]}),
                            ("init must have shape", [X, X], {"init": X, "n_points": 5})]:
        with pytest.raises(ValueError, match=message):
            st.sliced_wasserstein_barycenter(Xs, **kw)


def test_jit_is_refused():
    jax = pytest.importorskip("jax")
    with pytest.raises(ValueError, match="jit"):
        jax.jit(lambda X: st.sliced_wasserstein_barycenter([X, X + 1], n_iter=1, rng=0))(np.ones((5, 2)))


@pytest.mark.parametrize("kw", [{"n_points": 0}, {"init": np.zeros((0, 2))}, {"init": np.full((3, 2), np.nan)}])
def test_bad_starts_are_refused(kw):
    with pytest.raises(ValueError, match="n_points|init"):
        st.sliced_wasserstein_barycenter([np.ones((4, 2))], **kw)
