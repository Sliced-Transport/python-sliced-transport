# SPDX-License-Identifier: MIT
"""Vertical sliced Wasserstein: its definition with exact Gaussian processes, the MMD, and gradients."""

import numpy as np
import pytest

import sliced_transport as st

S = 1.3


def collections():
    rng = np.random.default_rng(0)
    Xs = [rng.normal(size=(20, 2)) + rng.normal(size=2) for _ in range(6)]
    Ys = [1.5 * rng.normal(size=(rng.integers(5, 25), 2)) + rng.normal(size=2) for _ in range(5)]
    return Xs, Ys


def gram(X, Y):
    return np.exp(-((X[:, None] - Y[None]) ** 2).sum(-1) / (2 * S**2))


@pytest.mark.parametrize("p", [1, 2, 3])
def test_matches_the_definition(p):
    """Random functions drawn from the exact Gaussian process at the points, averaged over each cloud."""
    Xs, Ys = collections()
    points = np.concatenate(Xs + Ys)
    average = np.zeros((len(Xs) + len(Ys), len(points)))
    start = 0
    for row, cloud in zip(average, Xs + Ys):
        row[start:start + len(cloud)] = 1 / len(cloud)
        start += len(cloud)
    root = np.linalg.cholesky(average @ gram(points, points) @ average.T + 1e-12 * np.eye(len(average)))
    values = np.random.default_rng(1).normal(size=(20_000, len(average))) @ root.T
    exact = st.solve_line(values[:, :len(Xs)], values[:, len(Xs):], cost=p).cost.mean() ** (1 / p)
    value = st.vertical_sliced_wasserstein(Xs, Ys, bandwidth=S, p=p, n_features=5000, n_projections=5000, rng=0)
    np.testing.assert_allclose(value, exact, rtol=0.03)


def test_one_cloud_each_is_the_mmd():
    X, Y = (c[0] for c in collections())
    mmd = (gram(X, X).mean() + gram(Y, Y).mean() - 2 * gram(X, Y).mean()) ** 0.5
    value = st.vertical_sliced_wasserstein([X], [Y], bandwidth=S, n_features=5000, n_projections=5000, rng=0)
    np.testing.assert_allclose(value, mmd, rtol=0.03)


def test_embedding_distances_approximate_the_mmd_and_use_the_weights():
    Xs, _ = collections()
    W = np.random.default_rng(0).normal(size=(20_000, 2)) / S
    Z = st.fourier_mean_embedding(Xs[:2], W)
    mmd2 = gram(Xs[0], Xs[0]).mean() + gram(Xs[1], Xs[1]).mean() - 2 * gram(Xs[0], Xs[1]).mean()
    np.testing.assert_allclose(((Z[0] - Z[1]) ** 2).sum(), mmd2, rtol=0.05)
    w = np.arange(20)
    repeated = np.repeat(Xs[0], w, axis=0)
    np.testing.assert_allclose(st.fourier_mean_embedding([Xs[0], repeated], W, a=[w, None])[0],
                               st.fourier_mean_embedding([repeated], W)[0])


def test_order_of_the_clouds_does_not_matter_and_identical_collections_are_at_zero():
    Xs, Ys = collections()
    kw = {"bandwidth": S, "rng": 0}
    assert st.vertical_sliced_wasserstein(Xs, Xs[::-1], **kw) < 1e-12
    np.testing.assert_allclose(st.vertical_sliced_wasserstein(Xs, Ys, **kw),
                               st.vertical_sliced_wasserstein(Xs[::-1], Ys, **kw))
    assert st.vertical_sliced_wasserstein(Xs, Ys, n_projections="auto", **kw) > 0
    doubled = st.vertical_sliced_wasserstein(Xs + Xs[:1], Ys, **kw)
    weighted = st.vertical_sliced_wasserstein(Xs, Ys, weights_x=np.array([2, 1, 1, 1, 1, 1]) / 7, **kw)
    np.testing.assert_allclose(doubled, weighted)


def test_gradient_torch():
    torch = pytest.importorskip("torch")
    Xs, Ys = collections()
    Xs = [torch.tensor(X[:6], requires_grad=True) for X in Xs[:3]]
    Ys = [torch.tensor(Y) for Y in Ys]

    def loss(*Xs):
        return st.vertical_sliced_wasserstein(list(Xs), Ys, bandwidth=S, n_features=8, n_projections=10, rng=0,
                                              split_mean=False)

    assert torch.autograd.gradcheck(loss, Xs)


def test_jit_and_gradient_jax():
    jax = pytest.importorskip("jax")
    rng = np.random.default_rng(0)
    X, Y = (jax.numpy.asarray(rng.normal(size=(5, 12, 2))) for _ in range(2))

    def loss(X):
        return st.vertical_sliced_wasserstein(X, Y, bandwidth=S, n_features=16, rng=jax.random.PRNGKey(0))

    value, grad = jax.jit(jax.value_and_grad(loss))(X)
    np.testing.assert_allclose(value, loss(X), rtol=1e-4)
    assert np.isfinite(grad).all() and grad.shape == X.shape


def test_errors():
    Xs, Ys = collections()
    for kw, error in (({"bandwidth": 0}, ValueError), ({"bandwidth": 1, "n_features": 0}, ValueError),
                      ({"bandwidth": 1, "projection": st.Linear()}, TypeError)):
        with pytest.raises(error):
            st.vertical_sliced_wasserstein(Xs, Ys, **kw)
    with pytest.raises(ValueError, match="frequencies"):
        st.fourier_mean_embedding(Xs, np.zeros((4, 3)))
