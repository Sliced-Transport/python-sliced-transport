# SPDX-License-Identifier: MIT
"""Values compared with a formula, a repeated point, a stored cloud or the other array library."""

import numpy as np
import pytest

import sliced_transport as st

r = np.random.default_rng(0)
X, Y = r.normal(size=(7, 3)), r.normal(size=(5, 3)) + 0.5
w = np.array([3, 1, 0, 2, 1, 1, 2])
a = w / w.sum()
TH = r.normal(size=(9, 3))
TH /= np.linalg.norm(TH, axis=1, keepdims=True)


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("p", [1, 2])
def test_max_k_of_a_translation(k, p):
    v = np.array([1.0, 2.0, -2.0])
    got = st.max_k_sliced_wasserstein(X, X + v, a, a, k=k, p=p, rng=0)
    np.testing.assert_allclose(got, 3 / np.sqrt(k), rtol=1e-4)


@pytest.mark.parametrize("kw", [{}, {"reduce": "max"}, {"p": 1}, {"quantile": st.TrimmedQuantile(0.1)},
                                {"solver": st.PartialLineSolver(n_matched=3)},
                                {"solver": st.UnbalancedLineSolver(reg_m=1.0)}], ids=str)
def test_stream_options_equal_the_cloud(kw):
    mu = st.SlicedStream(3, st.StoreAll(), theta=TH)
    nu = mu.twin()
    mu.update(X)
    nu.update(Y)
    cloud = dict(kw, split_mean=False) if "solver" in kw else kw
    np.testing.assert_allclose(st.stream_sliced_wasserstein(mu, nu, **kw),
                               st.sliced_wasserstein(X, Y, theta=TH, **cloud), rtol=1e-12)


def test_vertical_weights_of_the_clouds_on_both_sides():
    kw = dict(bandwidth=1.0, rng=0, n_projections=9)
    np.testing.assert_allclose(st.vertical_sliced_wasserstein([X], [Y, X + 1], weights_y=[0.25, 0.75], **kw),
                               st.vertical_sliced_wasserstein([X], [Y, X + 1, X + 1, X + 1], **kw), rtol=1e-12)


@pytest.mark.parametrize("p", [1, 2])
def test_stereographic_written_out(p):
    gen = np.random.default_rng(1)
    S, T = (z / np.linalg.norm(z, axis=1, keepdims=True) for z in gen.normal(size=(2, 11, 3)))
    pole = np.array([0.0, 0.0, 1.0])
    ang = np.linspace(0.1, 3.0, 6)
    theta = np.c_[np.cos(ang), np.sin(ang), 0 * ang]

    def line(Z):
        part = Z - np.outer(Z @ pole, pole)
        return np.arccos(-(Z @ pole))[:, None] / np.pi * (part @ theta.T) / np.linalg.norm(part, axis=1)[:, None]

    want = np.mean(np.abs(np.sort(line(S), 0) - np.sort(line(T), 0)) ** p) ** (1 / p)
    got = st.stereographic_sliced_wasserstein(S, T, pole=pole, p=p, theta=theta, split_mean=False)
    np.testing.assert_allclose(got, want, rtol=1e-10)


def test_merge_of_stored_points_is_exact():
    gen = np.random.default_rng(0)
    A, B = gen.normal(size=(300, 3)), gen.normal(size=(50, 3)) + 1
    mu = st.SlicedStream(3, st.StoreAll(), n_projections=8, rng=0).update(A[:20])
    nu = mu.twin().update(A[20:])
    mu.merge(nu)
    np.testing.assert_allclose(st.stream_sliced_wasserstein(mu, B, split_mean=False),
                               st.sliced_wasserstein(A, B, theta=mu.theta, split_mean=False), rtol=1e-12)


def test_search_from_numpy_projections_of_tensors():
    torch = pytest.importorskip("torch")
    A, B = np.random.default_rng(0).normal(size=(2, 20, 3))
    np.testing.assert_allclose(st.min_swgg(torch.tensor(A), torch.tensor(B), theta=np.eye(3)).numpy(),
                               st.min_swgg(A, B, theta=np.eye(3)), rtol=1e-12)


def test_vertical_gradient_jax():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    gen = np.random.default_rng(0)
    A, B, U = (jax.numpy.asarray(gen.normal(size=(3, 6, 2))) for _ in range(3))

    def loss(Z):
        return st.vertical_sliced_wasserstein(Z, B, bandwidth=1.0, n_features=16, n_projections=10,
                                              rng=jax.random.PRNGKey(0), split_mean=False)

    fd = (loss(A + 1e-6 * U) - loss(A - 1e-6 * U)) / 2e-6
    np.testing.assert_allclose((jax.grad(loss)(A) * U).sum(), fd, rtol=1e-6)


@pytest.mark.parametrize("c", [1, 4])
def test_lifted_partial_in_chunks(c):
    kw = dict(n_matched=3, projection=st.Linear(), n_projections=9, rng=0)
    value, plan = st.lifted_partial_ot(X, Y, **kw)
    got, other = st.lifted_partial_ot(X, Y, chunk_size=c, **kw)
    np.testing.assert_allclose(got, value, rtol=1e-12)
    np.testing.assert_allclose(other.to_dense(), plan.to_dense(), atol=1e-12)
