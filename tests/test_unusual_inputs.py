# SPDX-License-Identifier: MIT
"""Unusual inputs: a correct result, or an error that says what to change."""

import numpy as np
import pytest

import sliced_transport as st

RNG = np.random.default_rng(0)
X, Y = RNG.normal(size=(40, 3)), RNG.normal(size=(30, 3)) + 0.5


def _backends():
    yield np.asarray
    for name in ("torch", "jax.numpy"):
        try:
            yield __import__(name, fromlist=["asarray"]).asarray
        except ImportError:
            pass


@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("smoothing", [None, 0.05])
def test_cdf_ignores_points_without_mass(p, smoothing):
    a = np.r_[np.ones(len(X)), 0.0]
    far = np.r_[X, [[1e6] * 3]]
    options = dict(p=p, smoothing=smoothing, n_projections=50, rng=0)
    for lib in _backends():
        expected = st.cdf_sliced_wasserstein(lib(X), lib(Y), **options)
        np.testing.assert_allclose(st.cdf_sliced_wasserstein(lib(far), lib(Y), lib(a), **options), expected, rtol=1e-3)


def test_kmeans_quantile_with_batched_weights():
    W = RNG.uniform(size=(4, 40))
    W /= W.sum(1, keepdims=True)
    options = dict(quantile=st.KMeansQuantile(3), n_projections=10, rng=0, split_mean=False)
    loop = [st.sliced_wasserstein(X, Y, w, np.full(30, 1 / 30), **options) for w in W]
    batch = st.sliced_wasserstein(X, Y, W, np.full(30, 1 / 30), **options)
    np.testing.assert_allclose(batch, loop, rtol=1e-10)
    batch = st.sliced_wasserstein(np.stack([X, X])[:, None], Y, W, np.full(30, 1 / 30), **options)
    np.testing.assert_allclose(batch, [loop, loop], rtol=1e-10)


def test_complex_numbers_are_refused():
    for lib in _backends():
        Z = lib(X + 1j)
        for f in (st.sliced_wasserstein, st.fast_sliced_wasserstein):
            for clouds in ((Z, lib(Y)), (lib(Y), Z)):
                with pytest.raises(TypeError, match="complex"):
                    f(*clouds)
        with pytest.raises(TypeError, match="complex"):
            st.pairwise_sliced_wasserstein([Z, lib(Y)], rng=0)


@pytest.mark.parametrize("f", [
    st.sliced_wasserstein, st.sliced_plan, st.min_swgg, st.sliced_barycentric,
    lambda X, Y, theta: st.cdf_sliced_wasserstein(X, Y, theta=theta, rng=0),
    lambda X, Y, theta: st.pairwise_sliced_wasserstein([X, Y], theta=theta),
    lambda X, Y, theta: st.sliced_multimarginal_wasserstein([X, Y], theta=theta)])
def test_no_projection_is_refused(f):
    for lib in _backends():
        with pytest.raises(ValueError, match="at least 1"):
            f(lib(X), lib(Y), theta=lib(np.zeros((0, 3))))


def test_lists_of_object_and_half_precision_clouds():
    expected = st.pairwise_sliced_wasserstein([X, Y], rng=0)
    np.testing.assert_allclose(st.pairwise_sliced_wasserstein([X.astype(object), Y.astype(object)], rng=0), expected)
    torch = pytest.importorskip("torch")
    half = [torch.tensor(Z).to(torch.bfloat16) for Z in (X, Y)]
    np.testing.assert_allclose(st.pairwise_sliced_wasserstein(half, rng=0),
                               st.pairwise_sliced_wasserstein([Z.float() for Z in half], rng=0), rtol=1e-6)


def test_torch_func():
    torch = pytest.importorskip("torch")
    A, B = torch.tensor(np.stack([X, X + 1])), torch.tensor(Y)
    theta = torch.eye(3, dtype=torch.float64)

    def dense(Z):
        return st.sliced_plan(Z, B, theta=theta).to_dense()

    assert torch.allclose(torch.func.vmap(dense)(A), torch.stack([dense(Z) for Z in A]))
    with pytest.raises(ValueError, match="torch.func"):
        torch.func.vmap(lambda Z: st.sliced_unbalanced_ot(Z, B, reg_m=1.0, theta=theta))(A)


def test_stream_without_projection():
    with pytest.raises(ValueError, match="theta has no projection"):
        st.SlicedStream(3, theta=np.zeros((0, 3)))
