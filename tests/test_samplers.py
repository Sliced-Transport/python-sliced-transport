# SPDX-License-Identifier: MIT
"""Checks of the samplers of orthonormal frames."""

import numpy as np
import pytest

import sliced_transport as st


@pytest.mark.parametrize("d", [2, 3, 50])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_two_frames_are_the_qr_frames(d, dtype):
    """The direct formula for k = 2 gives the sign-normalized QR factor, orthonormal to machine precision."""
    like = np.zeros(1, dtype)
    frames = st.StiefelIID(2).sample(2000, d, rng=np.random.default_rng(0), like=like)
    g = np.random.default_rng(0)
    nx = st.backends.get_backend(like)
    want = nx.qr(nx.rng_normal(g, (2000, d, 2), like))
    eps = np.finfo(dtype).eps
    assert frames.dtype == dtype and frames.shape == (2000, d, 2)
    assert np.abs(np.swapaxes(frames, 1, 2) @ frames - np.eye(2)).max() < 20 * eps
    assert np.median(np.abs(frames - want).max((1, 2))) < 20 * eps and np.abs(frames - want).max() < 1e5 * eps


@pytest.mark.parametrize("library", ["numpy", "torch", "jax"])
def test_data_and_projections_can_use_the_same_seed(library):
    """``rng=0`` must not give the directions of the first points of data drawn with the seed 0."""
    n, d = 60, 100
    if library == "numpy":
        X, Y = np.random.default_rng(0).normal(size=(2, n, d))
    elif library == "torch":
        torch = pytest.importorskip("torch")
        X, Y = torch.randn(2, n, d, generator=torch.Generator().manual_seed(0))
    else:
        jax = pytest.importorskip("jax")
        X, Y = jax.random.normal(jax.random.key(0), (2, n, d))
    same = float(st.sliced_wasserstein(X, Y, n_projections=50, rng=0))
    others = [float(st.sliced_wasserstein(X, Y, n_projections=50, rng=seed)) for seed in range(1, 9)]
    assert min(others) * 0.9 < same < max(others) * 1.1
    theta = np.asarray(st.SphereIID().sample(50, d, rng=0, like=X))
    cosines = theta @ np.asarray(X).T / np.linalg.norm(np.asarray(X), axis=1)
    assert abs(cosines).max() < 0.7


def _stream(X, Y, **kw):
    mu = st.SlicedStream(3, **kw).update(X)
    return st.stream_sliced_wasserstein(mu, mu.twin().update(Y))


@pytest.mark.parametrize("call", [
    lambda X, Y, rng: st.sliced_wasserstein(X, Y, rng=rng),
    lambda X, Y, rng: st.sliced_wasserstein(X, Y, sampler=st.SphereOrthogonal(), n_projections="auto", rng=rng),
    lambda X, Y, rng: st.sliced_wasserstein(X, Y, sampler=st.samplers.EqualAreaQMC(), n_projections=8, rng=rng),
    lambda X, Y, rng: st.optimize_slices(X, Y, n_projections=8, rng=rng).value,
    lambda X, Y, rng: st.optimize_slices(X, Y, n_projections=2, init="random", rng=rng).value,
    lambda X, Y, rng: st.sliced_gromov_wasserstein(X, Y[:, :2], rng=rng),
    lambda X, Y, rng: _stream(X, Y, rng=rng),
    lambda X, Y, rng: _stream(X, Y, estimator=st.Reservoir(9), rng=rng),
    lambda X, Y, rng: st.sliced_wasserstein_barycenter([X, Y], n_points=9, n_projections=8, rng=rng)[0, 0],
    lambda X, Y, rng: st.min_swgg(X, Y, rng=rng),
])
def test_an_integer_seed_is_never_the_seed_of_numpy(call, monkeypatch):
    X, Y = np.random.default_rng(0).normal(size=(2, 40, 3))
    default_rng, seeds = np.random.default_rng, []

    def record(seed=None):
        seeds.append(seed)
        return default_rng(seed)

    monkeypatch.setattr(np.random, "default_rng", record)
    value = float(call(X, Y, 12345))
    assert seeds and 12345 not in [s for s in seeds if isinstance(s, (int, np.integer))]
    assert float(call(X, Y, 12345)) == value
