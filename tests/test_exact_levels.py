# SPDX-License-Identifier: MIT
"""The levels k / n of equal weights are the same numbers in every library, on the CPU and the GPU."""

import numpy as np
import pytest

import sliced_transport as st

SIZES = [82, 98, 200, 400, 777, 3000]


def _jax(x64):
    """JAX, and a context manager with 32-bit or 64-bit numbers."""
    jax = pytest.importorskip("jax")
    if hasattr(jax, "enable_x64"):
        return jax, jax.enable_x64(x64)
    from jax.experimental import enable_x64

    return jax, enable_x64(x64)


def _skip_without(torch, device):
    if not {"cpu": True, "cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available()}[device]:
        pytest.skip("no GPU")


def _quantiles(library, dtype):
    if library == "numpy":
        return lambda x, t: st.quantile(x, t)
    if library.startswith("torch"):
        torch = pytest.importorskip("torch")
        device = library.split()[1]
        _skip_without(torch, device)
        if device == "mps" and dtype == np.float64:
            pytest.skip("no float64 on Apple GPUs")
        return lambda x, t: st.quantile(torch.tensor(x, device=device), torch.tensor(t, device=device)).cpu().numpy()

    def f(x, t):
        jax, precision = _jax(dtype == np.float64)
        with precision:
            quantile = jax.jit(st.quantile) if "jit" in library else st.quantile
            return np.asarray(quantile(jax.numpy.asarray(x), jax.numpy.asarray(t)))

    return f


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("library", ["numpy", "torch cpu", "torch cuda", "torch mps", "jax", "jax jit"])
def test_the_quantile_at_k_over_n_is_the_kth_point(library, dtype):
    f = _quantiles(library, dtype)
    for n in SIZES:
        k = np.arange(1, n + 1)
        np.testing.assert_array_equal(f(k.astype(dtype), k.astype(dtype) / dtype(n)), k)


@pytest.mark.parametrize("n", [200, 400, 3000])
def test_the_embedding_is_the_same_in_jax(n):
    jax, single = _jax(False)
    X = np.random.default_rng(0).normal(size=(n, 3)).astype(np.float32)
    theta = st.SphereIID().sample(20, 3, rng=0, like=X)
    want = st.sliced_wasserstein_embedding([X], theta=theta)
    with single:
        got = np.asarray(st.sliced_wasserstein_embedding([jax.numpy.asarray(X)], theta=jax.numpy.asarray(theta)))
    np.testing.assert_allclose(got, want, atol=1e-6)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("points", [np.float32, np.float64])
@pytest.mark.parametrize("levels", [np.float32, np.float64])
def test_levels_in_another_precision_or_with_weights(points, levels, weighted):
    for n in [1, 3, 10, 49, 82, 200, 1000, 20000]:
        k = np.arange(1, n + 1)
        w = np.full(n, 1 / n, points) if weighted else None
        np.testing.assert_array_equal(st.quantile(k.astype(points), k.astype(levels) / levels(n), w), k)
        between = (k - 0.5) / n
        np.testing.assert_array_equal(st.quantile(k.astype(points), between.astype(levels), w), k)


def test_a_small_level_skips_points_without_weight():
    x, w = np.array([-1e6, 0.0, 1.0]), np.array([0.0, 0.5, 0.5])
    np.testing.assert_array_equal(st.quantile(x, np.array([1e-17, 0.5, 0.5 + 1e-9, 1.0]), w), [0, 0, 1, 1])


@pytest.mark.parametrize("library", ["numpy", "torch cpu", "torch cuda", "torch mps", "jax"])
@pytest.mark.parametrize(("n", "m"), [(30, 64), (93, 8), (200, 200)])
def test_transport_maps_are_the_same_in_every_library(library, n, m):
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(n, 2)), rng.normal(size=(m, 2)) * [2.0, 0.5] + 3
    frames = [st.StiefelIID(2).sample(1, 2, rng=k, like=X)[0] for k in range(3)]

    def one_step(X, Y, convert=np.asarray):
        T = st.SliceMatchingMap(n_steps=1, rng=0).fit(convert(X @ frames[0]), convert(Y @ frames[0]))
        axes, x, y = (np.asarray(z.cpu() if hasattr(z, "cpu") else z, np.float64) for z in T.maps[0])
        return axes, x, y, (X @ frames[0]) @ axes.T, (Y @ frames[0]) @ axes.T

    if library == "numpy":
        convert = np.float32
    elif library == "jax":
        convert = pytest.importorskip("jax").numpy.asarray
    else:
        torch = pytest.importorskip("torch")
        _skip_without(torch, library.split()[1])
        convert = lambda Z: torch.tensor(Z, dtype=torch.float32, device=library.split()[1])
    _, x, y, u, v = one_step(X, Y, convert)
    Q = x.shape[1]
    t = (np.arange(Q) + 0.5) / Q
    for i in range(2):
        np.testing.assert_allclose(x[i], st.quantile(u[:, i], t), atol=2e-6)
        image = st.quantile(v[:, i], t).reshape(n, -1).mean(1)
        np.testing.assert_allclose(y[i], np.repeat(image, Q // n), atol=2e-6)


@pytest.mark.parametrize("outlier", [None, 1e5, 1e6])
@pytest.mark.parametrize("offset", [0.0, 1e5])
def test_transport_maps_with_outliers_and_offsets_in_float32(outlier, offset):
    rng = np.random.default_rng(1)
    X, Y = rng.normal(size=(200, 2)), rng.normal(size=(200, 2))
    if outlier:
        X[0] = outlier
    out = st.SliceMatchingMap(n_steps=1, rng=0).fit_transform((X + offset).astype("f"), (Y + offset).astype("f"))
    assert np.all(np.abs(out[1:].astype(float).std(0) - 1) < 0.25)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("d", [3, 20, 100])
def test_repeated_points_move_together(d, dtype):
    torch = pytest.importorskip("torch")
    for seed in range(5):
        rng = np.random.default_rng(seed)
        X, Y = np.repeat(rng.normal(size=(20, d)), 10, axis=0).astype(dtype), rng.normal(size=(150, d)).astype(dtype)
        for convert in (np.asarray, torch.tensor):
            out = st.SliceMatchingMap(n_steps=5, rng=0).fit_transform(convert(X), convert(Y))
            assert np.ptp(np.asarray(out).reshape(20, 10, d), axis=1).max() < 1e-3


def test_the_quantile_function_is_monotone_near_zero():
    x, w = np.arange(3, dtype="f"), np.array([1e-7, 0.5, 0.5], "f")
    t = np.linspace(0, 2e-6, 401).astype("f")
    assert (np.diff(st.quantile(x, t, w)) >= 0).all()


@pytest.mark.parametrize("weighted", [False, True])
def test_distance_to_the_uniform_law_in_float32(weighted):
    rng = np.random.default_rng(4)
    n = 20000
    u, w = rng.random(n), rng.random(n) if weighted else np.ones(n)
    w = w / w.sum()
    want = st.semidiscrete_w2_uniform_circle(u, w)
    order = np.argsort(u)
    x, a = u[order], w[order]
    low = np.cumsum(a) - a
    old = (a * x**2).sum() - (a * x).sum() ** 2 + (a * x * (1 - a - 2 * low)).sum() + 1 / 12
    np.testing.assert_allclose(want, old, rtol=1e-6)
    grid = np.arange(1000) / 1000
    np.testing.assert_allclose(st.semidiscrete_w2_uniform_circle(grid), 1 / 12e6, rtol=1e-9)
    jax, single = pytest.importorskip("jax"), _jax(False)[1]
    with single:
        got = float(st.semidiscrete_w2_uniform_circle(jax.numpy.asarray(u, "f"), jax.numpy.asarray(w, "f")))
    np.testing.assert_allclose(got, want, rtol=1e-2)
