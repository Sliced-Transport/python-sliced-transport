# SPDX-License-Identifier: MIT
"""jax as most users run it: x64 off, float32 arrays. Values against float64 numpy."""

import numpy as np
import pytest

import sliced_transport as st

jax = pytest.importorskip("jax")
import jax.numpy as jnp

RNG = np.random.default_rng(0)
X, Y = RNG.normal(size=(40, 3)), RNG.normal(size=(30, 3)) + 0.5
A, B = RNG.dirichlet(np.ones(40)), RNG.dirichlet(np.ones(30))
SX, SY = (Z / np.linalg.norm(Z, axis=1, keepdims=True) for Z in (X, Y))
THETA = st.SphereIID().sample(16, 3, rng=0, like=X)
FRAMES = st.SphereToCircle().default_sampler().sample(16, 3, rng=0, like=X)


@pytest.fixture(autouse=True)
def x64_off():
    if hasattr(jax, "enable_x64"):
        context = jax.enable_x64(False)
    else:
        from jax.experimental import enable_x64
        context = enable_x64(False)
    with context:
        yield


def regularized(solve):
    return lambda *z, **kw: solve(*z, eps=0.5, n_iter=200, warn=False, **kw)


CASES = {
    "sw1": (st.sliced_wasserstein, dict(p=1)), "sw2": (st.sliced_wasserstein, {}),
    "sw3": (st.sliced_wasserstein, dict(p=3)), "energy": (st.energy_based_sliced_wasserstein, {}),
    "min_swgg": (st.min_swgg, {}), "est": (st.expected_sliced_transport, {}),
    "orlicz": (st.sliced_orlicz_wasserstein, {}), "spherical": (st.spherical_sliced_wasserstein, {}),
    "srot": (regularized(st.sliced_regularized_ot), {}),
    "sparse_srot": (regularized(st.sparse_sliced_regularized_ot), {}),
}


@pytest.mark.parametrize("name", CASES)
def test_values_gradients_and_jit(name):
    f, kw = CASES[name]
    points, theta = ((SX, SY), FRAMES) if name == "spherical" else ((X, Y), THETA)
    want = float(f(*points, A, B, theta=theta, **kw))
    args = [jnp.asarray(z, jnp.float32) for z in (*points, A, B)]
    g = lambda *z: f(*z, theta=jnp.asarray(theta, jnp.float32), **kw)
    value, grad = jax.value_and_grad(g)(*args)
    assert value.dtype == grad.dtype == jnp.float32
    assert jnp.isfinite(grad).all() and jnp.abs(grad).max() > 0
    np.testing.assert_allclose([value, jax.jit(g)(*args)], want, rtol=5e-6)


def test_optimized_slices_and_streams():
    x, y = jnp.asarray(X, jnp.float32), jnp.asarray(Y, jnp.float32)
    start = THETA[:1]
    want = float(st.max_sliced_wasserstein(X, Y, init=start))
    assert float(st.max_sliced_wasserstein(x, y, init=jnp.asarray(start, jnp.float32))) == pytest.approx(want, rel=1e-3)
    stream = st.SlicedStream(3, st.quantile_estimators.StoreAll(), theta=jnp.asarray(THETA, jnp.float32)).update(x)
    assert float(st.stream_sliced_wasserstein(stream, y)) == pytest.approx(
        float(st.sliced_wasserstein(X, Y, theta=THETA)), rel=1e-5)


def test_plans_with_more_pairs_than_int32():
    """n m > 2^31: the pairs must not be merged through an int32 key."""
    n, theta = 50_000, np.eye(2, dtype=np.float32)
    x = RNG.normal(size=(n, 2)).astype(np.float32)
    y = RNG.normal(size=(n, 2)).astype(np.float32) + 1
    for f in (st.min_swgg, st.expected_sliced_transport):
        want, ref = f(x, y, theta=theta, return_plan=True)
        value, plan = f(jnp.asarray(x), jnp.asarray(y), theta=jnp.asarray(theta), return_plan=True)
        assert float(value) == pytest.approx(float(want), rel=1e-4)
        np.testing.assert_array_equal(plan.i, ref.i)
        np.testing.assert_array_equal(plan.j, ref.j)
        np.testing.assert_allclose(np.bincount(np.asarray(plan.j), np.asarray(plan.w, float), n) * n, 1, atol=1e-3)


def test_pair_keys_without_overflow_agree():
    from sliced_transport.backends import get_backend
    from sliced_transport.solvers._common import _pair_keys
    i, j = jnp.asarray(RNG.integers(0, 5, 60)), jnp.asarray(RNG.integers(0, 4, 60))
    nx = get_backend(i)
    small, large = _pair_keys(nx, i, j, 5, 4), _pair_keys(nx, i, j, 2**20, 2**20)
    np.testing.assert_array_equal(jnp.argsort(small[0], stable=True), jnp.argsort(large[0], stable=True))
    for key, decode in (small, large):
        np.testing.assert_array_equal(jnp.stack(decode(key)), jnp.stack([i, j]))
