# SPDX-License-Identifier: MIT
"""``check_values``: invalid inputs are refused on a GPU too, on request."""

import numpy as np
import pytest

import sliced_transport as st
from sliced_transport.backends.checks import on_devices

gen = np.random.default_rng(0)
X, Y = gen.normal(size=(30, 3)), gen.normal(size=(20, 3)) + 1
S = X / np.linalg.norm(X, axis=1, keepdims=True)
BAD = X.copy()
BAD[7, 1] = np.nan
NEGATIVE = np.r_[-1.0, np.ones(29)] / 28
CASES = {
    "missing value": ("NaN", lambda f: st.sliced_wasserstein(f(BAD), f(Y), rng=0)),
    "missing value of a plan": ("NaN", lambda f: st.sliced_plan(f(BAD), f(Y), rng=0)),
    "missing value on the line": ("NaN", lambda f: st.solve_line(f(BAD[:, 1]), f(Y[:, 0]))),
    "negative weight": ("nonnegative", lambda f: st.sliced_wasserstein(f(X), f(Y), f(NEGATIVE), rng=0)),
    "unequal weights": ("a", lambda f: st.solve_line(f(X[:, 0]), f(Y[:, 0]), f(np.ones(30)), f(np.ones(20)))),
    "off the sphere": ("unit sphere", lambda f: st.spherical_sliced_wasserstein(f(2 * S), f(S), rng=0)),
    "concave cost": ("convex", lambda f: st.sliced_cost(f(X), f(Y), cost=lambda z: abs(z) ** 0.5, rng=0)),
    "cost not even": (r"h\(-z\)", lambda f: st.solve_circle(f(X[:, 0] % 1), f(Y[:, 0] % 1), cost=lambda z: z + z**2)),
}


def on_gpu(library):
    if library == "torch":
        torch = pytest.importorskip("torch")
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None
        return device and (lambda x: torch.tensor(x, dtype=torch.float32, device=device))
    jax = pytest.importorskip("jax")
    return None if jax.default_backend() == "cpu" else lambda x: jax.numpy.asarray(x, jax.numpy.float32)


@pytest.fixture(params=["torch", "jax"])
def gpu(request):
    move = on_gpu(request.param)
    if move is None:
        pytest.skip("needs a GPU")
    return move


@pytest.mark.parametrize("case", CASES)
def test_invalid_inputs_on_a_gpu(gpu, case):
    message, call = CASES[case]
    call(gpu)
    with st.check_values(True), pytest.raises(ValueError, match=message):
        call(gpu)
    call(gpu)


@pytest.mark.parametrize("weighted", [False, True])
def test_valid_inputs_give_the_same_value_on_a_gpu(gpu, weighted):
    w = (np.full(30, 1 / 30), np.full(20, 1 / 20)) if weighted else ()
    call = lambda: float(st.sliced_wasserstein(gpu(X), gpu(Y), *map(gpu, w), rng=0))
    value = call()
    with st.check_values(True):
        assert np.isclose(call(), value, rtol=1e-5)


@pytest.mark.parametrize("on", [False, True])
@pytest.mark.parametrize("case", CASES)
def test_inputs_on_the_cpu_are_always_checked(case, on):
    message, call = CASES[case]
    with st.check_values(on), pytest.raises(ValueError, match=message):
        call(np.asarray)


def test_the_switch():
    from sliced_transport.backends.checks import on_devices

    assert not on_devices()
    try:
        st.check_values(True)
        with st.check_values(False):
            assert not on_devices()
        assert on_devices()
    finally:
        st.check_values(False)
    with pytest.raises(RuntimeError), st.check_values(True):
        raise RuntimeError
    assert not on_devices()
    with pytest.raises(TypeError, match="True or False"):
        st.check_values("yes")


def test_transformations_still_work():
    """The values cannot be read inside them, so the switch changes nothing there."""
    torch, theta = pytest.importorskip("torch"), np.eye(3)
    x, y, t = map(torch.tensor, (X, Y, theta))
    with st.check_values(True):
        out = torch.func.vmap(lambda z: st.sliced_cost(z, y, theta=t))(torch.stack([x, x]))
        torch.func.grad(lambda z: st.sliced_cost(z, y, theta=t))(x)
    assert torch.isclose(out[0], st.sliced_cost(x, y, theta=t))


def test_jax_transformations_still_work():
    jax = pytest.importorskip("jax")
    f = lambda z: st.sliced_cost(z, jax.numpy.asarray(Y), theta=jax.numpy.eye(3))
    x = jax.numpy.asarray(X)
    with st.check_values(True):
        assert np.isclose(jax.jit(f)(x), f(x), rtol=1e-5)
        jax.grad(f)(x)
        jax.vmap(f)(jax.numpy.stack([x, x]))


def test_a_stored_switch_can_be_used_twice():
    switch = st.check_values(True)
    for _ in range(2):
        with switch:
            assert on_devices()
        assert not on_devices()


UNCHECKED = {
    "sliced_wasserstein": {}, "sliced_cost": dict(quantile=st.KernelQuantile()), "sliced_orlicz_wasserstein": {},
    "max_sliced_wasserstein": {}, "min_swgg": {}, "sliced_plan": {}, "sliced_barycentric": {},
    "sliced_regularized_ot": dict(eps=0.5, n_iter=20, warn=False), "cdf_sliced_wasserstein": {},
    "spherical_sliced_wasserstein": {}, "linear_spherical_sliced_ot": {}, "sliced_potentials": {},
}


@pytest.mark.parametrize("bad", ["points", "weights"])
@pytest.mark.parametrize("name", UNCHECKED)
def test_unchecked_nan_gives_no_index_out_of_range(monkeypatch, name, bad):
    """On a GPU, where values are not checked by default, such an index would stop the whole CUDA session."""
    torch = pytest.importorskip("torch")
    from sliced_transport.backends import get_backend
    X = torch.nn.functional.normalize(torch.randn(30, 3, generator=torch.Generator().manual_seed(0)), dim=1)
    Y = X.flip(0)[:20].clone()
    a = torch.full((30,), 1 / 30)
    (X if bad == "points" else a)[3] = float("nan")
    monkeypatch.setattr(type(get_backend(X)), "can_check", staticmethod(lambda x: False))
    try:
        getattr(st, name)(X, Y, a, rng=0, **UNCHECKED[name])
    except (ValueError, np.linalg.LinAlgError, torch.linalg.LinAlgError):
        pass


def test_a_switch_used_inside_itself():
    switch = st.check_values(True)
    with switch:
        with switch:
            pass
        assert on_devices()
    assert not on_devices()
