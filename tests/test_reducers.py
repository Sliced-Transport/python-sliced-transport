# SPDX-License-Identifier: MIT
"""Reducers: Mean, Max, Min, Softmax(temperature), Softmin(temperature).

Weights and values against explicit numpy formulas, across backends, with
gradients (torch / jax) and inside sliced_cost; Softmin against the private
softmin of the sliced-regularized module (identical semantics).
"""

import numpy as np
import pytest
from _arrays import BACKENDS, jax, jnp, needs_jax, needs_torch, to_b, to_np, torch

import sliced_transport as st
from sliced_transport.reducers import as_reducer

COSTS = np.array([[0.3, 2.0, 2.0, -1.0, -1.0], [1.0, 1.0, 1.0, 1.0, 1.0], [5.0, 0.1, 7.0, 3.0, 0.2]])


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def expected_weights(name, c, t=1.0):
    if name == "mean":
        return np.full(c.shape, 1.0 / c.shape[-1])
    if name in ("max", "min"):
        k = (c.argmax if name == "max" else c.argmin)(-1)
        return np.eye(c.shape[-1])[k]
    if name == "softmax":
        return softmax(c / t)
    return softmax(-c / t)


REDUCERS = [("mean", st.Mean()), ("max", st.Max()), ("min", st.Min()), ("softmax", st.Softmax()),
            ("softmax", st.Softmax(0.5)), ("softmax", st.Softmax(3.0)), ("softmin", st.Softmin()),
            ("softmin", st.Softmin(0.25))]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("k", range(len(REDUCERS)))
def test_weights_and_values(backend, k):
    name, r = REDUCERS[k]
    t = getattr(r, "temperature", 1.0)
    w = to_np(r.weights(to_b(COSTS, backend)))
    np.testing.assert_allclose(w, expected_weights(name, COSTS, t), rtol=1e-14, atol=1e-16)
    np.testing.assert_allclose(w.sum(-1), 1.0, rtol=1e-14)
    np.testing.assert_allclose(to_np(r(to_b(COSTS, backend))), (w * COSTS).sum(-1), rtol=1e-14)
    assert to_np(r(to_b(COSTS[0], backend))).shape == ()


def test_named_reducers_and_validation():
    for name in ["mean", "max", "min", "softmax", "softmin"]:
        r = as_reducer(name)
        np.testing.assert_allclose(r.weights(COSTS), expected_weights(name, COSTS), rtol=1e-14)
    assert repr(as_reducer("softmin")) == "Softmin(temperature=1)"
    assert repr(st.Softmax(0.5)) == "Softmax(temperature=0.5)"
    np.testing.assert_array_equal(st.Min().weights(COSTS)[0], [0, 0, 0, 1, 0])
    for bad in [0.0, -1.0]:
        with pytest.raises(ValueError, match="temperature"):
            st.Softmax(bad)
        with pytest.raises(ValueError, match="temperature"):
            st.Softmin(bad)
    with pytest.raises(ValueError):
        as_reducer("median")
    with pytest.raises(TypeError):
        as_reducer(np.mean)


def test_temperature_limits_and_scale():
    c = COSTS[2]
    np.testing.assert_allclose(st.Softmax(1e-3)(c), c.max(), rtol=1e-12)
    np.testing.assert_allclose(st.Softmax(1e6)(c), c.mean(), rtol=1e-5)
    np.testing.assert_allclose(st.Softmin(1e-3)(c), c.min(), rtol=1e-12)
    np.testing.assert_allclose(st.Softmin(1e6)(c), c.mean(), rtol=1e-5)
    np.testing.assert_allclose(st.Softmax(2.0).weights(3.0 * c), st.Softmax(2.0 / 3.0).weights(c), rtol=1e-14)


def test_energy_default_temperature_is_unchanged():
    """Softmax() keeps the EBSW weights softmax(costs) bit for bit."""
    e = np.exp(COSTS - COSTS.max(-1, keepdims=True))
    np.testing.assert_array_equal(st.Softmax().weights(COSTS), e / e.sum(-1, keepdims=True))


@pytest.mark.parametrize("backend", BACKENDS)
def test_softmin_is_used_by_regularized(backend):
    from sliced_transport.regularized import _reducer

    c = to_b(COSTS, backend)
    for t in [0.1, 1.0, 4.0]:
        red = _reducer("softmin", t)
        assert isinstance(red, st.Softmin) and red.temperature == t
        e = np.exp(-(COSTS - COSTS.min(-1, keepdims=True)) / t)
        np.testing.assert_allclose(to_np(red.weights(c)), e / e.sum(-1, keepdims=True), rtol=1e-12)


@needs_torch
def test_torch_gradients():
    c0 = torch.as_tensor(COSTS[2])
    for r, expect in [(st.Min(), np.eye(5)[1]), (st.Max(), np.eye(5)[2]),
                      (st.Softmin(0.7), softmax(-COSTS[2] / 0.7))]:
        c = c0.clone().requires_grad_()
        g, = torch.autograd.grad(r(c), c)
        np.testing.assert_allclose(to_np(g), expect, rtol=1e-14, atol=1e-16)
    t = 2.0
    c = c0.clone().requires_grad_()
    g, = torch.autograd.grad(st.Softmax(t)(c), c)
    s = softmax(COSTS[2] / t)
    np.testing.assert_allclose(to_np(g), s + s * (COSTS[2] - (s * COSTS[2]).sum()) / t, rtol=1e-12)


@needs_torch
@needs_jax
@pytest.mark.parametrize("k", range(len(REDUCERS)))
def test_jax_grad_matches_torch(k):
    _, r = REDUCERS[k]
    c = torch.as_tensor(COSTS).requires_grad_()
    g, = torch.autograd.grad(r(c).sum(), c)
    jg = jax.jit(jax.grad(lambda z: r(z).sum()))(jnp.asarray(COSTS))
    np.testing.assert_allclose(np.asarray(jg), to_np(g), rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("reduce", [st.Min(), st.Softmin(0.5), st.Softmax(0.5), "min", "softmin"])
def test_sliced_cost_with_new_reducers(backend, reduce):
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(20, 3)), rng.normal(size=(15, 3)) + 0.3
    theta = st.SphereIID().sample(12, 3, rng=1, like=X)
    costs = np.array([st.sliced_cost(X, Y, theta=theta[l:l + 1]) for l in range(12)])
    r = as_reducer(reduce)
    out = st.sliced_cost(to_b(X, backend), to_b(Y, backend), theta=to_b(theta, backend), reduce=reduce)
    np.testing.assert_allclose(to_np(out), (r.weights(costs) * costs).sum(), rtol=1e-12)
