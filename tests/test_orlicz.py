# SPDX-License-Identifier: MIT
"""Orlicz-Wasserstein norm on the line (gap functional) and the sliced Orlicz-Wasserstein distance.

Checked against closed forms (phi(t) = t^p gives W_p; phi(t) = (t^2 + t^4) / 2 has an explicit root), a plain
numpy bisection, across backends, under jit, and with finite-difference gradients.
"""

import numpy as np
import pytest
from _arrays import BACKENDS, jax, jnp, needs_jax, needs_torch, to_b, to_np, torch

import sliced_transport as st
from sliced_transport.costs import ExpN, HuberN, Orlicz, PowerN
from sliced_transport.protocols import GapFunctional


def data(seed=0, L=4, n=30, m=20):
    rng = np.random.default_rng(seed)
    a, b = rng.random(n), rng.random(m)
    return rng.normal(size=(L, n)), rng.normal(size=(L, m)) + 1.0, a / a.sum(), b / b.sum()


def luxemburg(gaps, w, phi, c1):
    """Reference: bisection for sum w phi(g / v) = 1, one problem."""
    lo, hi = (w * gaps).sum() / c1 * 0.5, gaps.max() / c1 * 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        with np.errstate(over="ignore"):
            lo, hi = (lo, mid) if (w * phi(gaps / mid)).sum() < 1 else (mid, hi)
    return hi


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("p", [1, 2, 3.5])
def test_power_n_function_is_wasserstein(backend, p):
    u, v, a, b = data()
    B = lambda z: to_b(z, backend)
    for (uu, vv, aa, bb) in [(u, u[:, ::-1] + 1, None, None), (u, v, None, None), (u, v, a, b)]:
        got = st.solve_line(B(uu), B(vv), B(aa), B(bb), cost=Orlicz(PowerN(p))).cost
        want = st.solve_line(uu, vv, aa, bb, cost=p).cost ** (1 / p)
        np.testing.assert_allclose(to_np(got), want, rtol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_exponential_against_bisection_from_plan(backend):
    u, v, a, b = data(1)
    plan = st.solve_line(u, v, a, b, return_plan=True).plan
    gaps = np.abs(np.take_along_axis(u, plan.i, 1) - np.take_along_axis(v, plan.j, 1))
    for q in (1, 2):
        want = [luxemburg(gaps[l], plan.w[l], lambda t: np.exp(t ** q) - 1, np.log(2) ** (1 / q)) for l in range(4)]
        got = st.solve_line(to_b(u, backend), to_b(v, backend), to_b(a, backend), to_b(b, backend),
                            cost=Orlicz(ExpN(q))).cost
        np.testing.assert_allclose(to_np(got), want, rtol=1e-11)


def huber(t, d):
    h = lambda t: np.where(t <= d, 0.5 * t * t, d * (t - 0.5 * d))
    return h(t) / h(1.0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("delta", [0.1, 1.0, 1.4, 3.0])
def test_huber_against_bisection_from_plan(backend, delta):
    u, v, a, b = data(1)
    phi = HuberN(delta)
    t = np.linspace(0, 5, 101)
    np.testing.assert_allclose(phi(t), huber(t, delta), rtol=1e-14)
    np.testing.assert_allclose(phi(np.array([phi.inverse_at_one])), 1.0, rtol=1e-14)
    plan = st.solve_line(u, v, a, b, return_plan=True).plan
    gaps = np.abs(np.take_along_axis(u, plan.i, 1) - np.take_along_axis(v, plan.j, 1))
    want = [luxemburg(gaps[l], plan.w[l], lambda t: huber(t, delta), phi.inverse_at_one) for l in range(4)]
    got = st.solve_line(to_b(u, backend), to_b(v, backend), to_b(a, backend), to_b(b, backend),
                        cost=Orlicz(phi)).cost
    np.testing.assert_allclose(to_np(got), want, rtol=1e-11)


def test_huber_limits_outliers_and_errors():
    u, v, a, b = data(5)
    norm = lambda d, v=v: st.solve_line(u, v, a, b, cost=Orlicz(HuberN(d))).cost
    w1 = st.solve_line(u, v, a, b, cost=1).cost
    w2 = st.solve_line(u, v, a, b, cost=2).cost ** 0.5
    np.testing.assert_allclose(norm(100.0), w2, rtol=1e-12)
    np.testing.assert_allclose(norm(1e-6), w1, rtol=1e-5)
    far = v.copy()
    far[:, 0] += 100.0
    w2_far = st.solve_line(u, far, a, b, cost=2).cost ** 0.5
    assert np.all(norm(0.5, far) / norm(0.5) < w2_far / w2)
    for bad in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError, match="delta"):
            HuberN(bad)


def test_custom_callable_closed_form_and_inverse():
    u, v, _, _ = data(2, n=25, m=25)
    orl = Orlicz(lambda t: (t ** 2 + t ** 4) / 2)
    assert abs(orl.inverse_at_one - 1.0) < 1e-12
    g2 = (np.sort(u, 1) - np.sort(v, 1)) ** 2
    m2, m4 = g2.mean(1), (g2 * g2).mean(1)
    np.testing.assert_allclose(st.solve_line(u, v, cost=orl).cost, np.sqrt((m2 + np.sqrt(m2 ** 2 + 8 * m4)) / 4),
                               rtol=1e-12)
    assert isinstance(orl, GapFunctional) and "Orlicz" in repr(orl)


def test_properties_zero_scaling_power():
    u, v, a, b = data(3)
    orl = Orlicz()
    np.testing.assert_array_equal(st.solve_line(u, u, cost=orl).cost, 0.0)
    w = st.solve_line(u, v, a, b, cost=orl).cost
    np.testing.assert_allclose(st.solve_line(3 * u, 3 * v, a, b, cost=orl).cost, 3 * w, rtol=1e-12)
    np.testing.assert_allclose(st.solve_line(u, v, a, b, cost=Orlicz(power=3)).cost, w ** 3, rtol=1e-12)
    big = u.copy(); big[:, 0] = 1e6
    assert np.all(np.isfinite(st.solve_line(big, v, cost=orl).cost))


def test_errors():
    u, v, _, _ = data()
    with pytest.raises(TypeError):
        st.solve_circle(u % 1, v % 1, cost=Orlicz())
    with pytest.raises(TypeError):
        st.CircleSolver(Orlicz())
    with pytest.raises(ValueError):
        Orlicz(power=0)
    with pytest.raises(ValueError):
        PowerN(0.5)
    if torch is not None:
        with pytest.raises(ValueError, match="inverse_at_one"):
            Orlicz(lambda t: torch.exp(t) - 1)
    X = np.zeros((5, 2))
    with pytest.raises(TypeError):
        st.sliced_orlicz_wasserstein(X, X, cost=2)


@pytest.mark.parametrize("backend", BACKENDS)
def test_sliced_orlicz(backend):
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(40, 3)), rng.normal(size=(25, 3)) + 0.5
    theta = st.SphereIID().sample(12, 3, rng=0, like=X)
    B = lambda z: to_b(z, backend)
    got = st.sliced_orlicz_wasserstein(B(X), B(Y), theta=B(theta), p=2)
    per = st.sliced_cost_details(X, Y, theta=theta, cost=Orlicz()).costs
    np.testing.assert_allclose(to_np(got), np.sqrt((per ** 2).mean()), rtol=1e-12)
    sw = st.sliced_wasserstein(X, Y, theta=theta, p=2)
    np.testing.assert_allclose(to_np(st.sliced_orlicz_wasserstein(B(X), B(Y), theta=B(theta), phi=PowerN(2),
                                                                  chunk_size=5)), sw, rtol=1e-12)
    mx = st.sliced_orlicz_wasserstein(B(X), B(Y), theta=B(theta), reduce="max", p=1)
    np.testing.assert_allclose(to_np(mx), per.max(), rtol=1e-12)


@needs_torch
@pytest.mark.parametrize("phi", ["exp", "huber", "callable"])
def test_torch_gradcheck_points_and_weights(phi):
    u, v, a, b = data(4, L=2, n=7, m=5)
    cost = {"exp": Orlicz(), "huber": Orlicz(HuberN(0.8)),
            "callable": Orlicz(lambda t: torch.exp(t ** 2) - 1, inverse_at_one=np.log(2) ** 0.5)}[phi]
    args = (torch.tensor(u, requires_grad=True), torch.tensor(v, requires_grad=True),
            torch.tensor(np.log(a), requires_grad=True), torch.tensor(np.log(b), requires_grad=True))
    f = lambda u, v, la, lb: st.solve_line(u, v, torch.softmax(la, 0), torch.softmax(lb, 0), cost=cost).cost
    assert torch.autograd.gradcheck(f, args, atol=1e-5, rtol=1e-4)


@needs_jax
def test_jax_jit_vmap_grad():
    rng = np.random.default_rng(0)
    X, Y = jnp.asarray(rng.normal(size=(30, 3))), jnp.asarray(rng.normal(size=(30, 3)) + 0.5)
    theta = jnp.asarray(st.SphereIID().sample(8, 3, rng=0, like=np.zeros(1)))
    f = lambda X: st.sliced_orlicz_wasserstein(X, Y, theta=theta)
    np.testing.assert_allclose(jax.jit(f)(X), f(X), rtol=1e-12)
    g = jax.jit(jax.grad(f))(X)
    eps, D = 1e-6, np.random.default_rng(1).normal(size=X.shape)
    fd = (f(X + eps * D) - f(X - eps * D)) / (2 * eps)
    np.testing.assert_allclose((np.asarray(g) * D).sum(), fd, rtol=1e-5)
    np.testing.assert_allclose(jax.vmap(f)(jnp.stack([X, X + 1]))[0], f(X), rtol=1e-12)
