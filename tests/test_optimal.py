# SPDX-License-Identifier: MIT
"""Optimized slicing: max-SW, max-K-SW, o-OSW and OSW with linear projections.

Checked: feasibility of the slicing matrix, the lower bound of W_2^2 (POT), the ordering of the distances, the
closed-form gradient against finite differences, a problem with a known maximizer, agreement across backends, and
gradients of the value.
"""

import numpy as np
import pytest
from _arrays import BACKENDS, jax, jnp, needs_jax, needs_torch, to_b, to_np, torch

import sliced_transport as st
from sliced_transport import optimal as O
from sliced_transport.protocols import SliceConstraint

ot = pytest.importorskip("ot")


def clouds(seed=0, n=120, m=120, d=4):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)), rng.normal(size=(m, d)) * np.linspace(0.5, 2.0, d) + 0.5


def w2sq(X, Y, a=None, b=None):
    a = np.full(len(X), 1 / len(X)) if a is None else a
    b = np.full(len(Y), 1 / len(Y)) if b is None else b
    return ot.emd2(a, b, ot.dist(X, Y))


def test_constraint_projections():
    A = np.random.default_rng(0).normal(size=(3, 5))
    np.testing.assert_allclose(np.linalg.norm(O.Sphere().project(A), axis=1), 1.0)
    Q = O.Orthonormal().project(A)
    np.testing.assert_allclose(Q @ Q.T, np.eye(3), atol=1e-12)
    T = O.Orthonormal().project(A.T)
    np.testing.assert_allclose(T.T @ T, np.eye(3), atol=1e-12)
    S = O.SpectralBall().project(3 * A)
    assert np.linalg.norm(S, 2) <= 1 + 1e-12
    small = 0.1 * A / np.linalg.norm(A, 2)
    np.testing.assert_allclose(O.SpectralBall().project(small), small, atol=1e-14)
    assert all(isinstance(c, SliceConstraint) for c in (O.Sphere(), O.Orthonormal(), O.SpectralBall()))
    with pytest.raises(ValueError):
        O.as_constraint("simplex")


@pytest.mark.parametrize("p", [1.0, 2.0, 3.0])
def test_closed_form_gradient(p):
    X, Y = clouds(1, n=40, m=30)
    rng = np.random.default_rng(0)
    a = rng.random(40); a /= a.sum()
    from sliced_transport.backends import get_backend
    nx = get_backend(X)
    A, D = rng.normal(size=(3, 4)), rng.normal(size=(3, 4))
    f = lambda A: O._costs_and_grad(nx, X, Y, a, None, A, p)[0].sum()
    G = O._costs_and_grad(nx, X, Y, a, None, A, p)[1]
    eps = 1e-6
    np.testing.assert_allclose((G * D).sum(), (f(A + eps * D) - f(A - eps * D)) / (2 * eps), rtol=1e-6)


def test_lower_bounds_and_ordering():
    X, Y = clouds()
    d, W = X.shape[1], w2sq(X, Y)
    r_max = st.optimize_slices(X, Y, constraint="sphere")
    r_orth = st.optimize_slices(X, Y, constraint="orthonormal")
    r_osw = st.optimize_slices(X, Y)
    r_2d = st.optimize_slices(X, Y, n_projections=2 * d, rng=0)
    for r, L in ((r_max, 1), (r_orth, d), (r_osw, d), (r_2d, 2 * d)):
        assert tuple(r.theta.shape) == (L, d) and tuple(r.costs.shape) == (L,) and r.n_iter >= 1
        assert np.linalg.norm(r.theta, 2) <= 1 + 1e-10
        assert 0 < float(r.value) <= W * (1 + 1e-10)
        np.testing.assert_allclose(r.value, r.costs.sum(), rtol=1e-13)
        np.testing.assert_allclose(r.value, L * st.sliced_cost(X, Y, theta=r.theta), rtol=1e-12)
    np.testing.assert_allclose(r_orth.theta @ r_orth.theta.T, np.eye(d), atol=1e-10)
    assert float(r_max.value) <= float(r_orth.value) * (1 + 1e-9)
    assert float(r_max.value) >= float(st.sliced_cost(X, Y, n_projections=500, rng=0, reduce="max")) * (1 - 1e-3)
    np.testing.assert_allclose(st.max_sliced_wasserstein(X, Y), np.sqrt(r_max.value), rtol=1e-12)
    np.testing.assert_allclose(st.optimal_sliced_wasserstein(X, Y), np.sqrt(r_osw.value), rtol=1e-12)
    np.testing.assert_allclose(st.optimal_sliced_wasserstein(X, Y, orthonormal=True), np.sqrt(r_orth.value), rtol=1e-12)
    np.testing.assert_allclose(st.max_k_sliced_wasserstein(X, Y, k=d), np.sqrt(r_orth.value / d), rtol=1e-12)
    k2 = st.optimize_slices(X, Y, constraint="orthonormal", n_projections=2)
    np.testing.assert_allclose(st.max_k_sliced_wasserstein(X, Y, k=2), np.sqrt(k2.value / 2), rtol=1e-12)


def test_translation_is_recovered_exactly():
    X = np.random.default_rng(0).normal(size=(80, 5))
    t = np.array([1.0, -2.0, 0.5, 0.0, 3.0])
    Y = X + t
    for kw in (dict(constraint="sphere"), dict(constraint="orthonormal"), dict(), dict(n_projections=8, rng=1)):
        np.testing.assert_allclose(st.optimize_slices(X, Y, **kw).value, t @ t, rtol=1e-6)
    np.testing.assert_allclose(st.max_sliced_wasserstein(X, Y, p=1), np.linalg.norm(t), rtol=1e-6)


def test_weights_unequal_sizes_and_inits():
    X, Y = clouds(2, n=90, m=60)
    rng = np.random.default_rng(0)
    a = rng.random(90); a /= a.sum()
    W = w2sq(X, Y, a)
    for init in ("auto", "gaussian", "random", np.eye(4)):
        r = st.optimize_slices(X, Y, a, None, init=init, rng=0)
        assert 0 < float(r.value) <= W * (1 + 1e-10)
    r0 = st.optimize_slices(X, Y, a, None, max_iter=0)
    assert r0.n_iter == 0 and not r0.converged
    assert float(st.optimize_slices(X, Y, a, None).value) >= float(r0.value)
    r1, r2 = st.optimize_slices(X, Y, init="random", rng=3), st.optimize_slices(X, Y, init="random", rng=3)
    np.testing.assert_array_equal(r1.theta, r2.theta)


def test_errors():
    X, Y = clouds(n=20, m=20)
    with pytest.raises(ValueError):
        st.optimize_slices(X, Y, constraint="orthonormal", n_projections=5)
    with pytest.raises(ValueError):
        st.optimize_slices(X, Y, init="gaussian", n_projections=6)
    with pytest.raises(ValueError):
        st.optimize_slices(X, Y, init=np.eye(3))
    with pytest.raises(ValueError):
        st.optimize_slices(X, Y, p=0.5)
    with pytest.raises(TypeError):
        st.optimal_sliced_wasserstein(X, Y, p=1)
    with pytest.raises(ValueError):
        st.optimize_slices(X[0], Y)


@pytest.mark.parametrize("backend", [b for b in BACKENDS if b != "numpy"])
@pytest.mark.parametrize("constraint", ["sphere", "orthonormal", "spectral"])
def test_backends_agree(backend, constraint):
    X, Y = clouds(3)
    ref = st.optimize_slices(X, Y, constraint=constraint)
    got = st.optimize_slices(to_b(X, backend), to_b(Y, backend), constraint=constraint)
    assert type(got.theta).__module__.split(".")[0] in (backend, "jaxlib")
    np.testing.assert_allclose(to_np(got.value), ref.value, rtol=1e-3)
    assert np.linalg.norm(to_np(got.theta), 2) <= 1 + 1e-10


@needs_torch
def test_torch_gradient_is_envelope_gradient():
    X, Y = clouds(4, n=50, m=50)
    Xt = torch.tensor(X, requires_grad=True)
    res = st.optimize_slices(Xt, torch.tensor(Y))
    assert not res.theta.requires_grad
    (g,) = torch.autograd.grad(res.value, Xt)
    Xr = torch.tensor(X, requires_grad=True)
    (want,) = torch.autograd.grad(4 * st.sliced_cost(Xr, torch.tensor(Y), theta=res.theta), Xr)
    np.testing.assert_allclose(g.numpy(), want.numpy(), rtol=1e-12, atol=1e-14)
    Xg = torch.tensor(X, requires_grad=True)
    st.optimal_sliced_wasserstein(Xg, torch.tensor(Y)).backward()
    assert torch.isfinite(Xg.grad).all() and Xg.grad.abs().sum() > 0


@needs_jax
def test_jax_rejects_jit():
    X, Y = clouds(n=20, m=20)
    with pytest.raises(ValueError, match="concrete"):
        jax.jit(lambda X: st.optimize_slices(X, jnp.asarray(Y)).value)(jnp.asarray(X))


@needs_torch
@needs_jax
def test_jax_gradient_matches_torch():
    rng = np.random.default_rng(0)
    X, Y, a = rng.normal(size=(20, 3)), rng.normal(size=(25, 3)) + 1, rng.dirichlet(np.ones(20))
    Xt, at = torch.tensor(X, requires_grad=True), torch.tensor(a, requires_grad=True)
    expected = torch.autograd.grad(st.optimal_sliced_wasserstein(Xt, torch.tensor(Y), at), (Xt, at))
    x, y, w = (jnp.asarray(z) for z in (X, Y, a))
    got = jax.grad(lambda x, w: st.optimal_sliced_wasserstein(x, y, w), argnums=(0, 1))(x, w)
    for g, e in zip(got, expected):
        np.testing.assert_allclose(np.asarray(g), e.numpy(), atol=1e-6)
    with pytest.raises(ValueError, match="jax.jit"):
        jax.jit(lambda x: st.optimal_sliced_wasserstein(x, y))(x)
