# SPDX-License-Identifier: MIT
"""Sparse sliced-regularized OT: Sinkhorn on the support of the sliced plan.

Checked against the dense solver with delta = 0 (same plan and value), POT's Sinkhorn with the shifted cost,
across backends, under jit, with gradients, and the segment_logsumexp backend op.
"""

import dataclasses

import numpy as np
import pytest
from _arrays import BACKENDS, jax, jnp, needs_jax, needs_torch, to_b, to_np, torch

import sliced_transport as st
from sliced_transport import regularized as R
from sliced_transport.backends import get_backend
from sliced_transport.regularized import _sparse_sinkhorn


def problem(seed=0, n=40, m=30, d=3, L=6):
    rng = np.random.default_rng(seed)
    X, Y = rng.normal(size=(n, d)), rng.normal(size=(m, d)) + 1.0
    a, b = rng.random(n), rng.random(m)
    return X, Y, a / a.sum(), b / b.sum(), st.SphereIID().sample(L, d, rng=seed, like=X)


@pytest.mark.parametrize("backend", BACKENDS)
def test_segment_logsumexp(backend):
    rng = np.random.default_rng(0)
    idx = np.array([0, 2, 2, 5, 0, 2, 4, 4])
    x = rng.normal(size=8) * 50
    x[6:] = -np.inf
    want = np.full(6, -np.inf)
    for r in (0, 2, 5):
        want[r] = np.log(np.exp(x[idx == r] - x[idx == r].max()).sum()) + x[idx == r].max()
    nx = get_backend(to_b(x, backend))
    I = idx if backend == "numpy" else (torch.as_tensor(idx) if backend == "torch" else jnp.asarray(idx))
    np.testing.assert_allclose(to_np(nx.segment_logsumexp(6, I, to_b(x, backend))), want, rtol=1e-13)
    if backend == "jax":
        np.testing.assert_allclose(jax.jit(lambda x: nx.segment_logsumexp(6, I, x))(jnp.asarray(x)), want, rtol=1e-13)
        g = jax.grad(lambda x: jnp.where(jnp.isfinite(s := nx.segment_logsumexp(6, I, x)), s, 0.0).sum())(jnp.asarray(x))
        assert np.all(np.isfinite(np.asarray(g)))
    if backend == "torch":
        xt = torch.tensor(x, requires_grad=True)
        s = nx.segment_logsumexp(6, I, xt)
        torch.where(torch.isfinite(s), s, torch.zeros_like(s)).sum().backward()
        assert torch.isfinite(xt.grad).all()
        np.testing.assert_allclose(xt.grad[:6].numpy()[idx[:6] == 2].sum(), 1.0, rtol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("log_domain", [True, False])
def test_matches_dense_with_delta_zero(backend, weighted, log_domain):
    X, Y, a, b, theta = problem()
    a, b = (a, b) if weighted else (None, None)
    B = lambda z: to_b(z, backend)
    for objective in ("regularized", "transport"):
        kw = dict(eps=0.5, theta=theta, n_iter=300, log_domain=log_domain, objective=objective)
        vd, Pd = R.sliced_regularized_ot(X, Y, a, b, delta=0.0, return_plan=True, **kw)
        kw["theta"] = B(theta)
        vs, Ps = st.sparse_sliced_regularized_ot(B(X), B(Y), B(a), B(b), return_plan=True, **kw)
        vu = st.sparse_sliced_regularized_ot(B(X), B(Y), B(a), B(b), coalesce=False, **kw)
        assert isinstance(Ps, st.SlicedPlan)
        np.testing.assert_allclose(to_np(vs), vd, rtol=1e-11)
        np.testing.assert_allclose(to_np(vu), vd, rtol=1e-11)
        np.testing.assert_allclose(to_np(Ps.to_dense()), Pd, atol=1e-13)


def test_plan_is_a_coupling_on_the_sliced_support_and_small_eps():
    X, Y, a, b, theta = problem(1)
    ref = st.sliced_plan(X, Y, a, b, theta=theta).coalesce()
    assert len(ref.w) <= theta.shape[0] * (len(a) + len(b) - 1)
    val, P = st.sparse_sliced_regularized_ot(X, Y, a, b, eps=0.02, theta=theta, n_iter=20000, tol=1e-10,
                                             objective="transport", return_plan=True)
    D = P.to_dense()
    np.testing.assert_allclose(D.sum(1), a, atol=1e-9)
    np.testing.assert_allclose(D.sum(0), b, atol=1e-9)
    assert np.all(D[ref.to_dense() == 0] == 0) and np.isfinite(val)
    C = R.sqeuclidean_cost(X, Y)
    assert val <= (ref.to_dense() * C).sum() * (1 + 1e-9)
    ot = pytest.importorskip("ot")
    assert val >= ot.emd2(a, b, C) * (1 - 1e-9)


def test_sparse_solver_against_pot_and_log():
    ot = pytest.importorskip("ot")
    X, Y, a, b, theta = problem(2)
    ref = st.sliced_plan(X, Y, a, b, theta=theta)
    C = ((X[ref.i] - Y[ref.j]) ** 2).sum(1)
    eps = 0.7

    def solve(C, ref, eps, n_iter=2000, tol=1e-12):
        *_, values, log, issue = _sparse_sinkhorn(a, b, C, ref, eps, n_iter, tol, 10, True, True, True)
        return values, log, issue

    values, log, issue = solve(C, ref, eps)
    plan = dataclasses.replace(ref, w=values)
    assert issue is None
    dense_ref = ref.to_dense()
    with np.errstate(divide="ignore"):
        shifted = R.sqeuclidean_cost(X, Y) - eps * np.log(dense_ref)
    shifted[dense_ref == 0] = 1e6
    want = ot.sinkhorn(a, b, shifted, eps, numItermax=20000, stopThr=1e-13)
    np.testing.assert_allclose(plan.to_dense(), want, atol=1e-9)
    assert log["err"] < 1e-12 and log["history"][-1][0] == log["n_iter"]
    assert log["f"].shape == a.shape and log["g"].shape == b.shape
    with pytest.raises(ValueError):
        solve(C[:-1], ref, eps)
    with pytest.raises(TypeError):
        solve(C, dense_ref, eps)
    with pytest.warns(UserWarning, match="before converging"):
        st.sparse_sliced_regularized_ot(X, Y, a, b, eps=0.01, theta=theta, n_iter=2)


def test_pairwise_ground_cost():
    X, Y, a, b, theta = problem(3)
    kw = dict(eps=0.5, theta=theta, n_iter=200)
    v1 = st.sparse_sliced_regularized_ot(X, Y, a, b, ground_cost=st.lifted.Euclidean(1), **kw)
    dense = lambda X, Y: np.sqrt(R.sqeuclidean_cost(X, Y))
    np.testing.assert_allclose(v1, R.sliced_regularized_ot(X, Y, a, b, ground_cost=dense(X, Y), delta=0.0, **kw), rtol=1e-11)
    with pytest.raises(ValueError):
        st.sparse_sliced_regularized_ot(X, Y, eps=0.5, ground_cost="l1")


@needs_torch
def test_torch_gradient_matches_dense():
    X, Y, a, b, theta = problem(4)
    grads = []
    for fn, extra in ((st.sparse_sliced_regularized_ot, {}), (R.sliced_regularized_ot, dict(delta=0.0))):
        Xt = torch.tensor(X, requires_grad=True)
        fn(Xt, torch.tensor(Y), torch.tensor(a), torch.tensor(b), eps=0.5, theta=torch.tensor(theta), n_iter=60,
           warn=False, **extra).backward()
        grads.append(Xt.grad.numpy())
    np.testing.assert_allclose(grads[0], grads[1], rtol=1e-9, atol=1e-13)


@needs_jax
def test_jax_jit_and_grad():
    X, Y, a, b, theta = problem(5)
    f = lambda X: st.sparse_sliced_regularized_ot(X, jnp.asarray(Y), jnp.asarray(a), jnp.asarray(b), eps=0.5,
                                                  theta=jnp.asarray(theta), n_iter=100)
    want = st.sparse_sliced_regularized_ot(X, Y, a, b, eps=0.5, theta=theta, n_iter=100, warn=False)
    np.testing.assert_allclose(jax.jit(f)(jnp.asarray(X)), want, rtol=1e-11)
    assert np.all(np.isfinite(np.asarray(jax.jit(jax.grad(f))(jnp.asarray(X)))))


@pytest.mark.parametrize("solve", [st.sliced_regularized_ot, st.sparse_sliced_regularized_ot])
def test_ground_cost_as_name_function_or_matrix(solve):
    rng = np.random.default_rng(5)
    X, Y = rng.normal(size=(12, 2)), rng.normal(size=(9, 2)) + 1
    kw = dict(eps=0.5, n_projections=10, rng=0, n_iter=50, warn=False)
    want = solve(X, Y, **kw)
    for cost in (st.lifted.Euclidean(2), lambda x, y: ((x - y) ** 2).sum(-1), R.sqeuclidean_cost(X, Y)):
        np.testing.assert_allclose(solve(X, Y, ground_cost=cost, **kw), want, rtol=1e-11)
    with pytest.raises(ValueError, match="pairs"):
        solve(X, Y, ground_cost=lambda x, y: ((x[:, None] - y[None]) ** 2).sum(-1), **kw)
    with pytest.raises(ValueError, match="shape"):
        solve(X, Y, ground_cost=np.zeros((9, 12)), **kw)
