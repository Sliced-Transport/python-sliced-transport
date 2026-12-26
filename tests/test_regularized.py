# SPDX-License-Identifier: MIT
"""Sliced-regularized OT (sliced_transport.regularized).

Ground truth: the SROT reference implementation (``_srot_reference.py``, a
verbatim copy of ``lib/sinkhorn_methods.py`` of https://github.com/khainb/SROT)
and POT (``ot.sinkhorn``, ``ot.bregman.sinkhorn_log``, ``ot.emd2``).
"""

import importlib.util
from pathlib import Path

import numpy as np
import ot
import pytest

import sliced_transport as st
from sliced_transport import regularized as reg
from sliced_transport import (
    sliced_reference_plan,
    sliced_regularized_ot,
    sqeuclidean_cost,
)

torch = pytest.importorskip("torch")
import _srot_reference as R
from _arrays import jax, jnp, needs_cuda, needs_jax
from _arrays import to_np as np_

HAS_CUDA = torch.cuda.is_available()
BACKENDS = ["numpy", "torch_cpu"] + (["torch_cuda"] if HAS_CUDA else []) + (["jax"] if jax else [])
NOT_CONVERGED = "Sinkhorn stopped before converging"
pytestmark = pytest.mark.filterwarnings(f"ignore:.*{NOT_CONVERGED}:UserWarning")


def sr_sinkhorn(a, b, C, pi_ref, eps, *, n_iter=1000, tol=None, check_every=10, log_domain=True, return_log=False,
                warn=True):
    """The internal Sinkhorn solver of ``sliced_regularized_ot`` for a given cost matrix and reference."""
    nx, a, b, C, pi_ref = reg._prepare_sinkhorn(a, b, C, pi_ref, eps, n_iter, check_every)
    plan, log, issue = reg._sinkhorn(nx, a, b, C, pi_ref, eps, n_iter, tol, check_every, log_domain, return_log, warn)
    if issue is not None:
        reg._warn_not_converged("sr_sinkhorn", [issue])
    return (plan, log) if return_log else plan


def to_b(x, backend):
    if x is None:
        return None
    x = np.asarray(x, dtype=np.float64)
    if backend.startswith("torch"):
        return torch.as_tensor(x, device="cuda" if backend == "torch_cuda" else "cpu")
    if backend == "jax":
        return jnp.asarray(x)
    return x


def clouds(seed, n=30, m=25, d=3, weighted=True, shift=1.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    Y = rng.normal(size=(m, d)) + shift
    if not weighted:
        return X, Y, np.ones(n) / n, np.ones(m) / m
    a, b = rng.random(n) + 0.1, rng.random(m) + 0.1
    return X, Y, a / a.sum(), b / b.sum()


def ref_theta(rng, L, d):
    """Directions drawn exactly as ``build_sot_plan`` draws them from ``rng``."""
    th = rng.standard_normal((L, d))
    return th / np.maximum(np.linalg.norm(th, axis=1, keepdims=True), 1e-300)


def marginal_error(P, a, b):
    return max(np.abs(P.sum(1) - a).max(), np.abs(P.sum(0) - b).max())


def reference_with_floor(floor):
    """The reference module with its torch-autograd kernel floor 1e-12 replaced by ``floor``."""
    path = Path(__file__).with_name("_srot_reference.py")
    src = path.read_text().replace("clamp_min(1e-12)", f"clamp_min({floor!r})")
    spec = importlib.util.spec_from_loader("_srot_reference_floor", loader=None)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(src, str(path), "exec"), mod.__dict__)
    return mod


@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("delta", [1e-8, 0.0, 0.3])
def test_reference_plan_matches_build_sot_plan(weighted, delta):
    X, Y, a, b = clouds(0, weighted=weighted)
    ref = R.build_sot_plan(X, Y, a, b, L=40, delta=delta, rng=np.random.default_rng(5))
    theta = ref_theta(np.random.default_rng(5), 40, 3)
    ours = sliced_reference_plan(X, Y, a if weighted else None, b if weighted else None, theta=theta, delta=delta)
    np.testing.assert_allclose(ours, ref, rtol=0, atol=1e-12)


@pytest.mark.parametrize("temperature", [0.05, 1.0, 10.0])
def test_reference_plan_matches_build_sot_plan_softmax(temperature):
    X, Y, a, b = clouds(1)
    ref = R.build_sot_plan_softmax(X, Y, a, b, L=40, temperature=temperature, rng=np.random.default_rng(2))
    theta = ref_theta(np.random.default_rng(2), 40, 3)
    ours = sliced_reference_plan(X, Y, a, b, theta=theta, reduce="softmin", temperature=temperature)
    np.testing.assert_allclose(ours, ref, rtol=0, atol=1e-12)


def test_reference_plan_is_coupling_without_gradient():
    X, Y, a, b = clouds(2)
    P = sliced_reference_plan(X, Y, a, b, n_projections=20, rng=0, delta=0.1)
    np.testing.assert_allclose(P.sum(1), a, atol=1e-14)
    np.testing.assert_allclose(P.sum(0), b, atol=1e-14)
    assert (P >= 0.1 * np.outer(a, b) - 1e-18).all()
    Xt = torch.tensor(X, requires_grad=True)
    Pt = sliced_reference_plan(Xt, torch.tensor(Y), n_projections=20, rng=0)
    assert not Pt.requires_grad


@pytest.mark.parametrize("eps", [1.0, 0.1, 0.01, 1e-3])
def test_plain_sr_sinkhorn_matches_sinkhorn_sot(eps):
    X, Y, a, b = clouds(3)
    pi_ref = R.build_sot_plan(X, Y, a, b, L=30)
    C = R.build_cost(X, Y)
    ref = R.sinkhorn_sot(a, b, C, pi_ref, eps, max_iter=200, tol=0.0, log_freq=200)[-1][2]
    ours = sr_sinkhorn(a, b, C, pi_ref, eps, n_iter=200, log_domain=False)
    np.testing.assert_allclose(ours, ref, rtol=0, atol=1e-10)


@pytest.mark.parametrize("eps", [1.0, 0.3, 0.1])
def test_log_domain_sr_sinkhorn_matches_sinkhorn_sot(eps):
    X, Y, a, b = clouds(4, shift=0.3)
    pi_ref = R.build_sot_plan(X, Y, a, b, L=30, delta=1e-3)
    C = R.build_cost(X, Y)
    assert (pi_ref * np.exp(-C / eps)).min() > 1e-250
    ref = R.sinkhorn_sot(a, b, C, pi_ref, eps, max_iter=300, tol=0.0, log_freq=300)[-1][2]
    ours = sr_sinkhorn(a, b, C, pi_ref, eps, n_iter=300)
    np.testing.assert_allclose(ours, ref, rtol=0, atol=1e-10)


@pytest.mark.parametrize("log_domain", [True, False])
def test_early_stopping_matches_reference_iteration_count(log_domain):
    X, Y, a, b = clouds(5)
    pi_ref = R.build_sot_plan(X, Y, a, b, L=30)
    C = R.build_cost(X, Y)
    log = R.sinkhorn_sot(a, b, C, pi_ref, 0.5, max_iter=2000, tol=1e-9, log_freq=1)
    it_ref, _, P_ref = log[-1]
    P, info = sr_sinkhorn(a, b, C, pi_ref, 0.5, n_iter=2000, tol=1e-9, check_every=1, log_domain=log_domain,
                          return_log=True)
    assert info["n_iter"] == it_ref < 2000
    assert info["history"][-1] == (it_ref, pytest.approx(float(info["err"]), abs=1e-15))
    np.testing.assert_allclose(P, P_ref, rtol=0, atol=1e-10)
    _, info = sr_sinkhorn(a, b, C, pi_ref, 0.5, n_iter=2000, tol=1e-9, check_every=7, return_log=True)
    assert info["n_iter"] == 7 * -(-it_ref // 7)


@pytest.mark.parametrize("use_softmax", [False, True])
@pytest.mark.parametrize("weighted", [True, False])
def test_value_matches_sr_ot_functional(use_softmax, weighted):
    X, Y, a, b = clouds(6, weighted=weighted)
    eps, L = 0.2, 100
    cost, pi, pi_sot, C = R.sr_ot_functional(X, Y, a, b, eps, L=L, max_iter=500, tol=1e-9,
                                             use_softmax=use_softmax, rng=np.random.default_rng(9))
    theta = ref_theta(np.random.default_rng(9), L, 3)
    kw = dict(eps=eps, theta=theta, reduce="softmin" if use_softmax else "mean", n_iter=500, return_plan=True)
    val, plan = sliced_regularized_ot(X, Y, a, b, objective="transport", ground_cost=R.build_cost(X, Y), **kw)
    np.testing.assert_allclose(plan, pi, rtol=0, atol=1e-12)
    np.testing.assert_allclose(val, cost, rtol=1e-10, atol=1e-8)
    full = sliced_regularized_ot(X, Y, a, b, ground_cost=R.build_cost(X, Y), **{**kw, "return_plan": False})
    np.testing.assert_allclose(full, cost + eps * R.kl_divergence(pi, pi_sot), rtol=1e-10, atol=1e-8)
    val2 = sliced_regularized_ot(X, Y, a, b, objective="transport", **{**kw, "return_plan": False})
    np.testing.assert_allclose(val2, cost, rtol=1e-10, atol=1e-8)


def test_kl_matches_reference():
    rng = np.random.default_rng(7)
    P, Q = rng.random((6, 5)), rng.random((6, 5)) + 0.01
    P[0, 0] = 0.0
    nx = st.backends.get_backend(P)
    np.testing.assert_allclose(reg._kl(nx, P, Q), R.kl_divergence(P, Q), rtol=1e-13)


@pytest.mark.parametrize("eps", [1.0, 0.1])
@pytest.mark.parametrize("log_domain", [True, False])
def test_independent_reference_is_pot_sinkhorn(eps, log_domain):
    X, Y, a, b = clouds(11, n=20, m=15)
    C = sqeuclidean_cost(X, Y)
    P = sr_sinkhorn(a, b, C, np.outer(a, b), eps, n_iter=20000, tol=1e-13, log_domain=log_domain)
    ref = ot.sinkhorn(a, b, C, eps, numItermax=20000, stopThr=1e-14)
    np.testing.assert_allclose(P, ref, rtol=0, atol=1e-8)


@pytest.mark.parametrize("eps", [1.0, 0.1, 0.01, 1e-3])
def test_general_reference_is_shifted_cost_pot_sinkhorn_log(eps):
    X, Y, a, b = clouds(12, n=20, m=15)
    C = sqeuclidean_cost(X, Y)
    pi_ref = sliced_reference_plan(X, Y, a, b, n_projections=20, rng=3, delta=1e-4)
    P = sr_sinkhorn(a, b, C, pi_ref, eps, n_iter=50000, tol=1e-13)
    ref = ot.bregman.sinkhorn_log(a, b, C - eps * np.log(pi_ref), eps, numItermax=50000, stopThr=1e-12)
    assert marginal_error(P, a, b) < 1e-12
    np.testing.assert_allclose(P, ref, rtol=0, atol=1e-8)


def test_small_eps_approaches_exact_ot_and_beats_sliced_plan():
    X, Y, a, b = clouds(13, n=15, m=12, d=2)
    C = sqeuclidean_cost(X, Y)
    exact = ot.emd2(a, b, C)
    pi_ref = sliced_reference_plan(X, Y, a, b, n_projections=30, rng=1)
    sliced = float((pi_ref * C).sum())
    vals = []
    for eps in (1.0, 0.1, 0.01, 1e-3):
        P = sr_sinkhorn(a, b, C, pi_ref, eps, n_iter=200000, tol=1e-12, check_every=50)
        vals.append(float((P * C).sum()))
        assert vals[-1] <= sliced + 1e-10
        assert vals[-1] >= exact - 1e-10
    assert vals == sorted(vals, reverse=True)
    assert vals[-1] - exact < 0.1 * (sliced - exact)
    assert abs(vals[-1] - exact) < 1e-2 * exact


@pytest.mark.parametrize("eps", [2.0, 0.5, 0.2])
def test_log_and_plain_agree_and_marginals(eps):
    X, Y, a, b = clouds(14)
    C = sqeuclidean_cost(X, Y)
    pi_ref = sliced_reference_plan(X, Y, a, b, n_projections=20, rng=0)
    P1, l1 = sr_sinkhorn(a, b, C, pi_ref, eps, n_iter=3000, return_log=True)
    P2, l2 = sr_sinkhorn(a, b, C, pi_ref, eps, n_iter=3000, log_domain=False, return_log=True)
    np.testing.assert_allclose(P1, P2, rtol=0, atol=1e-13)
    np.testing.assert_allclose(P1.sum(1), a, atol=1e-12)
    np.testing.assert_allclose(P1.sum(0), b, atol=1e-14)
    assert l1["err"] < 1e-12 and l1["n_iter"] == 3000 and l1["history"] is None
    np.testing.assert_allclose(np.exp((l1["f"][:, None] + l1["g"][None, :] - C) / eps) * pi_ref, P1, atol=1e-14)
    np.testing.assert_allclose(l1["f"], l2["f"], atol=1e-10)


def test_log_domain_works_where_plain_underflows():
    X, Y, a, b = clouds(15, n=20, m=15)
    C = sqeuclidean_cost(X, Y)
    pi_ref = sliced_reference_plan(X, Y, a, b, n_projections=20, rng=0)
    eps = 1e-3
    assert (np.exp(-C / eps) == 0).mean() > 0.5
    P = sr_sinkhorn(a, b, C, pi_ref, eps, n_iter=100000, tol=1e-12)
    assert np.isfinite(P).all() and marginal_error(P, a, b) < 1e-12
    ref = ot.bregman.sinkhorn_log(a, b, C - eps * np.log(pi_ref), eps, numItermax=100000, stopThr=1e-12)
    np.testing.assert_allclose(P, ref, atol=1e-8)
    Pp = sr_sinkhorn(a, b, C, pi_ref, eps, n_iter=2000, log_domain=False)
    assert np.abs(Pp - P).sum() > 1e-3


@pytest.mark.parametrize("log_domain", [True, False])
def test_zero_reference_entries_without_delta(log_domain):
    X, Y, a, b = clouds(16, n=12, m=12, weighted=False)
    pi_ref = sliced_reference_plan(X, Y, n_projections=3, rng=0, delta=0.0)
    assert (pi_ref == 0).mean() > 0.5
    C = sqeuclidean_cost(X, Y)
    P = sr_sinkhorn(a, b, C, pi_ref, 1.0, n_iter=50000, tol=1e-12, log_domain=log_domain)
    assert np.isfinite(P).all() and marginal_error(P, a, b) < 1e-10
    if log_domain:
        assert (P[pi_ref == 0] == 0).all()
    else:
        assert P[pi_ref == 0].max() < 1e-200
    Xt = torch.tensor(X, requires_grad=True)
    v = sliced_regularized_ot(Xt, torch.tensor(Y), eps=1.0, n_projections=3, rng=0, delta=0.0, n_iter=200,
                              log_domain=log_domain)
    g, = torch.autograd.grad(v, Xt)
    assert torch.isfinite(v) and torch.isfinite(g).all()


def test_zero_weights_forward():
    X, Y, a, b = clouds(17, n=10, m=8)
    a[3] = 0.0
    a /= a.sum()
    C = sqeuclidean_cost(X, Y)
    pi_ref = sliced_reference_plan(X, Y, a, b, n_projections=10, rng=0)
    P = sr_sinkhorn(a, b, C, pi_ref, 0.1, n_iter=20000, tol=1e-13)
    assert np.isfinite(P).all() and (P[3] == 0).all() and marginal_error(P, a, b) < 1e-12


def test_regularized_value_is_objective_and_transport_value_is_cost():
    X, Y, a, b = clouds(18)
    eps = 0.3
    val, P = sliced_regularized_ot(X, Y, a, b, eps=eps, n_projections=20, rng=0, n_iter=2000, return_plan=True)
    tr = sliced_regularized_ot(X, Y, a, b, eps=eps, n_projections=20, rng=0, n_iter=2000, objective="transport")
    pi_ref = sliced_reference_plan(X, Y, a, b, n_projections=20, rng=0)
    C = sqeuclidean_cost(X, Y)
    np.testing.assert_allclose(tr, (P * C).sum(), rtol=1e-14)
    np.testing.assert_allclose(val, tr + eps * R.kl_divergence(P, pi_ref), rtol=1e-12)
    _, log = sr_sinkhorn(a, b, C, pi_ref, eps, n_iter=2000, return_log=True)
    np.testing.assert_allclose(val, log["f"] @ a + log["g"] @ b, rtol=1e-10)


def test_sqeuclidean_cost_accuracy(monkeypatch):
    rng = np.random.default_rng(20)
    X = 1e4 + rng.normal(size=(30, 5))
    Y = X[:20] + 1e-6 * rng.normal(size=(20, 5))
    C = sqeuclidean_cost(X, Y)
    exact = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
    np.testing.assert_allclose(C, exact, rtol=1e-14)
    assert (np.abs(np.diagonal(C) - np.diagonal(exact)) / np.diagonal(exact)).max() < 1e-12
    assert np.abs(ot.dist(X, Y) - exact)[np.arange(20), np.arange(20)].max() > 1e-8
    np.testing.assert_array_equal(np.diagonal(sqeuclidean_cost(X, X)), 0.0)
    monkeypatch.setattr(reg, "_BLOCK_ELEMS", 1000)
    np.testing.assert_allclose(sqeuclidean_cost(X, Y), exact, rtol=1e-14)


def test_errors():
    X, Y, a, b = clouds(21, n=5, m=4)
    C = sqeuclidean_cost(X, Y)
    with pytest.raises(ValueError, match="eps"):
        sr_sinkhorn(a, b, C, np.outer(a, b), 0.0)
    with pytest.raises(ValueError, match="pi_ref"):
        sr_sinkhorn(a, b, C, np.outer(a, a), 1.0)
    with pytest.raises(ValueError, match="delta"):
        sliced_reference_plan(X, Y, delta=1.0, rng=0)
    with pytest.raises(ValueError, match="temperature"):
        sliced_reference_plan(X, Y, reduce="softmin", temperature=0.0, rng=0)
    with pytest.raises(ValueError, match="objective"):
        sliced_regularized_ot(X, Y, eps=1.0, objective="dual", rng=0)
    with pytest.raises(ValueError, match="ground_cost"):
        sliced_regularized_ot(X, Y, eps=1.0, ground_cost="euclidean", rng=0)
    with pytest.raises(ValueError, match="shapes"):
        sliced_regularized_ot(X, Y[:, :2], eps=1.0, rng=0)


def test_torch_gradcheck_value():
    X, Y, a, b = clouds(22, n=5, m=4, d=2)
    Yt, at, bt = (torch.tensor(z) for z in (Y, a, b))
    theta = torch.tensor(ref_theta(np.random.default_rng(0), 10, 2))
    for log_domain in (True, False):
        def value(Z):
            return sliced_regularized_ot(Z, Yt, at, bt, eps=0.5, theta=theta, n_iter=30, log_domain=log_domain)

        Xt = torch.tensor(X, requires_grad=True)
        assert torch.autograd.gradcheck(value, (Xt,))


def test_gradient_matches_reference_torch_autograd():
    rng = np.random.default_rng(23)
    X, Y = rng.normal(size=(12, 2)), rng.normal(size=(10, 2)) + 1.0
    a, b = np.full(12, 1 / 12), np.full(10, 1 / 10)
    theta = torch.tensor(ref_theta(np.random.default_rng(0), 80, 2))

    def reference(module, delta):
        def fn(Xt, Yt, eps):
            pi_ref = module.build_sot_plan(Xt.detach().numpy(), Yt.detach().numpy(), a, b, L=80, delta=delta,
                                           rng=np.random.default_rng(0))
            C = torch.cdist(Xt, Yt, p=2) ** 2
            pi = module._sinkhorn_sot_torch_plan(torch.tensor(a), torch.tensor(b), C, torch.tensor(pi_ref), eps=eps,
                                                 max_iter=100, tol=0.0)
            return torch.sum(pi * C)
        return fn

    def ours(log_domain, delta):
        return lambda Xt, Yt, eps: sliced_regularized_ot(Xt, Yt, eps=eps, theta=theta, delta=delta,
                                                         objective="transport", n_iter=100, log_domain=log_domain)

    def grads(fn, X, Y, eps):
        Xt, Yt = torch.tensor(X, requires_grad=True), torch.tensor(Y, requires_grad=True)
        v = fn(Xt, Yt, eps)
        return (v.item(),) + tuple(g.numpy() for g in torch.autograd.grad(v, (Xt, Yt)))

    low = reference_with_floor(1e-300)
    for module, eps, delta, scale in [(R, 0.5, 0.05, 0.5), (R, 0.1, 1e-3, 0.2), (low, 1.0, 1e-8, 1), (low, 0.1, 1e-8, 1)]:
        want = grads(reference(module, delta), X * scale, Y * scale, eps)
        for log_domain in (True, False):
            for r, g in zip(want, grads(ours(log_domain, delta), X * scale, Y * scale, eps)):
                np.testing.assert_allclose(g, r, rtol=0, atol=1e-8)


@needs_jax
def test_jax_grad_matches_torch():
    X, Y, a, b = clouds(24, n=8, m=6, d=2)
    theta = ref_theta(np.random.default_rng(0), 15, 2)
    kw = dict(eps=0.3, n_iter=50)
    Xt = torch.tensor(X, requires_grad=True)
    args = (Y, a, b)
    gt, = torch.autograd.grad(sliced_regularized_ot(Xt, *map(torch.tensor, args), theta=torch.tensor(theta), **kw), Xt)

    def value(Z):
        return sliced_regularized_ot(Z, *map(jnp.asarray, args), theta=jnp.asarray(theta), **kw)

    gj = jax.grad(value)(jnp.asarray(X))
    gj_jit = jax.jit(jax.grad(value))(jnp.asarray(X))
    np.testing.assert_allclose(np.asarray(gj), gt.numpy(), rtol=0, atol=1e-10)
    np.testing.assert_allclose(np.asarray(gj_jit), gt.numpy(), rtol=0, atol=1e-10)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("log_domain", [True, False])
def test_cross_backend_agreement(backend, log_domain):
    X, Y, a, b = clouds(25, n=20, m=15)
    theta = ref_theta(np.random.default_rng(1), 25, 3)
    eps = 0.2
    pi_ref = sliced_reference_plan(X, Y, a, b, theta=theta)
    C = sqeuclidean_cost(X, Y)
    P = sr_sinkhorn(a, b, C, pi_ref, eps, n_iter=300, log_domain=log_domain)
    kw = dict(eps=eps, theta=to_b(theta, backend), n_iter=300, log_domain=log_domain)
    Xb, Yb, ab, bb = (to_b(z, backend) for z in (X, Y, a, b))
    pi_b = sliced_reference_plan(Xb, Yb, ab, bb, theta=to_b(theta, backend))
    np.testing.assert_allclose(np_(pi_b), pi_ref, rtol=0, atol=1e-14)
    np.testing.assert_allclose(np_(sqeuclidean_cost(Xb, Yb)), C, rtol=1e-15, atol=1e-14)
    Pb, log = sr_sinkhorn(ab, bb, to_b(C, backend), to_b(pi_ref, backend), eps, n_iter=300, log_domain=log_domain,
                          return_log=True)
    np.testing.assert_allclose(np_(Pb), P, rtol=0, atol=1e-10)
    if backend.startswith("torch"):
        assert Pb.device.type == ("cuda" if backend == "torch_cuda" else "cpu") and Pb.dtype == torch.float64
    v, Pv = sliced_regularized_ot(Xb, Yb, ab, bb, return_plan=True, **kw)
    np.testing.assert_allclose(np_(Pv), P, rtol=0, atol=1e-10)
    np.testing.assert_allclose(np_(v), sliced_regularized_ot(X, Y, a, b, **{**kw, "theta": theta}), atol=1e-10)
    s = sliced_reference_plan(Xb, Yb, ab, bb, theta=to_b(theta, backend), reduce="softmin", temperature=0.5)
    np.testing.assert_allclose(np_(s), sliced_reference_plan(X, Y, a, b, theta=theta, reduce="softmin",
                                                             temperature=0.5), atol=1e-14)
    _, lb = sr_sinkhorn(ab, bb, to_b(C, backend), to_b(pi_ref, backend), eps, n_iter=5000, tol=1e-10,
                        log_domain=log_domain, return_log=True)
    _, ln = sr_sinkhorn(a, b, C, pi_ref, eps, n_iter=5000, tol=1e-10, log_domain=log_domain, return_log=True)
    assert lb["n_iter"] == ln["n_iter"] < 5000


@needs_cuda
def test_torch_cuda_gradients():
    X, Y, a, b = clouds(26, n=10, m=8, d=2)
    theta = ref_theta(np.random.default_rng(0), 15, 2)
    out = []
    for dev in ("cpu", "cuda"):
        Xt = torch.tensor(X, device=dev, requires_grad=True)
        v = sliced_regularized_ot(Xt, torch.tensor(Y, device=dev), eps=0.3, theta=torch.tensor(theta, device=dev),
                                   n_iter=50)
        g, = torch.autograd.grad(v, Xt)
        assert g.device.type == dev
        out.append(g.cpu().numpy())
    np.testing.assert_allclose(out[1], out[0], atol=1e-10)


@needs_jax
def test_jax_jit_fixed_iterations_and_tol_error():
    X, Y, a, b = clouds(27, n=12, m=10)
    C = sqeuclidean_cost(X, Y)
    pi_ref = sliced_reference_plan(X, Y, a, b, n_projections=10, rng=0)
    P = sr_sinkhorn(a, b, C, pi_ref, 0.1, n_iter=200)
    f = jax.jit(lambda a, b, C, R, eps: sr_sinkhorn(a, b, C, R, eps, n_iter=200))
    args = [jnp.asarray(z) for z in (a, b, C, pi_ref)]
    np.testing.assert_allclose(f(*args, 0.1), P, atol=1e-12)
    np.testing.assert_allclose(f(*args, 0.2), sr_sinkhorn(a, b, C, pi_ref, 0.2, n_iter=200), atol=1e-12)
    g = jax.jit(lambda X, Y, key: sliced_regularized_ot(X, Y, eps=0.1, n_projections=10, rng=key, n_iter=100))
    v = g(jnp.asarray(X), jnp.asarray(Y), jax.random.key(0))
    assert np.isfinite(float(v))
    Ys = jnp.stack([jnp.asarray(Y), jnp.asarray(Y) + 1.0])
    vs = jax.vmap(lambda Yb: sliced_regularized_ot(jnp.asarray(X), Yb, eps=0.1, n_projections=10,
                                                   rng=jax.random.key(0), n_iter=100))(Ys)
    np.testing.assert_allclose(vs[0], v, rtol=1e-12)
    with pytest.raises(ValueError, match="tol"):
        jax.jit(lambda C: sr_sinkhorn(None, None, C, pi_ref, 0.1, tol=1e-6))(jnp.asarray(C))


def _not_converged(record):
    return [w for w in record if issubclass(w.category, UserWarning) and NOT_CONVERGED in str(w.message)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_sr_sinkhorn_warns_when_not_converged(backend):
    import warnings

    X, Y, a, b = clouds(40, n=15, m=12)
    C = sqeuclidean_cost(X, Y)
    pi_ref = sliced_reference_plan(X, Y, a, b, n_projections=10, rng=0)
    args = [to_b(z, backend) for z in (a, b, C, pi_ref)]
    eager_check = backend != "jax"
    cases = [(dict(n_iter=20, tol=1e-9), True), (dict(n_iter=3000, tol=1e-9), False),
             (dict(n_iter=20, tol=1e-9, warn=False), False),
             (dict(n_iter=5), eager_check), (dict(n_iter=3000), False), (dict(n_iter=5, warn=False), False)]
    for kw, expected in cases:
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            sr_sinkhorn(*args, 0.5, **kw)
        assert len(_not_converged(record)) == int(expected), (kw, [str(w.message) for w in record])
    with pytest.warns(UserWarning, match=r"marginal error .* >= tol=1e-09 after n_iter=20"):
        sr_sinkhorn(*args, 0.5, n_iter=20, tol=1e-9)


@needs_jax
def test_no_convergence_check_inside_jax_transformations():
    import warnings

    X, Y, a, b = clouds(41, n=12, m=10)
    C = sqeuclidean_cost(X, Y)
    pi_ref = sliced_reference_plan(X, Y, a, b, n_projections=10, rng=0)
    args = [jnp.asarray(z) for z in (a, b, C, pi_ref)]
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        jax.jit(lambda a, b, C, R: sr_sinkhorn(a, b, C, R, 0.1, n_iter=3))(*args)
        jax.grad(lambda X: sliced_regularized_ot(X, jnp.asarray(Y), eps=0.1, n_projections=5,
                                                 rng=jax.random.key(0), n_iter=3))(jnp.asarray(X))
    assert not _not_converged(record)


def test_sliced_functions_warn_once():
    import warnings

    X, Y, a, b = clouds(42, n=15, m=12)
    for f, kw in [(f, kw) for f in (sliced_regularized_ot, st.sparse_sliced_regularized_ot)
                  for kw in ({}, dict(tol=1e-12))]:
        for backend in ["numpy", "torch_cpu"]:
            Xb, Yb = to_b(X, backend), to_b(Y, backend)
            with warnings.catch_warnings(record=True) as record:
                warnings.simplefilter("always")
                f(Xb, Yb, eps=0.05, n_projections=10, rng=0, n_iter=10, **kw)
            msgs = _not_converged(record)
            assert len(msgs) == 1, (f.__name__, kw, backend)
            assert str(msgs[0].message).startswith(f.__name__)
            with warnings.catch_warnings(record=True) as record:
                warnings.simplefilter("always")
                f(Xb, Yb, eps=0.05, n_projections=10, rng=0, n_iter=10, warn=False, **kw)
                f(Xb, Yb, eps=5.0, n_projections=10, rng=0, n_iter=2000, **kw)
            assert not _not_converged(record)


@pytest.mark.parametrize("distance", [st.sliced_regularized_ot, st.sparse_sliced_regularized_ot])
def test_scaling_gradient_with_a_small_kernel(distance):
    """The entries of the kernel are about 1e-22: their squares are 0 in float32."""
    torch = pytest.importorskip("torch")
    x = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    grads = []
    for log_domain in (True, False):
        z = x.clone().requires_grad_()
        value = distance(z, x + 5, eps=1.0, rng=0, log_domain=log_domain)
        (value[0] if isinstance(value, tuple) else value).backward()
        grads.append(z.grad)
    torch.testing.assert_close(grads[1], grads[0], rtol=1e-3, atol=1e-3)
