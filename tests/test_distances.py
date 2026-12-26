# SPDX-License-Identifier: MIT
"""Named distances and the Sliced / Lifted workflow, against direct formulas and POT."""

import inspect

import numpy as np
import pytest
from _arrays import BACKENDS, torch
from _arrays import as_b as to_b

import sliced_transport as st

ot = pytest.importorskip("ot")


L = 25


def problem(weighted, seed=0):
    rng = np.random.default_rng(seed)
    n, m = (20, 14) if weighted else (18, 18)
    X, Y = rng.normal(size=(n, 3)), 1.3 * rng.normal(size=(m, 3)) + 0.4
    a, b = (rng.random(k) for k in (n, m)) if weighted else (np.ones(n), np.ones(m))
    theta = rng.normal(size=(L, 3))
    return X, Y, a / a.sum(), b / b.sum(), theta / np.linalg.norm(theta, axis=1, keepdims=True)


def slice_plans(X, Y, a, b, theta, p):
    """POT's 1D plans and their costs in the original space."""
    C = np.linalg.norm(X[:, None] - Y[None], axis=-1) ** p
    plans = [ot.emd_1d(X @ t, Y @ t, a, b, metric="minkowski", p=max(p, 1.0001)) for t in theta]
    return plans, np.array([np.sum(P * C) for P in plans]), C


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("p", [1, 2, 3])
def test_lifted_distances(backend, weighted, p):
    X, Y, a, b, theta = problem(weighted)
    plans, costs, C = slice_plans(X, Y, a, b, theta, p)
    args = [to_b(z, backend) for z in (X, Y, a, b)]
    kw = dict(p=p, theta=to_b(theta, backend))
    values = []
    for tau in (None, 5.0, 0.5, 0.0):
        f = (lambda **k: st.min_swgg(*args, **k)) if tau is None else (
            lambda tau=tau, **k: st.expected_sliced_transport(*args, tau=tau, **k))
        w = np.eye(L)[costs.argmin()] if tau is None else np.exp(-tau * (costs - costs.min()))
        w = w / w.sum()
        want = np.sum(w * costs) ** (1 / p)
        np.testing.assert_allclose(float(f(**kw)), want, rtol=1e-9)
        value, plan = f(return_plan=True, **kw)
        np.testing.assert_allclose(float(value), want, rtol=1e-9)
        P = np.asarray(plan.to_dense())
        np.testing.assert_allclose(P, sum(wl * Pl for wl, Pl in zip(w, plans)), atol=1e-12)
        np.testing.assert_allclose(P.sum(1), a, atol=1e-12)
        np.testing.assert_allclose(P.sum(0), b, atol=1e-12)
        values.append(want)
    exact = ot.emd2(a, b, C) ** (1 / p)
    assert exact <= values[0] + 1e-12 and np.all(np.diff(values) >= -1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("p", [1, 2])
def test_energy_based(backend, p):
    X, Y, a, b, theta = problem(True)
    costs = np.array([ot.wasserstein_1d(X @ t, Y @ t, a, b, p=p) for t in theta])
    args = [to_b(z, backend) for z in (X, Y, a, b)]
    kw = dict(p=p, theta=to_b(theta, backend))
    for temperature in (1.0, 0.2):
        w = np.exp(costs / temperature - costs.max() / temperature)
        got = st.energy_based_sliced_wasserstein(*args, temperature=temperature, **kw)
        np.testing.assert_allclose(float(got), np.sum(w / w.sum() * costs) ** (1 / p), rtol=1e-10)
        assert float(got) >= float(st.sliced_wasserstein(*args, **kw))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("p", [1, 2])
def test_spherical(backend, p):
    X, Y, a, b, _ = problem(True)
    X, a = X[:14], a[:14] / a[:14].sum()
    X, Y = (z / np.linalg.norm(z, axis=1, keepdims=True) for z in (X, Y))
    frames = np.linalg.qr(np.random.default_rng(1).normal(size=(L, 3, 2)))[0]
    want = ot.sliced_wasserstein_sphere(X, Y, a, b, projections=frames, n_projections=L, p=p)
    got = st.spherical_sliced_wasserstein(*(to_b(z, backend) for z in (X, Y, a, b)), p=p, theta=to_b(frames, backend))
    np.testing.assert_allclose(float(got), want, rtol=1e-5)


def test_workflow_classes():
    X, Y, a, b, theta = problem(True)
    same = np.testing.assert_allclose
    same(st.Sliced(st.Linear(), st.Mean())(X, Y, a, b, rng=0), st.sliced_wasserstein(X, Y, a, b, rng=0))
    same(st.Sliced(reduce="max", p=1, n_projections=7)(X, Y, rng=0),
         st.sliced_wasserstein(X, Y, p=1, reduce="max", n_projections=7, rng=0))
    same(st.Lifted(None, "min", "euclidean", n_projections=30)(X, Y, a, b, rng=0),
         st.min_swgg(X, Y, a, b, n_projections=30, rng=0))
    qmc = st.Sliced(sampler=st.GaussianQMC(), n_projections=16)
    same(qmc(X, Y), st.sliced_wasserstein(X, Y, sampler=st.GaussianQMC(), n_projections=16))
    P, cost = st.projections.Mahalanobis(np.diag([1.0, 2.0, 3.0])), st.lifted.MahalanobisDistance(
        np.diag([1.0, 2.0, 3.0]), 2)
    value, plan = st.Lifted(P, st.Softmin(0.5), cost)(X, Y, a, b, rng=0, return_plan=True)
    same(value, st.lifted_sliced_ot(X, Y, a, b, projection=P, reduce=st.Softmin(0.5), ground_cost=cost, rng=0)[0] ** 0.5)
    same(plan.to_dense().sum(1), a)
    assert "Linear" in repr(qmc) and "euclidean" in repr(st.Lifted(None, "min", "euclidean"))


def test_batches_and_gradient():
    X, Y, *_ = problem(False)
    batch = st.min_swgg(np.stack([X, 2 * X]), Y, rng=0)
    np.testing.assert_allclose(batch, [st.min_swgg(X, Y, rng=0), st.min_swgg(2 * X, Y, rng=0)])
    if torch is not None:
        x = torch.as_tensor(X).requires_grad_(True)
        (value, plan) = st.min_swgg(x, torch.as_tensor(Y), rng=0, return_plan=True)
        (g,) = torch.autograd.grad(value**2, x)
        move = 2 * (x.detach() * plan.to_dense().sum(1, keepdim=True) - plan.to_dense() @ torch.as_tensor(Y))
        torch.testing.assert_close(g, move)


def test_errors():
    X, Y, *_ = problem(False)
    with pytest.raises(TypeError, match=r"st\.Lifted"):
        st.min_swgg(X, Y, reduce="mean")
    with pytest.raises(TypeError, match=r"st\.Sliced"):
        st.energy_based_sliced_wasserstein(X, Y, projection=st.Linear())
    with pytest.raises(ValueError, match="tau"):
        st.expected_sliced_transport(X, Y, tau=-1.0)
    with pytest.raises(ValueError, match="return_plan"):
        st.min_swgg(X, Y, n_projections="auto", return_plan=True)
    with pytest.raises(ValueError, match="exponent"):
        st.Lifted(None, "min", st.Euclidean(1), p=2)
    with pytest.raises(ValueError, match="exponent"):
        st.Lifted(None, "min", st.BuresWasserstein(), p=1)
    with pytest.raises(ValueError, match="ground cost"):
        st.Lifted(None, "min", None)
    with pytest.raises(TypeError, match="reduce='max'"):
        st.max_sliced_wasserstein(X, Y, n_projections=50)


def test_every_distance_has_the_same_form():
    for name in st.distances.__all__:
        if name == "spherical_sliced_wasserstein_uniform":
            continue
        f = getattr(st, name)
        assert f is getattr(st.distances, name)
        assert list(inspect.signature(f).parameters)[:4] == ["X", "Y", "a", "b"], name
        assert "References" in f.__doc__, name


@pytest.mark.parametrize("weighted", [False, True])
def test_sliced_plans_against_pot(weighted):
    ot = pytest.importorskip("ot")
    if not hasattr(ot, "min_sliced_transport_plan"):
        pytest.skip("needs POT >= 0.9.7")
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(20, 3)), rng.normal(size=(15 if weighted else 20, 3)) + 1
    a, b = (rng.dirichlet(np.ones(len(z))) if weighted else None for z in (x, y))
    theta = st.SphereIID().sample(12, 3, rng=0, like=x)
    value, plan = st.expected_sliced_transport(x, y, a, b, theta=theta, return_plan=True)
    want_plan, want = ot.expected_sliced_plan(x, y, a, b, projections=theta.T)
    np.testing.assert_allclose(value**2, want, rtol=1e-10)
    np.testing.assert_allclose(plan.to_dense(), want_plan, atol=1e-12)
    plans = []
    for q in ot.sliced.sliced_plans(x, y, a, b, projections=theta.T)[0]:
        plans.append(np.zeros((len(x), len(y))))
        np.add.at(plans[-1], (np.asarray(q.rows), np.asarray(q.cols)), np.asarray(q.data))
    costs = np.array([(q * ot.dist(x, y)).sum() for q in plans])
    np.testing.assert_allclose(plan.costs, costs, rtol=1e-10)
    value, best = st.min_swgg(x, y, a, b, theta=theta, return_plan=True)
    np.testing.assert_allclose(value**2, costs.min(), rtol=1e-10)
    np.testing.assert_allclose(best.to_dense(), plans[costs.argmin()], atol=1e-12)
