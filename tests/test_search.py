# SPDX-License-Identifier: MIT
"""Search of the cheapest lifted slice: descent, consistency of the plan, gradients, errors."""

import numpy as np
import pytest
from _arrays import BACKENDS, convert, jax, torch

import sliced_transport as st


def clouds(seed=0, n=25, m=20, d=6):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)), rng.normal(size=(m, d)) * 1.5 + 0.5, rng.dirichlet(np.ones(n)), \
        rng.dirichlet(np.ones(m))


SMALL = dict(n_projections=10, n_steps=15, rng=0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("weighted", [False, True])
def test_descent_and_plan(backend, p, weighted):
    X, Y, a, b = clouds()
    a, b = (a, b) if weighted else (None, None)
    res = st.optimize_lifted_slice(*convert(backend, X, Y, a, b), cost=p, **SMALL)
    value, history = float(res.value), res.history
    assert history.shape == (17,) and np.all(np.diff(history) <= 0)
    assert history[0] == res.initial_value
    np.testing.assert_allclose(value, history[-1], rtol=1e-12)
    assert value < res.initial_value
    np.testing.assert_allclose(np.sum(np.asarray(res.theta) ** 2, 1), [1.0], rtol=1e-12)
    P, M = np.asarray(res.plan.to_dense()), np.linalg.norm(X[:, None] - Y, axis=-1) ** p
    np.testing.assert_allclose(np.sum(P * M), value, rtol=1e-10)
    np.testing.assert_allclose(P.sum(1), np.full(25, 1 / 25) if a is None else a, atol=1e-12)
    np.testing.assert_allclose(P.sum(0), np.full(20, 1 / 20) if b is None else b, atol=1e-12)


def test_points_without_weight_are_ignored():
    X, Y, a, b = clouds(1)
    theta = st.SphereIID().sample(10, 6, rng=0, like=X)
    want = st.optimize_lifted_slice(X, Y, a, b, theta=theta, n_steps=10, rng=0)
    far = np.full((1, 6), 1e3)
    got = st.optimize_lifted_slice(np.r_[far, X], np.r_[Y, -far], np.r_[0, a], np.r_[b, 0], theta=theta, n_steps=10,
                                   rng=0)
    np.testing.assert_allclose(got.history, want.history, rtol=1e-9)


def test_given_slices_and_no_steps():
    X, Y, _, _ = clouds(2)
    theta = st.SphereIID().sample(30, 6, rng=0, like=X)
    res = st.optimize_lifted_slice(X, Y, theta=theta, n_steps=0)
    costs = st.sliced_cost_details(X, Y, theta=theta, ground_cost="euclidean").costs
    np.testing.assert_allclose([res.value, res.initial_value], np.min(costs), rtol=1e-12)
    np.testing.assert_allclose(res.theta[0], theta[np.argmin(costs)], rtol=1e-12)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("p", [1, 2])
def test_min_swgg_with_steps_is_not_worse(seed, p):
    X, Y, a, b = clouds(seed)
    theta = st.SphereIID().sample(10, 6, rng=seed, like=X)
    start = st.min_swgg(X, Y, a, b, p=p, theta=theta)
    value, plan = st.min_swgg(X, Y, a, b, p=p, theta=theta, n_steps=15, rng=seed, return_plan=True)
    assert value < start
    M = np.linalg.norm(X[:, None] - Y, axis=-1) ** p
    np.testing.assert_allclose(np.sum(plan.to_dense() * M) ** (1 / p), value, rtol=1e-10)
    assert st.min_swgg(X, Y, p=p, n_projections=10, rng=seed, n_steps=5) <= st.min_swgg(X, Y, p=p, n_projections=10,
                                                                                       rng=seed) * (1 + 1e-12)


def test_other_projections():
    X, Y, _, _ = clouds(3, d=3)
    res = st.optimize_lifted_slice(X, Y, projection=st.projections.Circular(1.0), **SMALL)
    assert res.value <= res.initial_value


@pytest.mark.parametrize("name", ["GaussianMix", "GaussianSMix", "GaussianBusemann", "GaussianBusemann1D"])
def test_gaussian_projections(name):
    d = 1 if name == "GaussianBusemann1D" else 2
    means = np.random.default_rng(0).normal(size=(2, 8, d))
    covs = np.broadcast_to(np.eye(d), (8, d, d)) * np.arange(1, 9)[:, None, None]
    A, B = (st.encode_gaussians(m, c) for m, c in zip(means, (covs, covs[::-1])))
    res = st.optimize_lifted_slice(A, B, projection=getattr(st.projections, name)(), ground_cost=st.BuresWasserstein(),
                                   **SMALL)
    assert res.value <= res.initial_value


def test_a_projection_without_feasible_parameters_is_rejected():
    X, Y, _, _ = clouds(4)
    with pytest.raises(ValueError, match="'normalize' and 'unconstrained'.*Mahalanobis"):
        st.optimize_lifted_slice(X, Y, projection=st.projections.Mahalanobis(np.eye(6)), **SMALL)


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_the_gradient_holds_the_plan_fixed(backend):
    X, Y = clouds(5)[:2]
    Xb, Yb = convert(backend, X, Y)
    P = np.asarray(st.optimize_lifted_slice(Xb, Yb, **SMALL).plan.to_dense())

    def loss(Z):
        return st.optimize_lifted_slice(Z, Yb, **SMALL).value

    if backend == "torch":
        Xb.requires_grad_()
        grad = torch.autograd.grad(loss(Xb), Xb)[0]
    else:
        grad = jax.grad(loss)(Xb)
    np.testing.assert_allclose(np.asarray(grad), 2 * (P.sum(1)[:, None] * X - P @ Y), atol=1e-10)


def test_errors():
    X, Y, _, _ = clouds(6)
    for kw in ({"n_steps": -1}, {"n_samples": 0}, {"noise": 0}, {"lr": -1}):
        with pytest.raises(ValueError, match=next(iter(kw))):
            st.optimize_lifted_slice(X, Y, **kw)


def test_jit_is_refused():
    jax = pytest.importorskip("jax")
    X, Y = convert("jax", *clouds(7)[:2])
    with pytest.raises(ValueError, match="concrete"):
        jax.jit(lambda X: st.optimize_lifted_slice(X, Y, **SMALL).value)(X)


def test_lists_are_accepted_and_history_has_the_start_and_the_end():
    X, Y = [[0.0, 1], [1, 2], [3, 1]], [[0.0, 2], [1, 5], [3, 3]]
    assert st.optimize_lifted_slice(X, Y, n_steps=2, rng=0).history.shape == (4,)


def test_the_norm_of_the_given_directions_does_not_matter():
    X, Y, _, _ = clouds(8)
    theta = np.random.default_rng(8).normal(size=(4, X.shape[1]))
    theta /= np.linalg.norm(theta, axis=1, keepdims=True)
    one, two = (st.optimize_lifted_slice(X, Y, theta=scale * theta, n_steps=20, rng=0) for scale in (1.0, 100.0))
    assert one.value < one.initial_value
    np.testing.assert_allclose(two.value, one.value, rtol=1e-10)
