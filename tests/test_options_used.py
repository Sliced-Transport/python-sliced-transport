# SPDX-License-Identifier: MIT
"""Options and weights reach the computation: each test fails if one of them is ignored."""

import numpy as np
import pytest

import sliced_transport as st


def two(seed=0, n=40, m=40):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 3)), rng.normal(size=(m, 3)) + 1, rng


@pytest.mark.parametrize("cost", [1, 2, 3])
@pytest.mark.parametrize("reduce", ["min", "softmax"])
def test_stream_plan_reduce_and_cost_without_ground_cost(reduce, cost):
    X, Y, rng = two(n=40, m=30)
    b = rng.dirichlet(np.ones(30))
    mu = st.SlicedStream(3, st.StoreAll(), n_projections=8, rng=0).update(X)
    P = st.stream_sliced_plan(mu, Y, X, None, None, 2 * b, cost=cost, reduce=reduce)
    Q = st.sliced_plan(X, Y, None, b, theta=mu.theta, cost=cost, reduce=reduce)
    np.testing.assert_allclose(P.costs, Q.costs, rtol=1e-10)
    np.testing.assert_allclose(P.slice_weights, Q.slice_weights, atol=1e-10)
    np.testing.assert_allclose(P.to_dense(), Q.to_dense(), atol=1e-10)


def test_stream_plan_costs_are_those_of_the_streams():
    X, Y, _ = two()
    mu = st.SlicedStream(3, st.StoreAll(), n_projections=8, rng=0)
    nu = mu.twin().update(Y)
    mu.update(X)
    P = st.stream_sliced_plan(mu, nu, X[:10], Y[:10])
    np.testing.assert_allclose(P.costs, st.sliced_cost_details(X, Y, theta=mu.theta).costs, rtol=1e-10)


def test_stream_plan_uses_the_weights_of_the_sketch():
    rng = np.random.default_rng(0)
    data, S = rng.normal(size=(20_000, 2)), rng.normal(size=(100, 2))
    kll = st.SlicedStream(2, st.KLL(50), n_projections=10, rng=0)
    full = st.SlicedStream(2, st.StoreAll(), theta=kll.theta)
    for part in np.array_split(np.sort(data, 0), 20):
        kll.update(part)
        full.update(part)
    p, q = (st.stream_sliced_plan(z, S, S).to_dense().sum(1) for z in (kll, full))
    assert np.abs(p - q).sum() < 0.1


def test_merge_keeps_the_exact_mean():
    X, Y, _ = two()
    mu = st.SlicedStream(3, rng=0)
    nu = mu.twin().update(Y[:7])
    mu.update(X).merge(nu)
    np.testing.assert_allclose(mu.mean[0], np.r_[X, Y[:7]].mean(0), rtol=1e-12)


def test_linear_circle_masses():
    rng = np.random.default_rng(0)
    u, v, a, b = rng.random(9), rng.random(7), rng.dirichlet(np.ones(9)), rng.dirichlet(np.ones(7))
    solver = st.LinearCircleSolver(2)
    np.testing.assert_allclose(solver.solve(u, v, 3 * a, 3 * b).cost, 3 * solver.solve(u, v, a, b).cost, rtol=1e-12)
    with pytest.raises(ValueError):
        solver.solve(u, v, a, 2 * b)
    plan = st.LinearCircleSolver(2, index_dtype="int32").solve(u, v, a, b, return_plan=True).plan
    assert plan.i.dtype == plan.j.dtype == np.int32


def test_circle_potentials_dtype():
    u, v = np.random.default_rng(0).random((2, 5)).astype(np.float32)
    assert {z.dtype for z in st.circle_potentials(u, v)} == {np.dtype(np.float32)}


@pytest.mark.parametrize("quantile", [None, st.TrimmedQuantile(0.1)])
def test_pairwise_weights_of_both_sides_and_normalization(quantile):
    X, Y, rng = two(n=20, m=30)
    a, b = rng.dirichlet(np.ones(20)), rng.dirichlet(np.ones(30))
    kw = dict(n_projections=6, rng=0, split_mean=False, quantile=quantile)
    want = st.sliced_wasserstein(X, Y, a, b, **kw)
    np.testing.assert_allclose(st.pairwise_sliced_wasserstein([X], [Y], [a], [b], **kw)[0, 0], want, rtol=1e-10)
    np.testing.assert_allclose(st.pairwise_sliced_wasserstein([X], [Y], [3 * a], [2 * b], **kw)[0, 0], want, rtol=1e-10)


@pytest.mark.parametrize("angle", [1e-3, 1e-2])
def test_stereographic_close_to_the_pole(angle):
    x = np.array([[np.sin(angle), 0, -np.cos(angle)]])
    np.testing.assert_allclose(st.projections.Stereographic([0, 0, 1])(x, np.array([[1.0, 0, 0]])), angle / np.pi)


def test_vertical_cloud_weights():
    X, Y, rng = two()
    w = rng.integers(0, 4, 40)
    kw = dict(bandwidth=1.0, rng=0, n_features=64)
    want = st.vertical_sliced_wasserstein([X, Y], [np.repeat(X + 2, w, axis=0)], **kw)
    np.testing.assert_allclose(st.vertical_sliced_wasserstein([X, Y], [X + 2], b=[w], **kw), want)
    np.testing.assert_allclose(st.vertical_sliced_wasserstein([X + 2], [X, Y], a=[w], **kw), want)


def test_workflow_cost_per_call_and_with_the_plan():
    X, Y, _ = two()
    kw = dict(n_projections=5, rng=0)
    np.testing.assert_allclose(st.Sliced(n_projections=5)(X, Y, rng=0, cost=1.5), st.sliced_cost(X, Y, cost=1.5, **kw))
    L = st.Lifted(st.Linear(), st.Min(), lambda x, y: abs(x - y).sum(-1), cost=1, n_projections=5)
    value, plan = L(X, Y, rng=0, return_plan=True)
    np.testing.assert_allclose(value, (plan.to_dense() * np.abs(X[:, None] - Y[None]).sum(-1)).sum())


def test_kernel_formula():
    X, Y, _ = two()
    D = st.pairwise_sliced_wasserstein([X, Y], n_projections=6, rng=0)
    K = st.sliced_wasserstein_kernel([X, Y], gamma=0.3, n_projections=6, rng=0)
    np.testing.assert_allclose(K, np.exp(-0.3 * D ** 2))


def test_options_of_the_call_win():
    X, Y, _ = two()
    got = st.Sliced(n_projections=5)(X, Y, rng=0, n_projections=9)
    np.testing.assert_allclose(got, st.sliced_wasserstein(X, Y, n_projections=9, rng=0))
