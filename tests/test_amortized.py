# SPDX-License-Identifier: MIT
"""Amortized OT from sliced potentials: exact entropic plans of POT, feasibility, the two fits, and the backends."""

import numpy as np
import pytest

import sliced_transport as st

EPS = 0.2


def _cloud(rng, n):
    centers = 1.2 * rng.normal(size=(3, 2))
    return centers[rng.integers(3, size=n)] + rng.normal(size=(n, 2)) * rng.uniform(0.2, 0.5)


def _pairs(count, seed=0):
    rng = np.random.default_rng(seed)
    return [(_cloud(rng, rng.integers(20, 40)), _cloud(rng, rng.integers(20, 40))) for _ in range(count)]


def _exact(X, Y, a=None, b=None):
    ot = pytest.importorskip("ot")
    a = np.full(len(X), 1 / len(X)) if a is None else a
    b = np.full(len(Y), 1 / len(Y)) if b is None else b
    return ot.sinkhorn(a, b, ot.dist(X, Y), EPS, method="sinkhorn_log", numItermax=20000, stopThr=1e-10)


@pytest.fixture(scope="module")
def models():
    train = _pairs(15)
    return {method: st.AmortizedOT(EPS, n_projections=30, rng=0).fit(train, method=method)
            for method in ("objective", "regression")}


@pytest.mark.parametrize("method", ["objective", "regression"])
def test_prediction_beats_the_start_at_zero_on_new_pairs(models, method):
    zero = st.AmortizedOT(EPS, n_projections=1, rng=0)
    zero.coef = np.zeros(1)
    error = {0: [], 1: [], "zero": []}
    for X, Y in _pairs(10, seed=1):
        P = _exact(X, Y)
        for n_iter in (0, 1):
            error[n_iter].append(np.abs(models[method].plan(X, Y, n_iter=n_iter) - P).sum())
        error["zero"].append(np.abs(zero.plan(X, Y) - P).sum())
    assert np.mean(error[1]) < np.mean(error[0]) < 0.7 * np.mean(error["zero"])


def test_iterations_reach_the_exact_plan_with_weights(models):
    rng = np.random.default_rng(3)
    X, Y = _pairs(1, seed=3)[0]
    a, b = rng.dirichlet(np.ones(len(X))), rng.dirichlet(np.ones(len(Y)))
    model = models["objective"]
    np.testing.assert_allclose(model.plan(X, Y, 2 * a, 2 * b, n_iter=3000), _exact(X, Y, a, b), atol=1e-7)


def test_marginals_and_cost(models):
    X, Y = _pairs(1, seed=4)[0]
    a = np.full(len(X), 1 / len(X))
    a[0] = 0
    a /= a.sum()
    model = models["regression"]
    P, raw = model.plan(X, Y, a), model.plan(X, Y, a, rounding=False)
    np.testing.assert_allclose(P.sum(1), a, atol=1e-12)
    np.testing.assert_allclose(P.sum(0), 1 / len(Y), atol=1e-12)
    np.testing.assert_allclose(raw.sum(0), 1 / len(Y), atol=1e-12)
    assert (P >= 0).all() and np.all(P[0] == 0)
    C = ((X[:, None] - Y[None]) ** 2).sum(-1)
    assert float(model.transport_cost(X, Y, a)) == pytest.approx((P * C).sum(), rel=1e-9)


def test_objective_fit_maximizes_the_dual():
    train = _pairs(4, seed=5)
    model = st.AmortizedOT(EPS, n_projections=6, rng=0, ridge=0.0).fit(train, tol=1e-13, max_iter=2000)
    problems = [model._problem(*pair) for pair in train]
    values, grads = zip(*(p.dual(model.coef) for p in problems))
    assert np.abs(np.mean(grads, 0)).max() < 1e-3
    rng = np.random.default_rng(0)
    w, step = rng.normal(size=6), 1e-5 * rng.normal(size=6)
    up, down = problems[0].dual(w + step)[0], problems[0].dual(w - step)[0]
    assert up - down == pytest.approx(2 * step @ problems[0].dual(w)[1], rel=1e-4)
    for _ in range(5):
        near = model.coef + 0.05 * rng.normal(size=6)
        assert np.mean([p.dual(near)[0] for p in problems]) <= np.mean(values) + 1e-9


def test_regression_recovers_a_potential_in_the_span():
    X, Y = _pairs(1, seed=6)[0]
    model = st.AmortizedOT(EPS, n_projections=60, rng=0, ridge=0.0).fit([(X, Y)], method="regression", tol=1e-10)
    f, _ = model.potentials(X, Y)
    exact, _ = model._problem(X, Y).solve(5000, 1e-10)
    assert np.abs(f - exact).max() < 1e-4


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_backends_agree(models, backend):
    lib = pytest.importorskip("torch" if backend == "torch" else "jax.numpy")
    make = lib.tensor if backend == "torch" else lib.asarray
    train = [tuple(make(Z) for Z in pair) for pair in _pairs(15)]
    model = st.AmortizedOT(EPS, n_projections=30, rng=0)
    model.theta = models["objective"].theta
    model.fit(train)
    X, Y = _pairs(1, seed=7)[0]
    P = model.plan(make(X), make(Y), n_iter=5)
    assert type(P) is type(make(X))
    np.testing.assert_allclose(np.asarray(P), models["objective"].plan(X, Y, n_iter=5), atol=2e-3)


def test_other_ground_cost_and_errors():
    train = _pairs(3)
    model = st.AmortizedOT(EPS, n_projections=10, cost=1.0,
                           ground_cost=st.Euclidean(1)).fit(train, max_iter=20)
    assert model.plan(*train[0]).shape == (len(train[0][0]), len(train[0][1]))
    with pytest.raises(ValueError, match="fit first"):
        st.AmortizedOT(EPS).plan(*train[0])
    with pytest.raises(ValueError, match="at least one"):
        st.AmortizedOT(EPS).fit([])
    with pytest.raises(ValueError, match="method"):
        st.AmortizedOT(EPS).fit(train, method="exact")
    with pytest.raises(ValueError, match="eps"):
        st.AmortizedOT(0.0)


def test_the_units_do_not_change_the_plans():
    rng = np.random.default_rng(0)
    pairs = [(rng.normal(size=(30, 2)), rng.normal(size=(25, 2)) + rng.normal(size=2)) for _ in range(5)]
    plans = []
    for s in (1.0, 255.0):
        model = st.AmortizedOT(0.5 * s**2, n_projections=20, rng=0).fit([(X * s, Y * s) for X, Y in pairs[:4]], tol=1e-12)
        plans.append(model.plan(*(z * s for z in pairs[4])))
    np.testing.assert_allclose(plans[1], plans[0], atol=1e-5)


def test_a_model_can_be_fitted_again_in_another_dimension():
    rng = np.random.default_rng(0)
    model = st.AmortizedOT(eps=0.5, n_projections=5, rng=0)
    for d in (2, 3):
        X, Y = rng.normal(size=(20, d)), rng.normal(size=(20, d)) + 1
        model.fit([(X, Y)])
        assert model.theta.shape == (5, d)
    with pytest.raises(ValueError, match="at least one pair"):
        model.fit([])
    assert model.theta.shape == (5, 3)


def test_regression_warns_when_sinkhorn_does_not_converge():
    rng = np.random.default_rng(0)
    pairs = [(rng.normal(size=(20, 2)), rng.normal(size=(20, 2)) + 1)]
    for max_iter in (0, 1):
        with pytest.warns(UserWarning, match="marginal error") as record:
            st.AmortizedOT(0.01, n_projections=5, rng=0).fit(pairs, method="regression", max_iter=max_iter)
        assert record[0].filename == __file__


def test_regression_reaches_the_precision_of_float32(recwarn):
    rng = np.random.default_rng(0)
    pairs = [(rng.normal(size=(50, 2)).astype(np.float32), rng.normal(size=(50, 2)).astype(np.float32)) for _ in range(4)]
    st.AmortizedOT(0.1, n_projections=5, rng=0).fit(pairs, method="regression", max_iter=300)
    assert not recwarn.list


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_far_points_of_weight_zero_do_not_loosen_the_tolerance(dtype):
    g = np.random.default_rng(0)
    X, Y = g.normal(size=(80, 3)).astype(dtype), g.normal(size=(60, 3)).astype(dtype)
    a, b = np.r_[np.zeros(40), np.full(40, 1 / 40)].astype(dtype), np.full(60, 1 / 60, dtype)
    far = X.copy()
    far[:40] = 1e6
    near, away = (st.AmortizedOT(0.5).fit([(Z, Y, a, b)], method="regression") for Z in (X, far))
    np.testing.assert_allclose(near.transport_cost(X, Y, a, b), away.transport_cost(X, Y, a, b), rtol=1e-5)
