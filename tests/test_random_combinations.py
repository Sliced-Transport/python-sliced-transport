# SPDX-License-Identifier: MIT
"""Random combinations of projection, solver, cost, reducer, weights and chunks against slow calculations."""

import math

import numpy as np
import pytest
from _slow_references import balanced, kl, monotone, partial, shares, trimmed, unbalanced

import sliced_transport as st

A = np.array([[2.0, 0.5, 0.0], [0.5, 1.0, 0.2], [0.0, 0.2, 0.7]])
PROJECTIONS = {
    "linear": (st.Linear(), lambda x, t: x @ t, "euclidean", lambda x, y: math.dist(x, y)),
    "circular": (st.projections.Circular(2.0), lambda x, t: math.dist(x, 2 * t), "euclidean", lambda x, y: math.dist(x, y)),
    "mahalanobis": (st.projections.Mahalanobis(A), lambda x, t: x @ A @ t, lambda p: st.lifted.MahalanobisDistance(A, p),
                    lambda x, y: math.sqrt((x - y) @ A @ (x - y))),
    "poincare": (st.projections.Poincare(), lambda x, t: math.log(math.dist(t, x) ** 2 / (1 - x @ x)),
                 lambda p: st.lifted.PoincareDistance(p),
                 lambda x, y: math.acosh(1 + 2 * math.dist(x, y) ** 2 / ((1 - x @ x) * (1 - y @ y)))),
    "stereographic": (st.projections.Stereographic(), lambda x, t: math.acos(-x @ t[:, 1]) / math.pi * (x @ t[:, 0])
                      / math.sqrt(1 - (x @ t[:, 1]) ** 2), "sphere_geodesic", lambda x, y: math.acos(x @ y)),
    "circle": (st.SphereToCircle(), lambda x, t: math.atan2(x @ t[:, 1], x @ t[:, 0]) / (2 * math.pi) % 1,
               "sphere_geodesic", lambda x, y: math.acos(x @ y)),
}
REDUCERS = {"mean": st.Mean(), "min": st.Min(), "max": st.Max(), "smallest": st.SmallestK(2),
            "softmax": st.Softmax(0.5), "softmin": st.Softmin(0.5)}


def _points(name, n, rng):
    X = rng.normal(size=(n, 3)) + 0.5 * rng.normal(size=3)
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    return X / norm if name in ("stereographic", "circle") else X / (1 + norm) if name == "poincare" else X


@pytest.mark.filterwarnings("ignore:unbalanced OT stopped")
@pytest.mark.parametrize("seed", range(60))
def test_values_and_plans(seed):
    rng = np.random.default_rng([3, seed])
    name, reduce, p = rng.choice(list(PROJECTIONS)), rng.choice(list(REDUCERS)), float(rng.choice([1.5, 2, 3]))
    projection, coordinate, ground, distance = PROJECTIONS[name]
    kind = "balanced" if name == "circle" else rng.choice(["balanced", "trimmed", "matched", "penalty", "unbalanced"])
    X, Y = _points(name, rng.integers(2, 7), rng), _points(name, rng.integers(2, 7), rng)
    a, b = rng.random(len(X)) + 0.05, rng.random(len(Y)) + 0.05
    a, b = 0.7 * a / a.sum(), (1.2 if kind == "unbalanced" else 0.7) * b / b.sum()
    L, rho = 4, (0.5, 2.0)
    theta = projection.default_sampler().sample(L, 3, rng=int(seed), like=X)
    k = int(rng.integers(1, min(len(X), len(Y)) + 1))
    options = {"balanced": dict(cost=p), "trimmed": dict(cost=p, quantile=st.TrimmedQuantile(0.2)),
               "matched": dict(solver=st.PartialLineSolver(n_matched=k, cost=p), cost=p),
               "penalty": dict(solver=st.PartialLineSolver(penalty=0.3, cost=p), cost=p),
               "unbalanced": dict(solver=st.UnbalancedLineSolver(rho, p, rtol=1e-9, max_iter=2000), cost=p)}[kind]
    weights = () if kind in ("matched", "penalty") else (a, b)

    plans, prices, costs = [], [], []
    for t in theta:
        u, v = (np.array([coordinate(x, t) for x in Z]) for Z in (X, Y))
        gap = np.abs(np.subtract.outer(u, v))
        C, price = (np.minimum(gap, 1 - gap) if name == "circle" else gap) ** p, 0.0
        if kind == "balanced":
            P = balanced(C, a, b)
        elif kind == "trimmed":
            P = monotone(u, v, trimmed(u, a, 0.2), trimmed(v, b, 0.2))
        elif kind == "unbalanced":
            P = monotone(u, v, *unbalanced(C, a, b, rho))
            price = rho[0] * kl(P.sum(1), a) + rho[1] * kl(P.sum(0), b)
        else:
            P, price = partial(C, **({"n_matched": k} if kind == "matched" else {"penalty": 0.3}))
        plans.append(P)
        prices.append(price)
        costs.append((P * C).sum() + price)

    tol = dict(rtol=1e-4, atol=1e-4) if kind == "unbalanced" else dict(rtol=1e-7, atol=1e-9)
    kw = dict(options, projection=projection, theta=theta, reduce=REDUCERS[reduce],
              chunk_size=[None, 1, 3][rng.integers(3)])
    w = shares(reduce, np.array(costs))
    np.testing.assert_allclose(st.sliced_cost(X, Y, *weights, **kw, split_mean="auto"), w @ costs, **tol)
    np.testing.assert_allclose(st.sliced_plan(X, Y, *weights, **kw).to_dense(), np.tensordot(w, plans, 1), **tol)

    D = np.array([[distance(x, y) ** p for y in Y] for x in X])
    w = shares(reduce, np.array([(P * D).sum() + price for P, price in zip(plans, prices)]))
    P = np.tensordot(w, plans, 1)
    price = rho[0] * kl(P.sum(1), a) + rho[1] * kl(P.sum(0), b) if kind == "unbalanced" else w @ prices
    value, plan = st.lifted_sliced_ot(X, Y, *weights, ground_cost=ground(p) if callable(ground) else ground, **kw)
    np.testing.assert_allclose(plan.to_dense(), P, **tol)
    np.testing.assert_allclose(value, (P * D).sum() + price, **tol)
