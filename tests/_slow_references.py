# SPDX-License-Identifier: MIT
"""Slow one-dimensional transport from the definitions, with loops, linear programs and SciPy, to check the solvers."""

import math

import numpy as np
from scipy.optimize import linprog, minimize


def _sums(n, m):
    """The matrix that gives the row sums and the column sums of a plan (n, m), stored as a vector."""
    return np.concatenate([np.kron(np.eye(n), np.ones(m)), np.kron(np.ones(n), np.eye(m))])


def balanced(C, a, b):
    """An optimal plan for the costs C (n, m), by linear programming."""
    out = linprog(C.ravel(), A_eq=_sums(*C.shape)[:-1], b_eq=np.concatenate([a, b])[:-1], method="highs")
    assert out.status == 0
    return out.x.reshape(C.shape)


def monotone(u, v, a, b):
    """The plan that matches the points in increasing order."""
    P, rows, cols = np.zeros((len(u), len(v))), list(np.argsort(u)), list(np.argsort(v))
    left, right = np.array(a, float), np.array(b, float)
    while rows and cols:
        i, j = rows[0], cols[0]
        w = min(left[i], right[j])
        P[i, j] += w
        left[i], right[j] = left[i] - w, right[j] - w
        if left[i] <= 1e-14:
            rows.pop(0)
        if right[j] <= 1e-14:
            cols.pop(0)
    return P


def trimmed(x, w, delta):
    """The part of each weight at the levels [delta, 1 - delta], rescaled to the same mass."""
    out, total, before = np.zeros(len(x)), sum(w), 0.0
    for i in np.argsort(x):
        low, high = before / total, (before + w[i]) / total
        out[i] = max(0.0, min(high, 1 - delta) - max(low, delta)) / (1 - 2 * delta) * total
        before += w[i]
    return out


def partial(C, n_matched=None, penalty=None):
    """The plan and the price of the unmatched mass, for points of mass 1 / max(n, m)."""
    n, m = C.shape
    unit = 1 / max(n, m)
    if penalty is None:
        kw = dict(A_eq=np.ones((1, n * m)), b_eq=[n_matched * unit])
        out = linprog(C.ravel(), A_ub=_sums(n, m), b_ub=np.full(n + m, unit), method="highs", **kw)
    else:
        out = linprog(C.ravel() - 2 * penalty, A_ub=_sums(n, m), b_ub=np.full(n + m, unit), method="highs")
    assert out.status == 0
    return out.x.reshape(n, m), 0.0 if penalty is None else penalty * ((n + m) * unit - 2 * out.x.sum())


def kl(A, a):
    """The Kullback-Leibler divergence of positive weights."""
    return sum((x * math.log(x / y) if x > 0 else 0.0) - x + y for x, y in zip(A, a))


def unbalanced(C, a, b, rho):
    """The new weights (A, B) of unbalanced OT, by maximizing the dual over f_i + g_j <= C_ij."""
    n, limits = len(a), _sums(*C.shape).T

    def loss(z):
        f, g = z[:n], z[n:]
        value = rho[0] * a @ np.expm1(-f / rho[0]) + rho[1] * b @ np.expm1(-g / rho[1])
        return value, -np.concatenate([a * np.exp(-f / rho[0]), b * np.exp(-g / rho[1])])

    out = minimize(loss, np.zeros(sum(C.shape)), jac=True, method="SLSQP", options=dict(maxiter=800, ftol=1e-15),
                   constraints=[dict(type="ineq", fun=lambda z: C.ravel() - limits @ z, jac=lambda z: -limits)])
    return a * np.exp(-out.x[:n] / rho[0]), b * np.exp(-out.x[n:] / rho[1])


def shares(reduce, costs, k=2, temperature=0.5):
    """The weight of each projection for the name of a reducer."""
    order, w = np.argsort(costs), np.zeros(len(costs))
    if reduce in ("softmax", "softmin"):
        w = np.exp((costs - costs.mean()) / temperature * (1 if reduce == "softmax" else -1))
        return w / w.sum()
    w[{"mean": order, "min": order[:1], "max": order[-1:], "smallest": order[:k]}[reduce]] = 1
    return w / w.sum()
