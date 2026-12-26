# SPDX-License-Identifier: MIT
r"""Unbalanced optimal transport on the line with Kullback-Leibler penalties.

The problem is

    min_{A, B} OT_h(A, B) + rho_1 KL(A | a) + rho_2 KL(B | b),   KL(A | a) = sum_i A_i log(A_i / a_i) - A_i + a_i,

over measures A and B on the points of the clouds. Its dual maximizes

    D(f, g) = rho_1 sum_i a_i (1 - exp(-f_i / rho_1)) + rho_2 sum_j b_j (1 - exp(-g_j / rho_2))

over f_i + g_j <= h(x_i - y_j), and A = a exp(-f / rho_1), B = b exp(-g / rho_2) at the optimum.

Algorithm (Séjourné, Vialard, Peyré 2022, with a corrective step). For the current (f, g), shift them by the
constant that gives A and B the same mass, solve the ordinary 1D problem between A and B, and add its
potentials to a list. Then maximize D over the mixtures of the potentials in the list, a concave problem with a
few variables, solved by Newton steps, and drop the unused ones. The difference between the primal and dual
values bounds the error, and is the stopping rule.

The iterations run in float64 with NumPy. The value is then computed on the arrays of the user, with the
factors exp(-f / rho) held fixed.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from .._options import user_line
from ..backends import get_backend
from ..costs import Power, as_convex_cost
from ._common import (
    Plan1D,
    Solve1DResult,
    _cast_like,
    _check_host,
    _check_objective,
    _host,
    _host_sorted,
    _prepare_inputs,
    _uniform,
)
from .line import solve_line

__all__ = ["UnbalancedLineSolver"]


def _as_penalties(reg_m):
    """``(rho_1, rho_2)`` from one number or a pair."""
    pair = tuple(reg_m) if isinstance(reg_m, (tuple, list)) or np.ndim(reg_m) == 1 else (reg_m, reg_m)
    try:
        pair = tuple(float(rho) for rho in pair)
    except (TypeError, ValueError):
        pair = ()
    if len(pair) != 2 or not all(rho > 0 for rho in pair):
        raise ValueError(f"reg_m must be a positive number or a pair of them, got {reg_m!r}")
    if pair == (np.inf, np.inf):
        raise ValueError("two infinite penalties give the ordinary problem; use sliced_cost, lifted_sliced_ot or "
                         "LineSolver")
    return pair


def _equal_levels(ca, cb):
    """The levels (rows, n) and (rows, m), where levels that differ only by rounding become equal."""
    z = np.concatenate([ca, cb], 1)
    order = np.argsort(z, 1, kind="stable")
    s = np.take_along_axis(z, order, 1)
    new = np.diff(s, axis=1, prepend=-1.0) > 8 * np.finfo(s.dtype).eps
    first = np.maximum.accumulate(np.where(new, np.arange(s.shape[1]), 0), 1)
    np.put_along_axis(z, order, np.take_along_axis(s, first, 1), 1)
    return z[:, :ca.shape[1]], z[:, ca.shape[1]:]


def _potentials(x, y, A, B, h, exact_ties=False):
    """Optimal dual potentials of the 1D problems between sorted rows (x, A) and (y, B) of equal masses.

    They follow the path of matched pairs from the first points to the last ones. When both points end at the same
    level, x moves first. Points without mass are on the path too, so the potentials are feasible there.
    f is 0 at the point of x at half the mass and is summed from there in both directions, so that a point far away does
    not make all the others large. At a common level there are several solutions: with ``exact_ties`` the choice does
    not depend on the rounding of the weights.
    """
    ca, cb = np.cumsum(A, 1), np.cumsum(B, 1)
    ca, cb = ca / ca[:, -1:], cb / cb[:, -1:]
    if exact_ties:
        ca, cb = _equal_levels(ca, cb)
    below_x, below_y = get_backend(ca).merge_ranks(ca, cb)
    y_of_x = np.take_along_axis(y, np.minimum(below_x, y.shape[1] - 1), 1)
    f = np.zeros_like(x)
    step = h(x[:, 1:] - y_of_x[:, :-1]) - h(x[:, :-1] - y_of_x[:, :-1])
    up = np.arange(x.shape[1] - 1) >= np.argmax(ca >= 0.5, 1)[:, None]
    f[:, 1:] = np.cumsum(np.where(up, step, 0.0), 1)
    f[:, :-1] -= np.cumsum(np.where(up, 0.0, step)[:, ::-1], 1)[:, ::-1]
    leave = np.minimum(below_y, x.shape[1] - 1)
    i = np.concatenate([np.zeros_like(leave[:, :1]), leave[:, :-1]], 1)
    closer = np.abs(np.take_along_axis(f, leave, 1)) < np.abs(np.take_along_axis(f, i, 1))
    i = np.where(closer, leave, i)
    return f, h(np.take_along_axis(x, i, 1) - y) - np.take_along_axis(f, i, 1)


class LinePotentials:
    """Dual potentials of the 1D problems between fixed points, rows u (L, n) and v (L, m), for changing weights."""

    def __init__(self, u, v, h, exact_ties=False):
        (self.u, self.iu), (self.v, self.iv) = _host_sorted(u), _host_sorted(v)
        self.exact_ties = exact_ties
        self.h = lambda z: np.asarray(h(z))

    def __call__(self, rows, A, B):
        """Potentials of the problems ``rows`` between the weights A and B, given in the order of the points."""
        iu, iv = self.iu[rows], self.iv[rows]
        fs, gs = _potentials(self.u[rows], self.v[rows], np.take_along_axis(A, iu, 1), np.take_along_axis(B, iv, 1),
                             self.h, self.exact_ties)
        f, g = np.empty_like(fs), np.empty_like(gs)
        np.put_along_axis(f, iu, fs, 1)
        np.put_along_axis(g, iv, gs, 1)
        return f, g


def _log_mass(w, z):
    z = np.where(w > 0, z, -np.inf)
    top = z.max(1, keepdims=True)
    return np.log(np.sum(w * np.exp(z - top), 1, keepdims=True)) + top


@dataclass
class _Dual:
    """Potentials after the best shift, the measures A and B they give, and the dual value."""

    f: np.ndarray
    g: np.ndarray
    A: np.ndarray
    B: np.ndarray
    value: np.ndarray

    @classmethod
    def at(cls, f, g, a, b, s, t):
        """``s = 1 / rho_1`` and ``t = 1 / rho_2`` (0 for an infinite penalty)."""
        shift = (_log_mass(a, -s * f) - _log_mass(b, -t * g)) / (s + t)
        f, g = f + shift, g - shift
        with np.errstate(over="ignore", invalid="ignore"):
            A, B = (np.where(w > 0, w * np.exp(-r * z), 0.0) for w, z, r in ((a, f, s), (b, g, t)))
            value = sum(np.sum(np.where(w > 0, w * z if r == 0 else w * -np.expm1(-r * z) / r, 0.0), 1)
                        for w, z, r in ((a, f, s), (b, g, t)))
        return cls(f, g, A, B, value)

    def copy_rows(self, rows, new, chosen):
        for name in ("f", "g", "A", "B", "value"):
            getattr(self, name)[rows] = getattr(new, name)[chosen]


def _simplex_qp(w, grad, H):
    """Rows v on the simplex maximizing ``grad (v - w) - (v - w) H (v - w) / 2``, by active sets."""
    L, K = w.shape
    H = H + (1e-12 * np.trace(H, axis1=1, axis2=2) / K + 1e-300)[:, None, None] * np.eye(K)
    v, free = w.copy(), w > 0
    todo = np.arange(L)
    for _ in range(6 * K):
        F = free[todo]
        M = np.zeros((len(todo), K + 1, K + 1))
        scale = np.max(np.diagonal(H[todo], axis1=1, axis2=2), 1)
        M[:, :K, :K] = np.where(F[:, :, None] & F[:, None], H[todo] / scale[:, None, None], 0.0)
        M[:, range(K), range(K)] += ~F
        M[:, :K, K] = M[:, K, :K] = F
        slope = grad[todo] - np.einsum("lij,lj->li", H[todo], v[todo] - w[todo])
        rhs = np.concatenate([np.where(F, slope, 0.0) / scale[:, None], np.zeros((len(todo), 1))], 1)
        sol = np.linalg.solve(M, rhs[..., None])[..., 0]
        d, level = sol[:, :K], sol[:, K] * scale
        with np.errstate(divide="ignore", invalid="ignore"):
            room = np.where(F & (d < 0), -v[todo] / d, np.inf)
        step = np.minimum(1.0, room.min(1))
        v[todo] = np.maximum(v[todo] + step[:, None] * d, 0.0)
        hit = step < 1.0
        k = room.argmin(1)
        v[todo[hit], k[hit]] = 0.0
        free[todo[hit], k[hit]] = False
        slope = grad[todo] - np.einsum("lij,lj->li", H[todo], v[todo] - w[todo])
        excess = np.where(F, -np.inf, slope - level[:, None])
        k = excess.argmax(1)
        enter = ~hit & (excess.max(1) > 1e-13 * np.maximum(np.abs(grad[todo]).max(1), np.abs(level)))
        free[todo[enter], k[enter]] = True
        todo = todo[hit | enter]
        if not len(todo):
            break
    return v / v.sum(1, keepdims=True)


def _maximize_mixture(F, G, w, now, a, b, s, t, newton_steps=8):
    """Newton steps for the dual value over the mixtures ``w`` of the potentials F (L, K, n), G (L, K, m)."""
    for _ in range(newton_steps):
        grad = np.einsum("lkn,ln->lk", F, now.A) + np.einsum("lkm,lm->lk", G, now.B)
        FA, GB = F * (s * now.A)[:, None], G * (t * now.B)[:, None]
        u = FA.sum(2) - GB.sum(2)
        H = FA @ F.transpose(0, 2, 1) + GB @ G.transpose(0, 2, 1)
        ridge = 1e-14 * np.trace(H, axis1=1, axis2=2) / H.shape[1]
        H -= u[:, :, None] * u[:, None] / (s * now.A.sum(1) + t * now.B.sum(1))[:, None, None]
        H += ridge[:, None, None] * np.eye(H.shape[1])
        d = _simplex_qp(w, grad, H) - w
        slope = np.sum(grad * d, 1)
        rows = np.nonzero(slope > 1e-15 * np.abs(now.value))[0]
        step = np.ones(len(w))
        for _ in range(30):
            if not len(rows):
                break
            v = w[rows] + step[rows, None] * d[rows]
            new = _Dual.at(np.einsum("lk,lkn->ln", v, F[rows]), np.einsum("lk,lkm->lm", v, G[rows]),
                           a[rows], b[rows], s, t)
            ok = new.value >= now.value[rows] + 1e-4 * step[rows] * slope[rows]
            now.copy_rows(rows[ok], new, ok)
            w[rows[ok]] = v[ok]
            rows = rows[~ok]
            step[rows] /= 2
        if np.all(slope <= 1e-12 * np.abs(now.value)):
            break
    return w


def _kl(P, w, r):
    """``KL(P | w) / r`` row by row; 0 for an infinite penalty (r = 0)."""
    if r == 0:
        return 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        log = np.where(P > 0, np.log(P / w), 0.0)
    return np.sum(P * log - P + w, 1) / r


@np.errstate(under="ignore")
def solve_dual(oracle, a, b, penalties, rtol, max_iter):
    """Potentials (f, g) of L independent problems with weights a (L, n) and b (L, m).

    ``oracle(rows, A, B)`` gives potentials of the ordinary transport problems between A and B. Returns
    ``(f, g, relative gaps)``.
    """
    if not rtol >= 0:
        raise ValueError(f"rtol must be a nonnegative number, got {rtol}")
    s, t = (0.0 if np.isinf(rho) else 1.0 / rho for rho in penalties)
    L, (n, m) = len(a), (a.shape[1], b.shape[1])
    f_out, g_out, gaps = np.zeros((L, n)), np.zeros((L, m)), np.zeros(L)
    best = np.full(L, np.inf)
    rows = np.arange(L)
    F, G, w = np.zeros((L, 1, n)), np.zeros((L, 1, m)), np.ones((L, 1))
    now = _Dual.at(F[:, 0], G[:, 0], a, b, s, t)
    for it in range(max_iter + 1):
        f, g = oracle(rows, now.A, now.B)
        primal = np.sum(now.A * f, 1) + np.sum(now.B * g, 1) + _kl(now.A, a[rows], s) + _kl(now.B, b[rows], t)
        better = primal <= best[rows] + 1e-12 * np.abs(primal)
        kept = rows[better]
        best[kept], f_out[kept], g_out[kept] = primal[better], now.f[better], now.g[better]
        left = now.A > 1e-14 * now.A.sum(1, keepdims=True)
        scale, primal = np.max(np.abs(f) * left, 1), best[rows]
        gap = (primal - now.value) / np.maximum(np.abs(primal), 1e-300)
        gap = np.where(primal <= 1e-14 * (a[rows].sum(1) + b[rows].sum(1)) * scale, 0.0, gap)
        gaps[rows] = gap
        go = gap > rtol
        if it == max_iter or not go.any():
            break
        rows, F, G, w, f, g = rows[go], F[go], G[go], w[go], f[go], g[go]
        now = _Dual(now.f[go], now.g[go], now.A[go], now.B[go], now.value[go])
        if np.any(w.min(1) > 0):
            L = len(rows)
            F, G, w = (np.concatenate([z, np.zeros((L, 1) + z.shape[2:])], 1) for z in (F, G, w))
        place = w.argmin(1)
        row = np.arange(len(rows))
        F[row, place], G[row, place] = f, g
        w = _maximize_mixture(F, G, w, now, a[rows], b[rows], s, t)
        w[w < 1e-14] = 0.0
    if gaps.max() > rtol:
        warnings.warn(f"unbalanced OT stopped after {max_iter} iterations with a relative duality gap of "
                      f"{gaps.max():.1e} (rtol = {rtol:.0e}); increase max_iter for a smaller error. If the gap "
                      "stays near 1, rescale the points, remove those extremely far from the others, or increase reg_m",
                      stacklevel=user_line())
    if gaps.min() < -max(rtol, 1e-6):
        warnings.warn("unbalanced OT lost precision, probably because some points are extremely far from the others; "
                      "remove them, or use a larger reg_m", stacklevel=user_line())
    return f_out, g_out, gaps


def host_weights(nx, w, shape, name):
    """Weights as float64 numpy rows; uniform ones sum to 1."""
    w = np.full(shape[-1], 1.0 / shape[-1]) if w is None else _host(nx, w)
    if not (np.isfinite(w).all() and (w >= 0).all() and (w.sum(-1) > 0).all()):
        raise ValueError(f"the weights {name} must be nonnegative, with a positive sum")
    return np.array(np.broadcast_to(w, shape)).reshape(-1, shape[-1])


def reweighted(nx, w, f, rho, like):
    """``(A, rho KL(A | w))`` for A = w exp(-f / rho).

    A is held fixed, and the derivative of the second value in w is that of the optimal cost,
    rho (1 - exp(-f / rho)), or f for an infinite penalty.
    """
    n = f.shape[-1]
    w = _uniform(nx, n, like) if w is None else w
    fixed = nx.stop_gradient(w)
    s = 0.0 if np.isinf(rho) else 1.0 / rho
    log = np.where(_host(nx, w) > 0, -s * f, np.minimum(-s * f, 50.0))
    log, ratio, slope = (_cast_like(nx, z, like) for z in (log, np.exp(log), f if s == 0 else -np.expm1(log) * rho))
    A = fixed * ratio
    kl = 0.0 if s == 0 else rho * nx.sum(A * log) + nx.sum(fixed * slope)
    return A, kl + nx.sum((w - fixed) * slope)


@np.errstate(under="ignore")
def transport_reweighted(nx, u, v, a, b, f, g, penalties, h, return_plan=False):
    """OT between the points u and v with the weights that the potentials f and g give.

    Returns ``(result, mass, price, A, B)``: the solution of the problem of mass 1, the mass, the Kullback-Leibler
    price of the new weights, and these weights. In float64 where it exists: A and B need the same mass on each side
    of a wide gap.
    """
    dtype, wide = nx.dtype(u), nx.acc_dtype(u)
    u, v, a, b = (None if z is None else nx.astype(z, wide) for z in (u, v, a, b))
    A, kl_a = reweighted(nx, a, f, penalties[0], u)
    B, kl_b = reweighted(nx, b, g, penalties[1], v)
    mass, mass_b = nx.sum(A), nx.sum(B)
    res = solve_line(u, v, A / mass[..., None], B / mass_b[..., None], cost=h, return_plan=return_plan,
                     check_mass=False)
    plan = res.plan
    if plan is not None:
        plan = Plan1D(plan.i, plan.j, nx.astype(plan.w, dtype), plan.n, plan.m)
    cost, mass, price, A, B = (nx.astype(z, dtype) for z in (res.cost, mass, kl_a + kl_b, A, B))
    return Solve1DResult(cost, plan), mass, price, A, B


class UnbalancedLineSolver:
    """Unbalanced OT on the line: mass can be created or destroyed, at a Kullback-Leibler price.

    The cost is ``min_{A, B} OT(A, B) + rho_1 KL(A | a) + rho_2 KL(B | b)``. The weights a and b may have
    different total masses.

    Parameters
    ----------
    reg_m : float or pair of floats
        The penalties (rho_1, rho_2). A small one lets far points lose their mass, a large one approaches
        ordinary OT, and ``float("inf")`` on one side keeps its weights exactly.
    cost : float or callable
        A number p means ``h(z) = |z|^p``; a callable is a convex h.
    rtol : float
        Relative duality gap to reach. It bounds the relative error of the full cost. The transport part alone can have
        a larger error: use a smaller ``rtol`` with ``objective="transport"``.
    max_iter : int
        Maximum number of iterations. A warning gives the gap if ``rtol`` is not reached.
    objective : {"regularized", "transport"}
        ``"regularized"`` returns the full cost, ``"transport"`` only its transport part ``OT(A, B)``. The solution
        (A, B) is the same. The transport part has a gradient in the points, with A and B held fixed,
        and none in the weights.

    Notes
    -----
    The iterations run in float64 with NumPy, so the solver does not run inside ``jax.jit`` or
    ``torch.compile``. Gradients in the points and the weights are supported.

    References
    ----------
    T. Séjourné, F.-X. Vialard, G. Peyré. Faster unbalanced optimal transport: Translation invariant Sinkhorn
    and 1-D Frank-Wolfe. AISTATS 2022.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> solver, x = st.UnbalancedLineSolver(reg_m=1.0), np.array([0.0])
    >>> round(float(solver.solve(x, x + 1).cost), 3)                     # 2 - 2 * exp(-1 / 2)
    0.787
    >>> round(float(solver.solve(x, x, np.array([1.0]), np.array([4.0])).cost), 3)  # masses 1, 4
    1.0
    """

    topology = "line"
    needs_values = True

    def __init__(self, reg_m, cost=2.0, *, rtol: float = 1e-5, max_iter: int = 200,
                 objective: str = "regularized"):
        self.reg_m = _as_penalties(reg_m)
        self.cost = as_convex_cost(cost, "unbalanced OT")
        self.rtol, self.max_iter = float(rtol), int(max_iter)
        self.objective = _check_objective(objective)

    def solve(self, u, v, a=None, b=None, *, return_plan=False, check_mass=None):
        nx = get_backend(u, v, a, b)
        u, v, a, b = _prepare_inputs(nx, u, v, a, b)
        _check_host(nx, "unbalanced OT", u, v, a, b)
        n, m = u.shape[-1], v.shape[-1]
        batch = np.broadcast_shapes(*(tuple(z.shape[:-1]) for z in (u, v, a, b) if z is not None))
        u, v = nx.broadcast_to(u, batch + (n,)), nx.broadcast_to(v, batch + (m,))
        rows_a, rows_b = host_weights(nx, a, batch + (n,), "a"), host_weights(nx, b, batch + (m,), "b")
        h = self.cost
        if not isinstance(h, Power) and nx.name != "jax":
            def h(z):
                return _host(nx, self.cost(nx.asarray(z)))
        oracle = LinePotentials(_host(nx, u).reshape(-1, n), _host(nx, v).reshape(-1, m), h)
        f, g, _ = solve_dual(oracle, rows_a, rows_b, self.reg_m, self.rtol, self.max_iter)
        res, mass, price, _, _ = transport_reweighted(nx, u, v, a, b, f.reshape(batch + (n,)), g.reshape(batch + (m,)),
                                                      self.reg_m, self.cost, return_plan)
        plan = res.plan
        if plan is not None:
            plan = Plan1D(plan.i, plan.j, plan.w * mass[..., None], n, m)
        value = mass * res.cost
        return Solve1DResult(value + price if self.objective == "regularized" else value, plan)

    def mass_price(self, plan, a, b):
        """``rho_1 KL(A | a) + rho_2 KL(B | b)`` for the marginals A and B of any plans (..., K)."""
        nx = get_backend(plan.w, a, b)
        price = 0.0
        for index, size, w, rho in ((plan.i, plan.n, a, self.reg_m[0]), (plan.j, plan.m, b, self.reg_m[1])):
            if np.isinf(rho):
                continue
            shape = plan.batch_shape + (size,)
            index, mass = (nx.broadcast_to(z, plan.batch_shape + (plan.w.shape[-1],)) for z in (index, plan.w))
            P = nx.scatter_add_2d(shape[:-1] + (1, size), 0 * index, index, mass)[..., 0, :]
            w = _uniform(nx, size, P) if w is None else w
            kept = P > 1.2e-38
            log = nx.log(nx.where(kept, P, 1.0)) - nx.log(nx.where(kept, w, 1.0))
            price = price + rho * nx.sum(P * log - P + w)
        return price

    def __repr__(self):
        return f"UnbalancedLineSolver(reg_m={self.reg_m!r}, cost={self.cost!r}, objective={self.objective!r})"
