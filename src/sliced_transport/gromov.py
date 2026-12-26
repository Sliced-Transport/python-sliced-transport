# SPDX-License-Identifier: MIT
r"""Sliced Gromov-Wasserstein distance with inner product costs, between clouds of different dimensions.

The inner product Gromov-Wasserstein (IGW) distance compares the inner products inside each cloud:

    IGW(mu, nu)^2 = min_P sum_{ii'jj'} (<x_i, x_i'> - <y_j, y_j'>)^2 P_ij P_i'j'.

On the line the optimal plan is the increasing or the decreasing coupling. With M the second moments and W the
smaller of W_2^2(u, v) and W_2^2(u, -v),

    IGW(u, v)^2 = (M_u - M_v)^2 / 2 + (M_u + M_v) W - W^2 / 2,

which :func:`~sliced_transport.solve_line` computes exactly. The sliced distance averages it over directions
theta of the larger space, after an orthonormal map Delta that places the smaller space in it and is optimized:

    min_{Delta^T Delta = I} mean_l IGW(<theta_l, Delta x>, <theta_l, y>)^2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ._options import takes_options_of
from .backends import get_backend
from .backends._numpy import host_generator
from .costs import _root
from .metric import _as_sampler, _draw
from .optimal import Orthonormal, _ascend, _host_measure
from .plan import SlicedPlan
from .projections import Linear
from .solvers._common import _as_float, _cast_like, _check_host, _prepare_weights, _uniform, _unit_weights
from .solvers.line import solve_line

Array = Any

__all__ = ["SlicedGromovResult", "lifted_gromov_wasserstein", "sliced_gromov_wasserstein", "solve_gromov_line"]


def _second_moment(nx, u, a):
    return nx.mean(u * u) if a is None else nx.sum(a * u * u)


def solve_gromov_line(u: Array, v: Array, a: Array | None = None, b: Array | None = None) -> Array:
    """Squared inner product Gromov-Wasserstein distance on the line, exact.

    Parameters
    ----------
    u, v : arrays (..., n), (..., m)
        Points on the line; leading axes are batch axes.
    a, b : arrays (..., n), (..., m), optional
        Weights with sum 1 (uniform if None). They are not divided by their sum here.

    Returns
    -------
    array (...,)
        The squared distance. It does not change when u or v is replaced by its opposite, but it does change
        when u or v is translated.

    References
    ----------
    X. Gong, G. Rioux, Z. Goldfeld. Sliced inner product Gromov-Wasserstein distances. NeurIPS 2026,
    arXiv:2605.08546.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> u, v = np.array([0.0, 1.0]), np.array([0.0, 2.0])
    >>> round(float(st.solve_gromov_line(u, v)), 3)  # (1 * 1 - 2 * 2)^2 / 4
    2.25
    >>> round(float(st.solve_gromov_line(u, -v)), 3)  # the same after a reflection
    2.25
    """
    nx = get_backend(u, v, a, b)
    u = _as_float(nx, u)
    v = _cast_like(nx, v, u)
    a, b = _prepare_weights(nx, a, u, "a"), _prepare_weights(nx, b, v, "b")
    same, opposite = solve_line(u, v, a, b).cost, solve_line(u, -v, a, b).cost
    W = nx.where(same <= opposite, same, opposite)
    Mu, Mv = _second_moment(nx, u, a), _second_moment(nx, v, b)
    return nx.astype((Mu - Mv) ** 2 / 2 + (Mu + Mv - W / 2) * W, nx.dtype(u))


@dataclass(frozen=True, eq=False)
class SlicedGromovResult:
    """Result of :func:`sliced_gromov_wasserstein` with ``return_details=True``.

    Fields: ``value``, the distance; ``costs`` (L,), the squared distance of each projection; ``theta``, the
    projections; ``rotation`` (D, d), the matrix Delta with orthonormal columns that maps the cloud of the smaller space
    (X when the dimensions are equal) to the larger one: Y is close to ``X @ rotation.T``, or to ``-X @ rotation.T``,
    since the distance is the same for both; ``converged``, whether the search met its stopping rule.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> result = st.sliced_gromov_wasserstein(np.eye(2), 2 * np.eye(4), rng=0, return_details=True)
    >>> result.costs.shape, result.theta.shape, result.rotation.shape
    ((100,), (100, 4), (4, 2))
    """

    value: Array
    costs: Array
    theta: Array
    rotation: Array
    converged: bool

    def __repr__(self):
        return f"SlicedGromovResult(value={self.value}, {self.costs.shape[0]} projections)"


def _objective(X, Y, a, b, theta):
    """Function Delta (d, D) -> (minus the per-projection costs, minus the gradient), on numpy arrays.

    The cost of a projection is ``Mu^2 + Mv^2 - 2 c^2`` with the larger correlation c = sum_k w_k u_i v_j of the
    increasing and the decreasing coupling. Both follow from H(t), the integral of the quantile function of v over
    [0, t], so an evaluation sorts u once and builds no plan.
    """
    L, n, R = len(theta), len(X), (X.T * a) @ X
    v = theta @ Y.T
    order = np.argsort(v, 1)
    v = np.take_along_axis(v, order, 1)
    zero = np.zeros((L, 1))
    levels = np.concatenate([zero, np.cumsum(b[order], 1)], 1)
    integral = np.concatenate([zero, np.cumsum(b[order] * v, 1)], 1)
    Mv = np.sum(b[order] * v * v, 1)
    rows = np.arange(L)[:, None]
    inner = (levels[:, 1:-1] + 2 * rows).ravel()

    def atoms(t):
        found = np.searchsorted(inner, (t + 2 * rows).ravel()).reshape(L, -1) - rows * (v.shape[1] - 1)
        return np.clip(found, 0, v.shape[1] - 1)

    def H(t, k):
        return integral[rows, k] + (t - levels[rows, k]) * v[rows, k]

    def matched(w):
        t = np.concatenate([zero, np.cumsum(w, 1)], 1)
        t[:, -1] = 1.0
        return np.diff(H(t, atoms(t)), axis=1), -np.diff(H(1 - t, atoms(1 - t)), axis=1)

    uniform = bool((a == a[0]).all())
    fixed = matched(np.broadcast_to(a, (L, n))) if uniform else None

    def evaluate(Delta):
        w = theta @ Delta.T
        u = w @ X.T
        order = np.argsort(u, 1)
        us = np.take_along_axis(u, order, 1)
        increasing, decreasing = fixed if uniform else matched(a[order])
        c, c_reversed = np.sum(us * increasing, 1), np.sum(us * decreasing, 1)
        flip = -c_reversed > c
        c = np.where(flip, c_reversed, c)
        moved = np.empty((L, n))
        np.put_along_axis(moved, order, np.where(flip[:, None], decreasing, increasing), 1)
        Mu = (u * u) @ a
        costs = Mu ** 2 + Mv ** 2 - 2 * c ** 2
        G = 4 * Mu[:, None] * (w @ R) - 4 * c[:, None] * (moved @ X)
        return -costs / L, -(G.T @ theta) / L

    return evaluate


def _gaussian_start(X, Y, a, b, evaluate, gen):
    """Optimal map between the centered Gaussians with the same second moments: match the principal axes.

    Axes have no sign, so the best of at most 32 combinations of signs is taken.
    """
    axes = [np.linalg.eigh((Z.T * w) @ Z)[1][:, ::-1] for Z, w in ((X, a), (Y, b))]
    d = X.shape[1]
    if d <= 6:
        signs = 1 - 2 * (np.arange(2 ** (d - 1))[:, None] >> np.arange(d) & 1)
    else:
        signs = gen.choice([-1, 1], size=(32, d))
    maps = [(axes[0] * s) @ axes[1][:, :d].T for s in signs]
    return max(maps, key=lambda Delta: evaluate(Delta)[0].sum())


def sliced_gromov_wasserstein(X: Array, Y: Array, a: Array | None = None, b: Array | None = None, *,
                              n_projections: int = 100, theta: Array | None = None, sampler=None, rng=None,
                              init="auto", n_starts: int = 4, max_iter: int = 500, rtol: float = 1e-6,
                              return_details: bool = False) -> Array:
    """Sliced Gromov-Wasserstein distance with inner product costs.

    Experimental: the interface may change.

    It compares clouds that may live in spaces of different dimensions, and does not change when one of them is
    rotated or reflected. It does change under translations: center the clouds first if their positions carry no
    meaning. Like SW, it is on a smaller scale in higher dimensions: to compare the distances of several pairs,
    append zeros to the clouds so that they all have the same dimension.

    It needs the values of the arrays, so it does not run inside ``jax.jit``.

    Parameters
    ----------
    X, Y : arrays (n, dx), (m, dy)
        The clouds.
    a, b : arrays (n,), (m,), optional
        Weights, normalized to sum to 1 (uniform if None).
    n_projections, theta, sampler, rng
        Projections as in :func:`~sliced_transport.sliced_cost`, in the larger of the two spaces.
    init : {"auto", "random"} or array
        Start of the search for the orthonormal map. ``"auto"``: the map between the Gaussians with the same
        second moments, the identity, and random maps. An array has the shape of ``rotation`` and is the only start.
    n_starts : int
        Number of starts. The search is not convex, and the best result is kept.
    max_iter, rtol : int, float
        Limits of each search; it stops after 5 steps that improve the value by less than ``rtol``.
    return_details : bool
        Return a :class:`SlicedGromovResult` instead of the distance.

    Returns
    -------
    array () or SlicedGromovResult
        The distance, a square root. Differentiable in the points and the weights, with the map held fixed.
        The search finds a local minimum, so the value is an upper bound for the given projections.

    References
    ----------
    X. Gong, G. Rioux, Z. Goldfeld. Sliced inner product Gromov-Wasserstein distances. NeurIPS 2026,
    arXiv:2605.08546.

    T. Vayer, R. Flamary, N. Courty, R. Tavenard, L. Chapel. Sliced Gromov-Wasserstein. NeurIPS 2019.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X = np.random.default_rng(0).normal(size=(20, 2))
    >>> Y = X @ np.array([[0.6, 0.0, 0.8], [0.0, 1.0, 0.0]])  # the same cloud, tilted in 3D
    >>> value, other = (st.sliced_gromov_wasserstein(X, Z, rng=0) for Z in (Y, 2 * Y))
    >>> bool(value < 1e-3), bool(other > 0.1)
    (True, True)
    """
    nx = get_backend(X, Y, a, b, theta)
    X = _as_float(nx, X)
    Y = _cast_like(nx, Y, X)
    if len(X.shape) != 2 or len(Y.shape) != 2 or 0 in tuple(X.shape) + tuple(Y.shape):
        raise ValueError(f"X and Y must have shapes (n, dx) and (m, dy), got {tuple(X.shape)}, {tuple(Y.shape)}")
    _check_host(nx, "sliced_gromov_wasserstein", X, Y, a, b)
    a, b = (_unit_weights(nx, w, Z[:, 0], name) for w, Z, name in ((a, X, "a"), (b, Y, "b")))
    if X.shape[1] > Y.shape[1]:
        X, Y, a, b = Y, X, b, a
    D = Y.shape[1]
    if theta is None:
        theta = _draw(_as_sampler(sampler, Linear()), n_projections, D, rng, Y)
    theta = nx.stop_gradient(_cast_like(nx, theta, X))
    if len(theta.shape) != 2 or theta.shape[-1] != D:
        raise ValueError(f"theta must have shape (L, {D}), with the larger dimension, got shape {tuple(theta.shape)}")

    weights = [None if w is None else nx.stop_gradient(w) for w in (a, b)]
    (Xh, ah), (Yh, bh) = (_host_measure(nx, nx.stop_gradient(Z), w) for Z, w in zip((X, Y), weights))
    scale = np.sqrt(max(ah @ np.sum(Xh ** 2, 1), bh @ np.sum(Yh ** 2, 1))) or 1.0
    Xh, Yh = Xh / scale, Yh / scale
    evaluate = _objective(Xh, Yh, ah, bh, nx.to_numpy(theta).astype(np.float64))
    best = None
    for start in _starts(nx, init, n_starts, Xh, Yh, ah, bh, evaluate, rng):
        Delta, _, converged = _ascend(evaluate, Orthonormal().project, start, 1.0, int(max_iter), rtol, 5)
        value = float(evaluate(Delta)[0].sum())
        if best is None or value > best[0]:
            best = value, Delta, converged
    _, Delta, converged = best

    Delta = _cast_like(nx, np.ascontiguousarray(Delta), X)
    line = Linear()
    scale = float(scale)
    u, v = line(X / scale, nx.matmul(theta, nx.matrix_transpose(Delta))), line(Y / scale, theta)
    costs = solve_gromov_line(u, v, a, b)
    distance = nx.astype(scale ** 2 * _root(nx.mean(costs), 2), nx.dtype(X))
    if not return_details:
        return distance
    return SlicedGromovResult(distance, scale ** 4 * costs, theta, nx.matrix_transpose(Delta), converged)


def _starts(nx, init, n_starts, X, Y, a, b, evaluate, rng):
    d, D = X.shape[1], Y.shape[1]
    if not isinstance(init, str):
        Delta = np.asarray(get_backend(init).to_numpy(init), dtype=np.float64)
        if Delta.shape != (D, d):
            raise ValueError(f"init has shape {Delta.shape}, expected {(D, d)}")
        return [Delta.T]
    if init not in ("auto", "random") or n_starts < 1:
        raise ValueError(f"init must be 'auto', 'random' or an array, with n_starts >= 1; got {init!r}, {n_starts!r}")
    gen = host_generator(nx, rng)
    starts = [_gaussian_start(X, Y, a, b, evaluate, gen), np.eye(d, D)] if init == "auto" else []
    return (starts + [gen.standard_normal((d, D)) for _ in range(n_starts)])[:n_starts]


def _cross_moment(nx, x, y, w):
    """``sum_k w_k x_k y_k^T`` for gathered points (..., K, dx), (..., K, dy)."""
    return nx.matmul(nx.matrix_transpose(x * w[..., None]), y)


def _pair_terms(nx, x, y, w, ground_cost):
    """The part of the Gromov-Wasserstein cost that depends on the plan, for plans in COO form (centered points
    for ``"sqeuclidean"``): the double sum of the products of the two similarities, in the accumulation dtype."""
    x, y, w = (nx.astype(z, nx.acc_dtype(z)) for z in (x, y, w))
    C = _cross_moment(nx, x, y, w)
    cross = nx.sum(nx.sum(C * C))
    if ground_cost == "inner":
        return cross
    sx, sy = nx.sum(x * x), nx.sum(y * y)
    return 2 * nx.sum(w * sx * sy) + 2 * nx.sum(w * sx) * nx.sum(w * sy) + 4 * cross


@takes_options_of(sliced_gromov_wasserstein, "return_details")
def lifted_gromov_wasserstein(X: Array, Y: Array, a: Array | None = None, b: Array | None = None, *,
                              ground_cost: str = "inner", n_projections: int = 100, theta: Array | None = None,
                              sampler=None, rng=None, **kw) -> tuple[Array, SlicedPlan]:
    """Gromov-Wasserstein plan between the original points, from the matchings of the projections.

    Experimental: the interface may change.

    The lifted version of :func:`sliced_gromov_wasserstein`. The search for the map between the two spaces gives,
    for every projection, an increasing and a decreasing matching. Each one is a plan between the points of X and Y.
    The plan with the smallest Gromov-Wasserstein cost in the original spaces is kept, so the value is an upper
    bound of the Gromov-Wasserstein distance.

    It needs the values of the arrays, so it does not run inside ``jax.jit``.

    Parameters
    ----------
    X, Y, a, b, n_projections, theta, sampler, rng
        As in :func:`sliced_gromov_wasserstein`.
    ground_cost : {"inner", "sqeuclidean"}
        What is compared inside each cloud: the inner products, or the squared Euclidean distances. The second
        one does not change under translations.
    **kw
        Options of the search: ``init``, ``n_starts``, ``max_iter``, ``rtol``.

    Returns
    -------
    value : array ()
        ``sqrt(sum (s(x_i, x_k) - s(y_j, y_l))^2 P_ij P_kl)`` for the similarity s. Differentiable in the points,
        with the plan held fixed. The cost of a plan is computed without the (n, n) and (m, m) matrices.
    plan : SlicedPlan
        The plan. ``plan.costs`` are the squared costs of the better matching of every projection.

    References
    ----------
    A. Shahbazi, X. Liu, P. He, S. Kolouri. Min generalized sliced Gromov Wasserstein: A scalable path to
    Gromov Wasserstein. 2026, arXiv:2605.13753. It keeps the best projection in the same way, with learned nonlinear
    projections.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X = np.random.default_rng(0).normal(size=(5, 2))
    >>> Y = X[::-1] @ np.array([[0.6, 0.0, 0.8], [0.0, 1.0, 0.0]])  # tilted in 3D, in reverse order
    >>> value, plan = st.lifted_gromov_wasserstein(X, Y, rng=0)
    >>> bool(value < 1e-3), plan.to_dense().argmax(1).tolist()
    (True, [4, 3, 2, 1, 0])
    """
    if ground_cost not in ("inner", "sqeuclidean"):
        raise ValueError(f"ground_cost must be 'inner' or 'sqeuclidean', got {ground_cost!r}")
    nx = get_backend(X, Y, a, b, theta)
    X = _as_float(nx, X)
    Y = _cast_like(nx, Y, X)
    search = [nx.stop_gradient(Z) for Z in (X, Y)]
    if ground_cost == "sqeuclidean" and all(len(Z.shape) == 2 for Z in search):
        search = [Z - _mean(nx, Z, None if w is None else nx.stop_gradient(_cast_like(nx, w, Z)))
                  for Z, w in zip(search, (a, b))]
    res = sliced_gromov_wasserstein(*search, a, b, n_projections=n_projections, theta=theta, sampler=sampler, rng=rng,
                                    return_details=True, **kw)
    wa, wb = _unit_weights(nx, a, X[:, 0], "a"), _unit_weights(nx, b, Y[:, 0], "b")
    wa, wb = (None if w is None else nx.stop_gradient(w) for w in (wa, wb))
    back = nx.matmul(res.theta, res.rotation)
    x_is_smaller = X.shape[1] <= Y.shape[1]
    scale = max(float(abs(Z).max()) for Z in search) or 1.0
    X, Y, search = X / scale, Y / scale, [Z / scale for Z in search]
    line = Linear()
    u, v = line(search[0], back if x_is_smaller else res.theta), line(search[1], res.theta if x_is_smaller else back)
    own = _own_terms(nx, search[0], wa, ground_cost) + _own_terms(nx, search[1], wb, ground_cost)
    block = max(1, 2 ** 20 // ((X.shape[0] + Y.shape[0]) * (X.shape[1] + Y.shape[1])))
    plans, costs = [], []
    for sign in (1, -1):
        plan = solve_line(u, sign * v, wa, wb, return_plan=True, check_mass=False).plan
        plans.append(plan)
        costs.append(nx.concat([own - 2 * _pair_terms(nx, nx.take_rows(search[0], part.i),
                                                      nx.take_rows(search[1], part.j), part.w, ground_cost)
                                for part in (plan[l:l + block] for l in range(0, len(plan), block))]))
    values = np.stack([nx.to_numpy(c) for c in costs])
    side, best = np.unravel_index(values.argmin(), values.shape)
    chosen = plans[side][int(best)]

    if ground_cost == "sqeuclidean":
        X, Y = X - _mean(nx, X, wa), Y - _mean(nx, Y, wb)
    x, y = X[chosen.i], Y[chosen.j]
    squared = (_own_terms(nx, X, wa, ground_cost) + _own_terms(nx, Y, wb, ground_cost)
               - 2 * _pair_terms(nx, x, y, chosen.w, ground_cost))
    costs = scale ** 4 * nx.astype(nx.where(costs[0] <= costs[1], costs[0], costs[1]), nx.dtype(X))
    plan = SlicedPlan(chosen.i, chosen.j, chosen.w, chosen.n, chosen.m, theta=res.theta, costs=costs).coalesce()
    return nx.astype(scale ** 2 * _root(nx.where(squared > 0, squared, 0 * squared + 0.0), 2), nx.dtype(X)), plan


def _mean(nx, X, w):
    w = _uniform(nx, X.shape[0], X) if w is None else w
    return nx.sum(nx.matrix_transpose(X) * w) / nx.sum(w)


def _own_terms(nx, X, w, ground_cost):
    """The double sum of the squared similarities inside one cloud."""
    return _pair_terms(nx, X, X, _uniform(nx, X.shape[0], X) if w is None else w, ground_cost)
