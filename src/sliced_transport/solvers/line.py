# SPDX-License-Identifier: MIT
"""Exact optimal transport between weighted empirical measures on the real line.

For a cost c(x, y) = h(x - y) with h convex, the monotone (north-west corner)
coupling is optimal, and

    OT_h(mu, nu) = int_0^1 h(F_mu^{-1}(t) - F_nu^{-1}(t)) dt,

with the left-continuous quantile F^{-1}(t) = inf{x : F(x) >= t}. For
h(z) = |z|^p this is W_p^p. This is the formula used by POT's
``ot.wasserstein_1d``; here the solver also returns the coupling.

Algorithm (batched over all leading axes, points on the last axis):
1. stable-sort u and v, carrying the weights along;
2. cumulative weights ca (n,) and cb (m,), accumulated in float64 (uniform
   weights use k / n exactly);
3. the merged levels of ca and cb cut [0, 1] into K = n + m intervals. Each
   entry owns the interval (previous merged level, own level]. Merge ranks
   kb_a[i] = #{j : cb_j < ca_i} and ka_b[j] = #{i : ca_i <= cb_j} (a-entries
   first on ties) come from ``nx.merge_ranks``;
4. on the interval of a-entry i the quantile indices are (i, kb_a[i]); on the
   interval of b-entry j they are (ka_b[j], j), clipped to the last atom that
   has mass;
5. cost = sum of mass * h(us[.] - vs[.]) over the K intervals; the plan lists
   the K entries: first the n a-entries, then the m b-entries.

Uniform weights with n == m take a fast path: cost = mean h(sort(u) - sort(v)),
and the plan has K = n entries. Uniform weights with n != m skip steps 2-3:
in units of 1 / (n m) the levels are the integers (i + 1) m and (j + 1) n, so
the merge ranks and interval masses have closed forms computed once from
integers (exact; shared by all batch rows).

Plan indices are int64 by default; ``index_dtype="int32"`` halves their memory
(converted right after the sorts so the int64 sort indices are released early).

Gradients: the value is written with differentiable ops (sort values, cumsum,
gathers), so autograd / jax.grad give gradients with respect to u, v, a and b
directly. Integer indices and plan weights carry no gradient. The cost has a
kink at sum(a) == sum(b): gradients with respect to the weights are one-sided
there and only defined up to adding a constant vector (as in POT), so only
mass-preserving directions (e.g. softmax-parametrized weights) are meaningful.

Cross-backend results: costs agree to rounding. Plans are the same coupling;
COO entries are bit-identical when the cumulative weights are (numpy and torch
on CPU; uniform line plans on every backend). Backends whose cumsum rounds
differently (CUDA, XLA) may place ~1e-16 of mass on a different entry at
near-tied levels.

Integer inputs are promoted to the backend's default float type (float64 for
numpy, torch.get_default_dtype() for torch, float32 for jax unless x64 is on).
"""

from __future__ import annotations

import math
import warnings

from .._options import checks_options, user_line
from ..backends import get_backend
from ..costs import as_cost
from ._common import (
    Array,
    Solve1DResult,
    _as_float,
    _broadcast_shapes,
    _cast_like,
    _check_points,
    _clip_to_top,
    _cumulative_weights,
    _gap_cost,
    _index_dtype,
    _integer_levels_fit,
    _matching_plan,
    _maybe_check_mass,
    _merge_cost_plan,
    _prepare_inputs,
    _prepare_weights,
    _ranked_cost_plan,
    _readable,
    _uniform_merge,
)


@checks_options
def solve_line(
    u: Array,
    v: Array,
    a: Array | None = None,
    b: Array | None = None,
    *,
    cost=2.0,
    return_plan: bool = False,
    check_mass: bool | None = None,
    index_dtype: str | None = None,
) -> Solve1DResult:
    """Solve 1D OT on the real line, batched over leading axes.

    Parameters
    ----------
    u, v : arrays of shape (..., n) and (..., m)
        Support points. Leading axes are batch axes (typically the L projections)
        and must broadcast against each other.
    a, b : arrays of shape (..., n) / (..., m), optional
        Nonnegative weights with equal total mass. ``None`` means uniform 1/n.
    cost : float, callable or Orlicz
        A number p selects ``h(z) = |z|^p``; a callable is used as convex h. An
        :class:`~sliced_transport.Orlicz` norm is also accepted.
    return_plan : bool
        Also return the optimal coupling as a :class:`Plan1D`.
    check_mass : bool, optional
        Verify sum(a) == sum(b). By default only for arrays on the CPU, outside JAX
        transformations (reading the values would force a device sync or break jit).
    index_dtype : {None, "int32", "int64"}
        Integer type of the plan indices. ``None``: int64 (the backend's widest
        integer type; int32 for jax without x64), as torch indexing ops such as
        ``gather`` require. ``"int32"``: half the memory, for n, m < 2^31.
        ``"int64"`` needs ``jax_enable_x64`` on jax.

    Returns
    -------
    Solve1DResult with ``cost`` of shape (...,) and optionally ``plan``.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> u, v = np.array([0.0, 1.0]), np.array([3.0, 2.0])
    >>> result = st.solve_line(u, v, return_plan=True)
    >>> round(float(result.cost), 3), result.plan.to_dense().tolist()       # 0 goes to 2, 1 to 3
    (4.0, [[0.0, 0.5], [0.5, 0.0]])
    """
    nx = get_backend(u, v, a, b)
    u, v, a, b = _prepare_inputs(nx, u, v, a, b)
    h = as_cost(cost)
    n, m = u.shape[-1], v.shape[-1]
    _maybe_check_mass(nx, a, b, check_mass)
    idx = _index_dtype(nx, index_dtype, n, m)

    if a is None and b is None:
        if n == m:
            return _uniform_equal(nx, u, v, h, return_plan, idx)
        if _integer_levels_fit(nx, n, m):
            return _uniform_unequal(nx, u, v, h, return_plan, idx)
    return _general(nx, u, v, a, b, h, return_plan, idx)


def _sort(nx, x, want_indices, idx):
    """Sorted values, and their indices in dtype ``idx`` at once (the int64 sort output is released) or None."""
    if not want_indices:
        return nx.sort_values(x), None
    xs, ix = nx.sort(x)
    return xs, nx.astype(ix, idx)


def _uniform_equal(nx, u, v, h, return_plan, idx):
    us, iu = _sort(nx, u, return_plan, idx)
    vs, iv = _sort(nx, v, return_plan, idx)
    cost = _gap_cost(nx, h, [(None, us - vs)])
    return Solve1DResult(cost, _matching_plan(nx, iu, iv, u.shape[-1], us) if return_plan else None)


def _uniform_unequal(nx, u, v, h, return_plan, idx):
    """Uniform weights, n != m: merge ranks and masses from integers (see :func:`_uniform_merge`)."""
    n, m = u.shape[-1], v.shape[-1]
    us, iu = _sort(nx, u, return_plan, idx)
    vs, iv = _sort(nx, v, return_plan, idx)
    kb_a, ka_b, da, db = _uniform_merge(nx, n, m, us)
    batch = _broadcast_shapes(tuple(us.shape[:-1]), tuple(vs.shape[:-1]))
    cost, plan = _ranked_cost_plan(nx, us, iu, vs, iv, kb_a, ka_b, da, db, h, return_plan, batch)
    return Solve1DResult(cost, plan)


def _general(nx, u, v, a, b, h, return_plan, idx):
    n, m = u.shape[-1], v.shape[-1]
    us, iu = _sort(nx, u, True, idx)
    vs, iv = _sort(nx, v, True, idx)
    ca = _cumulative_weights(nx, a, iu, us, n)
    cb = _cumulative_weights(nx, b, iv, vs, m)
    cost, plan = _merge_cost_plan(nx, us, iu, ca, vs, iv, cb, h, return_plan)
    return Solve1DResult(cost, plan)


def quantile(x: Array, t: Array, w: Array | None = None) -> Array:
    """Left-continuous quantile Q(t) = inf{x : F(x) >= t} of a weighted empirical measure.

    ``x`` has shape (..., n), ``w`` (..., n) or None (uniform, normalized to 1),
    ``t`` has shape (..., k) with values in [0, total mass]. Returns (..., k).

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> x = np.array([40.0, 10.0, 30.0, 20.0])
    >>> st.quantile(x, np.array([0.25, 0.5, 0.9])).tolist()
    [10.0, 20.0, 40.0]
    >>> st.quantile(x, np.array([0.5]), np.array([0.7, 0.1, 0.1, 0.1])).tolist()      # weights
    [40.0]
    """
    nx = get_backend(x, t, w)
    x = _as_float(nx, x)
    t = nx.asarray(t, like=x)
    if len(t.shape) == 0:
        raise ValueError("t must be an array of levels (..., k), got a number")
    n = x.shape[-1]
    if n == 0:
        raise ValueError("x has no points")
    _check_points(nx, x, "x")
    xs, ix = (nx.sort_values(x), None) if w is None else nx.sort(x)
    wx = _prepare_weights(nx, w, x, "w")
    values = None if wx is None else _readable(nx, wx)
    if values is not None and not ((values >= 0) & (values < float("inf"))).all():
        raise ValueError("the weights w must be nonnegative finite numbers")
    cw = _cumulative_weights(nx, wx, ix, xs, n)
    levels, total = _readable(nx, t), _readable(nx, cw)
    if levels is not None and total is not None and levels.size:
        total = total[..., -1].max()
        if not (levels.min() >= 0 and levels.max() <= total * (1 + 1e-6)):
            raise ValueError(f"the levels must be between 0 and the total weight {total:.6g}, got values from "
                             f"{levels.min():.6g} to {levels.max():.6g}")
        if abs(total - 1) > 1e-3 and levels.max() <= 1:
            warnings.warn(f"the weights sum to {total:.6g} and the levels run up to that sum; for levels in [0, 1], "
                          "divide the weights by their sum", stacklevel=user_line())
    k = nx.searchsorted(cw, _below(nx, t, cw, w, n))
    if w is not None:
        first = nx.searchsorted(cw, 0 * cw[..., :1], side="right")
        k = nx.where(k < first, first, k)
    return nx.take(xs, _clip_to_top(nx, k, cw))


def _below(nx, t, cw, w, n):
    """The levels t minus their rounding error, so that k / n finds the k-th atom in any precision.

    The error is that of t and of the sums ``cw`` of the weights, and at most a tenth of a weight 1 / n.
    """
    eps = nx.finfo_eps(cw)
    error = 4 * max([eps] + [nx.finfo_eps(z) for z in (t, None if w is None else nx.asarray(w))
                          if z is not None and nx.is_floating(z)])
    if w is not None:
        error += (n if eps < 1e-10 else n**0.5) * eps
    t = nx.astype(t, nx.dtype(cw))
    error = min(error, 0.1 / n) * nx.stop_gradient(cw[..., -1:])
    least = 1e-10 * error
    return nx.maximum(t - error, nx.where(t < least, t, least + 0 * t))


def _support_weights(nx, x, a, atoms, w, own_places=False):
    """Weights (..., n) of the points x under an estimated measure with ``atoms`` (..., K) and weights ``w`` or None.

    The estimated distribution function F joins the atoms, each at the middle of its interval of levels. A point gets
    the levels between the values of F at its two boundaries, so the weights sum to the mass of the estimate. The
    boundary of two neighbors divides their gap in proportion to their own weights a (in the middle without weights).
    F reaches the level between two atoms where the masses at their places divide the gap in the same way, which gives
    back a when the atoms are the points. Equal points count as one with the sum of their weights, and share their mass
    in proportion to a in the end. An estimator with ``own_places`` gives each of them its own place instead, so only
    the weight of one of them counts for the boundary. Points with ``a = 0`` get nothing. No gradient.
    """
    x, atoms = nx.stop_gradient(x), nx.stop_gradient(atoms)
    if w is not None:
        w = nx.broadcast_to(nx.stop_gradient(w), tuple(atoms.shape))
        atoms = nx.where(w > 0, atoms, nx.full((), math.inf, like=atoms))
    q, iq = nx.sort(atoms)
    cum = nx.astype(_cumulative_weights(nx, w, iq, q, q.shape[-1]), nx.dtype(x))
    cum = nx.broadcast_to(cum, tuple(q.shape))
    top = cum[..., -1:]
    levels = nx.concat([0 * top, cum])
    knots = (levels[..., 1:] + levels[..., :-1]) / 2
    start, end = _equal_points(nx, q)
    masses = nx.take(levels, end) - nx.take(levels, start)
    a = 0 * x + 1 if a is None else nx.stop_gradient(a) + 0 * x
    x = nx.where(a > 0, x, nx.full((), math.inf, like=x))
    x, order = nx.sort(x)
    a = nx.take(a, order)
    runs = _equal_points(nx, x)
    a_run = nx.astype(_run_totals(nx, runs, a), nx.dtype(x))
    if own_places:
        a_run = a_run / nx.astype(runs[1] - runs[0], nx.dtype(x))
    both = a_run[..., 1:] + a_run[..., :-1]
    share = a_run[..., :-1] / nx.where(both > 0, both, 0 * both + 1)
    last = ~(x[..., 1:] < math.inf)
    gap = nx.where(last, x[..., :-1], x[..., 1:]) - x[..., :-1] if x.shape[-1] > 1 else x[..., 1:]
    boundary = nx.where(last, x[..., 1:], x[..., :-1] + share * gap)
    finite = q < math.inf
    last_atom = nx.amax(nx.where(finite, q, nx.full((), -math.inf, like=q)))[..., None]
    small = 4 * nx.finfo_eps(x) * nx.maximum(abs(last_atom), abs(q[..., :1]))
    at_first, at_last = abs(boundary - q[..., :1]) <= small, abs(boundary - last_atom) <= small
    last_level = nx.amax(nx.where(finite, knots, 0 * knots))[..., None]
    i = nx.searchsorted(q, boundary, side="right")
    K = q.shape[-1]
    lo, hi = nx.clip_max(nx.where(i < 1, 0 * i + 1, i), K) - 1, nx.clip_max(i, K - 1)
    below_top = (i < K) & (nx.take(q, hi) < math.inf)
    q = nx.where(q < math.inf, q, 0 * q[..., :1])
    left, width = nx.take(q, lo), nx.take(q, hi) - nx.take(q, lo)
    safe = nx.where(width > 0, width, 0 * width + 1)
    offset = nx.where(width > 0, nx.where(boundary < math.inf, boundary, left) - left, 0 * width)
    t, middle, m, m_next = offset / safe, nx.take(levels, hi), nx.take(masses, lo), nx.take(masses, hi)
    left_part, right_part = (nx.where(z > 0, z, 0 * z + 1) for z in (m, m_next))
    t = t * (m + m_next) - m
    level = nx.where(t < 0, middle + t / left_part * (middle - nx.take(knots, lo)),
                     middle + t / right_part * (nx.take(knots, hi) - middle))
    level = nx.where(i < 1, 0 * level, nx.where(below_top, level, 0 * level + top))
    level = nx.where(at_last, last_level, nx.where(at_first, knots[..., :1], level))
    level = nx.concat([0 * top, level, top])
    mass = _share_among_equal(nx, runs, a, level[..., 1:] - level[..., :-1])
    return nx.take(mass, nx.argsort(order))


def _equal_points(nx, x):
    """Start and end (..., n) of the run of points equal up to rounding, for each of the sorted points x (..., n).

    A long chain of close points is cut into runs of points within the tolerance.
    """
    used = x < math.inf
    f = nx.where(used, x, nx.full((), 0.0, like=x))
    zero = 0 * f
    tolerance = 4 * nx.finfo_eps(x) * nx.amax(abs(f))[..., None]

    def number(new):
        return nx.concat([zero[..., :1], nx.cumsum(nx.where(new, zero[..., 1:] + 1, zero[..., 1:]))])

    new = (f[..., :-1] + tolerance < x[..., 1:]) & used[..., :-1]
    run = number(new)
    first = nx.take(f, nx.searchsorted(run, run, side="left"))
    part = nx.floor((f - first) / nx.where(tolerance > 0, tolerance, 0 * tolerance + 1))
    run = number(new | (part[..., 1:] != part[..., :-1]))
    return nx.searchsorted(run, run, side="left"), nx.searchsorted(run, run, side="right")


def _run_totals(nx, runs, w):
    """Sum of w (..., n) over the run of each point, in the accumulation dtype."""
    cum = nx.cumsum(nx.astype(w, nx.acc_dtype(w)))
    cum = nx.concat([0 * cum[..., :1], cum])
    return nx.take(cum, runs[1]) - nx.take(cum, runs[0])


def _share_among_equal(nx, runs, a, mass):
    """``mass`` (..., n) of the sorted points, shared in proportion to a inside each run of ``_equal_points``."""
    weight = _run_totals(nx, runs, a)
    shared = _run_totals(nx, runs, mass) * a / nx.where(weight > 0, weight, 0 * weight + 1)
    return nx.where(runs[1] - runs[0] > 1, nx.astype(shared, nx.dtype(mass)), mass)


class LineSolver:
    """1D OT on the real line with convex cost h (see :func:`solve_line`).

    ``estimator`` replaces the empirical quantile function of each cloud by another estimate, such as
    :class:`~sliced_transport.TrimmedQuantile` (see :mod:`~sliced_transport.quantile_estimators`). The cost is the one
    between the estimates. The plan couples the points themselves, with the weights that the estimated distribution
    functions give them. These weights are its marginals: they are close to the weights of the points, not equal.
    ``index_dtype`` is that of :func:`solve_line`.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> u, v, b = np.array([0.0, 2.0]), np.array([1.0, 5.0]), np.array([0.75, 0.25])
    >>> round(float(st.LineSolver(cost=1).solve(u, v, b=b).cost), 3)      # 0.75 * 1 + 0.25 * 3
    1.5
    >>> robust = st.LineSolver(estimator=st.TrimmedQuantile(0.1))   # for solver= of sliced_cost
    """

    topology = "line"

    def __init__(self, cost=2.0, index_dtype: str | None = None, estimator=None):
        self.cost = as_cost(cost)
        self.index_dtype = index_dtype
        if estimator is not None and not callable(getattr(estimator, "distribution", None)):
            raise TypeError("expected a quantile estimator of point clouds, such as st.TrimmedQuantile(), "
                            f"got {estimator!r}")
        self.estimator = estimator
        self.needs_values = getattr(estimator, "needs_values", False)

    def plan_capacity(self, n: int, m: int, uniform_equal: bool = False) -> int:
        return n if uniform_equal and n == m else n + m

    def solve(self, u, v, a=None, b=None, *, return_plan=False, check_mass=None):
        if self.estimator is not None:
            (x, wx), (y, wy) = self.estimator.distribution(u, a), self.estimator.distribution(v, b)
            if (x.shape[-2:-1], y.shape[-2:-1]) != (u.shape[-2:-1], v.shape[-2:-1]):
                raise ValueError("distribution must return points (..., L, K), one row per projection, got "
                                 f"{tuple(x.shape)} from {tuple(u.shape)}")
            if return_plan and not getattr(self.estimator, "keeps_points", False):
                return self._solve_at_points(u, v, a, b, x, y, wx, wy, check_mass)
            u, v, a, b = x, y, wx, wy
        return solve_line(u, v, a, b, cost=self.cost, return_plan=return_plan, check_mass=check_mass,
                          index_dtype=self.index_dtype)

    def _solve_at_points(self, u, v, a, b, x, y, wx, wy, check_mass):
        """Cost between the estimates (x, wx) and (y, wy), and the plan between the points u and v."""
        nx = get_backend(u, v, a, b)
        u = _as_float(nx, u)
        v = _cast_like(nx, v, u)
        own_places = getattr(self.estimator, "own_places", False)
        a, b = _support_weights(nx, u, a, x, wx, own_places), _support_weights(nx, v, b, y, wy, own_places)
        plan = solve_line(u, v, a, b, cost=self.cost, return_plan=True, check_mass=False,
                          index_dtype=self.index_dtype).plan
        return Solve1DResult(solve_line(x, y, wx, wy, cost=self.cost, check_mass=check_mass).cost, plan)

    def quantile(self, x, t, w=None):
        """Empirical quantiles, without the estimator."""
        return quantile(x, t, w)

    def __repr__(self):
        end = "" if self.estimator is None else f", estimator={self.estimator!r}"
        return f"LineSolver(cost={self.cost!r}{end})"
