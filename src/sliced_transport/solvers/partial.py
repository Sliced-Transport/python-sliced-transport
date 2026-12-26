# SPDX-License-Identifier: MIT
"""Exact partial optimal transport on the line and on the circle: only some of the points are matched.

Every point has the same mass, 1 / max(n, m). Two problems are solved, for a convex cost h with its minimum
at zero:

- ``n_matched=k``: the cheapest way to match k points of each cloud;
- ``penalty=lam``: match as many points as is worthwhile, when a unit of unmatched mass costs lam.

The optimal sets of matched points are nested in k (Caffarelli and McCann 2010; Chapel and Tavenard 2025),
so they are built one pair at a time. Merge the points of both clouds in increasing order. The next pair is
always formed by two unmatched points, one of each cloud, with only matched points between them. The k-th
extra cost does not decrease with k, so the second problem stops at the first pair that costs more than
2 lam.

On the circle, with the distance itself as the cost, the same rule holds (Kolouri 2026): the neighbours are those
around the circle, and any gap that no pair has covered is a cut that is optimal for every k.

The matching is found with NumPy, for all projections together. The cost is then computed on the arrays of the
user from the matched pairs, so its gradient is exact wherever the matching does not change.
"""

from __future__ import annotations

import numpy as np

from ..backends import get_backend
from ..costs import Power, as_cost
from ._common import (
    Plan1D,
    Solve1DResult,
    _cast_like,
    _check_host,
    _check_objective,
    _host,
    _host_sorted,
    _index_dtype,
    _prepare_inputs,
)
from .circle import _wrap


def _check_minimum(h, us, vs):
    """Refuse a cost that is smaller at some difference of the points than at 0: the best matchings are not nested."""
    reach = max(us[:, -1].max() - vs[:, 0].min(), vs[:, -1].max() - us[:, 0].min())
    values = h(np.linspace(-reach, reach, 65))
    if values.min() < values[32] - 1e-6 * np.abs(values).max():
        raise ValueError("partial OT needs a cost h with its minimum at 0; shift the points instead of the cost")


def _nested_matching(us, vs, h, max_pairs, limit, circle=False):
    """Pairs of sorted rows us (L, n) and vs (L, m): ``(i, j, n_pairs)``, with i and j of shape (L, min(n, m)).

    The first ``n_pairs`` entries of a row are its pairs, in order along the line. Pairs are added while their extra
    cost is at most ``limit``, up to ``max_pairs``. On the circle, of length 1, the order starts at a cut that no pair
    crosses.

    The merged points form a ring. On the line, a last position that belongs to no cloud closes it. ``before`` and
    ``after`` are the neighbors of a position among the unmatched ones, ``inside`` is the cost of the matched points
    between a position and the next one, and ``joined`` the same cost once these two are matched too. ``crossed`` is +1
    where a pair starts and -1 where it ends, and ``extra`` is the extra cost of a new pair, with the minimum of every
    block.
    """
    L, n = us.shape
    N = n + vs.shape[1]
    P = N if circle else N + 1
    row = np.arange(L)
    order = np.argsort(np.concatenate([us, vs], 1), axis=1, kind="stable")
    from_u = order < n
    side = np.zeros((L, P), np.int8)
    side[:, :N] = np.where(from_u, 1, -1)
    rank_u = np.full((L, P), n, np.int64)
    rank_u[:, :N] = np.cumsum(from_u, 1) - from_u
    before = np.tile((np.arange(P) - 1) % P, (L, 1))
    after = np.tile((np.arange(P) + 1) % P, (L, 1))
    inside = np.zeros((L, P))
    joined = np.full((L, P), np.inf)
    crossed = np.zeros((L, P), np.int64)

    def cost_between(rows, left, right):
        """Cost of matching in order all the points from left to right (as many of u as of v)."""
        size = ((right - left) % P + 1) // 2
        start = np.cumsum(size) - size
        i = rows * us.shape[1] + rank_u[rows, left]
        j = rows * vs.shape[1] + left - rank_u[rows, left]
        steps = np.arange(size.sum())
        gap = us.ravel()[np.repeat(i - start, size) + steps] - vs.ravel()[np.repeat(j - start, size) + steps]
        return np.add.reduceat(h(gap), start)

    if circle:
        us, vs = np.concatenate([us, us + 1], 1), np.concatenate([vs, vs + 1], 1)
    rows, left = np.nonzero(side * np.roll(side, -1, 1) < 0)
    if len(rows):
        joined[rows, left] = cost_between(rows, left, (left + 1) % P)
    block = max(8, int(np.sqrt(P)))
    n_blocks = -(-P // block)
    extra = np.full((L, n_blocks * block), np.inf)
    extra[:, :P] = joined
    blocks = extra.reshape(L, n_blocks, block)
    smallest = blocks.min(2)

    matched = np.zeros((L, P), bool)
    n_pairs = np.zeros(L, np.int64)
    for _ in range(max_pairs):
        q = smallest[row].argmin(1)
        p = q * block + blocks[row, q].argmin(1)
        go = extra[row, p] <= limit
        row, p = row[go], p[go]
        if not len(row):
            break
        r = after[row, p]
        left, right = before[row, p], after[row, r]
        matched[row, p] = matched[row, r] = True
        crossed[row, p] += 1
        crossed[row, r] -= 1
        n_pairs[row] += 1
        total = inside[row, left] + joined[row, p] + inside[row, r]
        after[row, left], before[row, right], inside[row, left] = right, left, total
        value = np.full(len(row), np.inf)
        pair = np.nonzero((side[row, left] * side[row, right] < 0) & ~matched[row, left])[0]
        if len(pair):
            cost = cost_between(row[pair], left[pair], right[pair])
            joined[row[pair], left[pair]] = cost
            value[pair] = cost - total[pair]
        for position, new in ((p, np.inf), (r, np.inf), (left, value)):
            extra[row, position] = new
            smallest[row, position // block] = blocks[row, position // block].min(1)

    first = np.zeros(L, np.int64)
    if circle:
        first = (np.cumsum(crossed, 1).argmin(1) + 1) % P
    first_u = rank_u[np.arange(L), first]
    K = min(n, N - n)
    i = _matched_in_order(matched[:, :N][from_u].reshape(L, n), first_u, K)
    j = _matched_in_order(matched[:, :N][~from_u].reshape(L, N - n), first - first_u, K)
    return i, j, n_pairs


def _matched_in_order(matched, first, K):
    """K indices per row: the matched points in cyclic order from ``first``, then unmatched ones."""
    n = matched.shape[1]
    return np.argsort((np.arange(n) - first[:, None]) % n + n * ~matched, 1, kind="stable")[:, :K]


class _PartialSolver:
    """What the line and the circle share; the subclasses set ``topology`` and ``cost``."""

    needs_values = True

    def _set_problem(self, n_matched, penalty, objective):
        self.objective = _check_objective(objective)
        if (n_matched is None) == (penalty is None):
            raise ValueError("give exactly one of n_matched (a number of points) and penalty (a cost)")
        if n_matched is not None and (int(n_matched) != n_matched or n_matched < 1):
            raise ValueError(f"n_matched must be a positive integer, got {n_matched!r}")
        if penalty is not None and not 0 < penalty < np.inf:
            raise ValueError(f"penalty must be positive and finite, got {penalty!r}")
        self.n_matched = None if n_matched is None else int(n_matched)
        self.penalty = penalty

    def plan_capacity(self, n: int, m: int, uniform_equal: bool = False) -> int:
        return min(n, m)

    def solve(self, u, v, a=None, b=None, *, return_plan=False, check_mass=None):
        if a is not None or b is not None:
            raise ValueError("partial OT gives every point the same mass and takes no weights a, b; "
                             "use UnbalancedLineSolver for weighted points")
        nx = get_backend(u, v)
        u, v, _, _ = _prepare_inputs(nx, u, v, None, None)
        circle = self.topology == "circle"
        if circle:
            u, v = _wrap(nx, u), _wrap(nx, v)
        _check_host(nx, "partial OT", u, v)
        n, m = u.shape[-1], v.shape[-1]
        K = min(n, m)
        if self.n_matched is not None and self.n_matched > K:
            raise ValueError(f"cannot match {self.n_matched} points of clouds with {n} and {m} points")
        batch = np.broadcast_shapes(tuple(u.shape[:-1]), tuple(v.shape[:-1]))
        u, v = nx.broadcast_to(u, batch + (n,)), nx.broadcast_to(v, batch + (m,))
        (us, iu), (vs, iv) = _host_sorted(_host(nx, u).reshape(-1, n)), _host_sorted(_host(nx, v).reshape(-1, m))
        pairs, limit = (K, 2 * self.penalty) if self.n_matched is None else (self.n_matched, np.inf)
        h = self.cost if isinstance(self.cost, Power) else (
            lambda z: _host(nx, self.cost(z if nx.name == "jax" else nx.asarray(z))))
        _check_minimum(h, us, vs)
        i, j, count = _nested_matching(us, vs, h, pairs, limit, circle)
        i = np.take_along_axis(iu, i, 1).reshape(batch + (K,))
        j = np.take_along_axis(iv, j, 1).reshape(batch + (K,))
        mass = (np.arange(K) < count[:, None]).reshape(batch + (K,)) / max(n, m)

        w = _cast_like(nx, mass, u)
        idx = _index_dtype(nx, None, n, m)
        i, j = nx.astype(nx.asarray(i, like=u), idx), nx.astype(nx.asarray(j, like=u), idx)
        gap = nx.take(u, i) - nx.take(v, j)
        if circle:
            gap = gap - nx.stop_gradient(nx.floor(gap + 0.5))
        cost = nx.sum(w * self.cost(nx.where(w > 0, gap, 0.0 * gap)))
        if self.penalty is not None and self.objective == "regularized":
            cost = cost + self._unmatched(nx.sum(nx.where(w > 0, 1.0, 0.0 * w)), n, m)
        return Solve1DResult(cost, Plan1D(i, j, w, n, m) if return_plan else None)

    def _unmatched(self, matched, n, m):
        return self.penalty * ((n + m - 2 * matched) / max(n, m))

    def mass_price(self, plan, a, b):
        """Price of the points that ``plan`` leaves unmatched; 0 for a fixed number of pairs."""
        if self.penalty is None:
            return 0.0
        nx = get_backend(plan.w)
        matched = nx.sum(plan.w) * max(plan.n, plan.m)
        whole = nx.floor(matched + 0.5)
        near = abs(matched - whole) <= 8 * nx.finfo_eps(plan.w) * max(plan.n, plan.m)
        return self._unmatched(nx.where(near, whole, matched), plan.n, plan.m)

    def _what(self):
        if self.n_matched is None:
            return f"penalty={self.penalty!r}, objective={self.objective!r}"
        return f"n_matched={self.n_matched!r}"

class PartialLineSolver(_PartialSolver):
    """Partial OT on the line between clouds whose points all have the mass 1 / max(n, m).

    Give exactly one of ``n_matched`` and ``penalty``.

    Parameters
    ----------
    n_matched : int, optional
        Number of points of each cloud that are matched. The cost is the sum of h over the matched pairs,
        divided by max(n, m). With n = m = ``n_matched`` this is ordinary OT.
    penalty : float, optional
        Cost of leaving a unit of mass unmatched, on either side. The cost is that of the matched pairs plus
        ``penalty`` times the unmatched mass of both clouds. A pair farther apart than ``h > 2 * penalty``
        is never matched.
    cost : float or callable
        A number p means ``h(z) = |z|^p``. A callable must be convex, with its minimum at zero.
    objective : {"regularized", "transport"}
        With ``penalty``, ``"transport"`` returns the cost of the matched pairs without the price of the others.
        The matching is the same.

    Notes
    -----
    Weights are not supported. The matching is computed with NumPy, so the solver does not run inside
    ``jax.jit`` or ``torch.compile``. A plan has min(n, m) entries per projection. The first ones are the matched
    pairs, in increasing order, and the others have zero mass.

    References
    ----------
    N. Bonneel, D. Coeurjolly. SPOT: Sliced partial optimal transport. ACM Transactions on Graphics 38, 2019.

    Y. Bai, B. Schmitzer, M. Thorpe, S. Kolouri. Sliced optimal partial transport. CVPR 2023.

    L. Chapel, R. Tavenard. One for all and all for one: Efficient computation of partial Wasserstein
    distances on the line. ICLR 2025.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> u, v = np.array([0.0, 3.0, 50.0]), np.array([1.0, 5.0, -90.0])
    >>> round(float(st.PartialLineSolver(n_matched=2, cost=1).solve(u, v).cost), 3)    # (1 + 2) / 3
    1.0
    >>> round(float(st.PartialLineSolver(penalty=4, cost=1).solve(u, v).cost), 3)    # 1 + 4 * 2 / 3
    3.667
    """

    topology = "line"

    def __init__(self, n_matched: int | None = None, penalty: float | None = None, cost=2.0,
                 *, objective: str = "regularized"):
        self._set_problem(n_matched, penalty, objective)
        self.cost = as_cost(cost)
        if hasattr(self.cost, "reduce_gaps"):
            raise TypeError(f"partial OT needs a cost h(x - y) that adds up over the pairs, got {self.cost!r}")

    def __repr__(self):
        return f"PartialLineSolver({self._what()}, cost={self.cost!r})"


class PartialCircleSolver(_PartialSolver):
    """Partial OT on the circle [0, 1) between clouds whose points all have the mass 1 / max(n, m).

    Experimental: the interface may change.

    The cost of a pair is its distance around the circle, so this is partial W_1. Give exactly one of
    ``n_matched`` and ``penalty``.

    Parameters
    ----------
    n_matched : int, optional
        As in :class:`PartialLineSolver`.
    penalty : float, optional
        As in :class:`PartialLineSolver`. Distances on the circle are at most 1/2, so all possible pairs are
        matched when ``penalty`` is at least 1/4.
    objective : {"regularized", "transport"}
        As in :class:`PartialLineSolver`.

    Notes
    -----
    As for :class:`PartialLineSolver`. No other cost is supported.

    References
    ----------
    S. Kolouri. Partial optimal transport on the circle for all transported masses in O(N log N).
    arXiv:2608.23910, 2026.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> u, v = np.array([0.95, 0.5]), np.array([0.05, 0.25])            # 0.95 is 0.1 turn from 0.05
    >>> round(float(st.PartialCircleSolver(n_matched=1).solve(u, v).cost), 3)           # 0.1 / 2
    0.05
    """

    topology = "circle"

    def __init__(self, n_matched: int | None = None, penalty: float | None = None, *,
                 objective: str = "regularized"):
        self._set_problem(n_matched, penalty, objective)
        self.cost = as_cost(1.0)

    def __repr__(self):
        return f"PartialCircleSolver({self._what()})"
