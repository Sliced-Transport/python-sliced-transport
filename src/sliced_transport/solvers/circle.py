# SPDX-License-Identifier: MIT
"""Exact optimal transport between weighted empirical measures on the circle.

The circle is S^1 = [0, 1) with period 1 (as in POT); inputs are reduced mod 1.
The ground cost is c(x, y) = h(d(x, y)) with the geodesic distance
d(x, y) = min(|x - y|, 1 - |x - y|). ``h`` must be convex AND even (checked
on the CPU): then c(x, y) = min_k h(x - y + k), which is what the algorithms use.
For h(z) = |z|^p the cost is W_p^p on the circle.

Cut formulation (Delon, Salomon, Sobolevski 2010). Let F_u, F_v be the
cumulative distribution functions (levels in [0, M], M the total mass) and lift
v periodically: F_v^{-1}(t + kM) = F_v^{-1}(t) + k. For a level shift s,

    C(s) = int_0^M h(F_u^{-1}(t) - F_v^{-1}(t + s)) dt

is a line problem, and OT_h(u, v) = min_s C(s), attained in [-M, M].
C is convex and piecewise linear in s, with kinks at cb_j - ca_i + kM
(where a jump level of the rotated v meets a level of u).

For fixed s = f M + r (0 <= r < M) the lifted v measure restricted to
levels (0, M] is v's sorted sequence rotated: atom j sits at level cb_j - r
(value vs_j + f) when cb_j > r, else at cb_j + M - r (value vs_j + f + 1), and
the atom straddling the cut reappears at the top (value + 1). The rotation is a
gather with ((arange + j0) % m), no re-sort, and C(s) is the line merge of
``_merge_cost_plan`` with m + 1 v-entries. The top copy's own interval is
always empty (u's levels end at M too), so plans have K = n + m entries.

Methods:
- "dss": fixed ``n_iter`` bisection of s on [-M, M] driven by the sign of
  the right derivative dC+ (eqs. 6.3/6.4 of Delon et al., generalized from
  |z|^p to h). C is piecewise linear, so its minimum is at a kink: the cut is
  the kink closest to the middle of the final bracket. The default n_iter
  (mantissa bits + 3) makes the bracket as small as the rounding of the levels.
  Uniform weights need fewer steps, as the kinks are multiples of 1/lcm(n, m).
- "shift", uniform weights with n == m (chosen by "auto"): kinks are at
  multiples of 1/n, so the bisection runs exactly on the integer cyclic shift
  k in [-n, n] (C(k) = mean_i h(us_i - vs_{i+k} lifted)); plan size K = n.
- "levmed" (h = |z|, i.e. W_1): W_1 = int_0^1 |F_u - F_v - c| dx with c a
  weighted median of F_u - F_v (Hundrieser, Klatt, Munk 2022). The optimal cut
  is s = -c, from which the plan is built.

Gradients: s* is searched on detached inputs. For positions the gradient is
that of the line merge at s*. For the weights (a, b) it is a
pair of dual potentials (phi, psi), with
phi_i + psi_j <= c(u_i, v_j) and sum a phi + sum b psi = C(s*). They are
built from the coupling itself (``_potentials``), so the weight gradient is a
subgradient everywhere, also where the cost has a kink: weights equal to 0 and
coinciding levels, e.g. equal weights passed explicitly. It is the gradient
wherever that exists. The level median c = (F_u - F_v)_k* is kept
differentiable, averaged over the levels equal to it, for the same reason.
The potentials are defined up to a constant that moves between phi and psi, fixed
by a convention that depends on the method, so the weight gradient is meaningful
only along changes that keep sum(a) = sum(b).

``Solve1DResult.shift`` holds s* (in units of mass; M = 1 for probability
weights).
"""

from __future__ import annotations

import math
import warnings
from typing import NamedTuple

from .._options import checks_options, user_line
from ..backends import get_backend
from ..costs import Convex, Power, as_convex_cost
from ._common import (
    Array,
    Plan1D,
    Solve1DResult,
    _as_float,
    _broadcast_shapes,
    _cast_plan,
    _check_points,
    _cumulative_weights,
    _index_dtype,
    _iota,
    _matching_plan,
    _maybe_check_mass,
    _merge_cost_plan,
    _prepare_inputs,
    _prepare_weights,
    _readable,
    _uniform,
)
from .line import quantile as _line_quantile

_METHODS = ("auto", "levmed", "dss", "shift")


def _check_turns(nx, *positions):
    """Warn when positions look like degrees or hours, since positions are fractions of a turn."""
    values = [_readable(nx, x) for x in positions]
    if any(x is None for x in values):
        return
    low, high = min(x.min() for x in values), max(x.max() for x in values)
    if max(-low, high) > 4 or high - low > 2.5:
        warnings.warn("positions on the circle are fractions of a turn, taken modulo 1: divide degrees by 360, "
                      "radians by 2 pi and hours of the day by 24", stacklevel=user_line())


@checks_options
def solve_circle(
    u: Array,
    v: Array,
    a: Array | None = None,
    b: Array | None = None,
    *,
    cost=2.0,
    return_plan: bool = False,
    method: str = "auto",
    n_iter: int | None = None,
    check_mass: bool | None = None,
    index_dtype: str | None = None,
) -> Solve1DResult:
    """Solve 1D OT on the circle [0, 1) (period 1), batched over leading axes.

    Parameters
    ----------
    u, v : arrays of shape (..., n) and (..., m)
        Coordinates on the circle; any real values are reduced mod 1. Leading
        axes are batch axes and must broadcast against each other.
    a, b : arrays of shape (..., n) / (..., m), optional
        Nonnegative weights with equal total mass. ``None`` means uniform 1/n.
    cost : float or callable
        A number p selects ``h(z) = |z|^p``; a callable is used as h, which must
        be convex and even (checked on the CPU). The cost is h(geodesic distance).
    return_plan : bool
        Also return the optimal coupling as a :class:`Plan1D` with
        K = n + m entries (K = n without weights and with n == m, unless
        ``method="dss"``).
    method : {"auto", "levmed", "dss", "shift"}
        "auto" uses the level median for p = 1, the exact integer-shift search
        without weights and with n == m, and DSS bisection otherwise.
        "levmed" requires p = 1; "dss" forces the bisection; "shift" forces
        the exact search over the integer cyclic shift (requires uniform
        weights, ``a = b = None``, and n == m; any convex even h).
    n_iter : int, optional
        DSS bisection steps. Default: 55, the mantissa bits of float64 + 3 (26 in JAX without x64), or fewer with
        uniform weights.
    check_mass : bool, optional
        Verify sum(a) == sum(b). By default only for arrays on the CPU, outside JAX transformations.
    index_dtype : {None, "int32", "int64"}
        Integer type of the plan indices, as in
        :func:`~sliced_transport.solve_line` (default int64).

    Returns
    -------
    Solve1DResult with ``cost`` (...,), optionally ``plan``, and ``shift``
    (...,), the optimal cut s* (``k / n`` for the optimal integer shift k
    with ``method="shift"``).

    References
    ----------
    J. Delon, J. Salomon, A. Sobolevski. Fast transport optimization for Monge costs on the circle. SIAM J.
    Applied Mathematics 70(7), 2010.

    S. Hundrieser, M. Klatt, A. Munk. The statistics of circular optimal transport. Directional Statistics
    for Innovative Applications, Springer, 2022.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> u, v = np.array([23.0, 11.0]) / 24, np.array([13.0, 1.0]) / 24           # hours of a day
    >>> result = st.solve_circle(u, v, cost=1, return_plan=True)
    >>> round(24 * float(result.cost), 3), result.plan.to_dense().tolist()      # 23h to 1h: 2 hours
    (2.0, [[0.0, 0.5], [0.5, 0.0]])
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    nx = get_backend(u, v, a, b)
    u, v, a, b = _prepare_inputs(nx, u, v, a, b)
    _check_turns(nx, u, v)
    h = _even_cost(nx, cost, u, "the circle solver")
    is_w1 = isinstance(h, Power) and h.p == 1.0
    n, m = u.shape[-1], v.shape[-1]
    uniform_equal = a is None and b is None and n == m
    if method == "auto":
        method = "levmed" if is_w1 else "shift" if uniform_equal else "dss"
    if method == "levmed" and not is_w1:
        raise ValueError("method='levmed' only applies to cost=1 (h(z) = |z|)")
    if method == "shift" and not uniform_equal:
        raise ValueError("method='shift' requires uniform weights (a = b = None) and n == m; got "
                         f"a {'given' if a is not None else 'None'}, b {'given' if b is not None else 'None'}, "
                         f"n = {n}, m = {m}. Use method='auto' or 'dss'.")
    _maybe_check_mass(nx, a, b, check_mass)
    idx = _index_dtype(nx, index_dtype, n, m)

    u, v = _wrap(nx, u), _wrap(nx, v)
    if method == "levmed":
        res = _levmed(nx, u, v, a, b, h, return_plan, uniform_equal)
    elif method == "shift":
        res = _uniform_shift(nx, u, v, h, return_plan)
    else:
        if n_iter is None:
            n_iter = _default_n_iter(nx, u)
            if a is None and b is None:
                n_iter = min(n_iter, math.lcm(n, m).bit_length() + 2)
        n_iter = int(n_iter)
        if n_iter < 1:
            raise ValueError(f"n_iter must be >= 1, got {n_iter}")
        res = _dss(nx, u, v, a, b, h, return_plan, n_iter)
    return _cast_plan(nx, res, idx)


def _wrap(nx, x):
    """Reduce to [0, 1); x % 1 rounds to 1.0 for tiny negative x, which maps to 0."""
    x = x % 1.0
    return nx.where(x >= 1.0, x - 1.0, x)


def _default_n_iter(nx, x):
    eps = nx.finfo_eps(nx.astype(x[..., :1], nx.acc_dtype(x)))
    return int(round(-math.log2(eps))) + 3


class _Sorted(NamedTuple):
    """Sorted supports and cumulative levels (u's top level set to b's total ``top``).

    The values ``us`` are (Bu, n) and ``vs`` (Bv, m), the levels ``ca`` (B, n) and ``cb`` (B, m) in the accumulation
    precision, and ``top`` (B, 1). ``vs_next`` is the next atom of the lifted v: ``vs[1], ..., vs[m - 1], vs[0] + 1``.
    """

    us: Array
    iu: Array
    ca: Array
    vs: Array
    vs_next: Array
    iv: Array
    cb: Array
    top: Array

    def detached(self, nx):
        sg = nx.stop_gradient
        return _Sorted(sg(self.us), self.iu, sg(self.ca), sg(self.vs), sg(self.vs_next), self.iv,
                       sg(self.cb), sg(self.top))


def _sorted_levels(nx, u, v, a, b):
    n, m = u.shape[-1], v.shape[-1]
    us, iu = nx.sort(u)
    vs, iv = nx.sort(v)
    ca = _cumulative_weights(nx, a, iu, us, n)
    cb = _cumulative_weights(nx, b, iv, vs, m)
    batch = _broadcast_shapes(*[tuple(x.shape[:-1]) for x in (us, vs, ca, cb)])
    ca = nx.broadcast_to(ca, batch + (n,))
    cb = nx.broadcast_to(cb, batch + (m,))
    top = cb[..., -1:]
    ca = nx.where(ca >= ca[..., -1:], ca + nx.stop_gradient(top - ca), ca)
    ca = nx.concat([nx.where(ca[..., :-1] > top, top, ca[..., :-1]), top])
    vs_next = nx.concat([vs[..., 1:], vs[..., :1] + 1.0])
    return _Sorted(us, iu, ca, vs, vs_next, iv, cb, top)


def _cut(nx, shift, top):
    """Split a (detached) level shift shift = f * top + r with 0 <= r < top (r = 0 without mass)."""
    f = nx.floor(shift / nx.where(top > 0.0, top, 1.0))
    r = shift - f * top
    over = r >= top
    f = nx.where(over, f + 1.0, f)
    r = nx.where(over | (r < 0.0), 0.0, r)
    return r, f


def _rotated_levels(nx, cb, wrapped, r, top):
    """Levels of the atoms of v after the cut at r: cb - r, or cb + M - r for the wrapped atoms; at most M."""
    lvl = cb + nx.where(wrapped, top - r, -r)
    return nx.where(lvl > top, top, lvl)


def _slopes(nx, S, r, f, h, left):
    """Right derivative dC+ (and left derivative dC- if ``left``) of C at the cut (r, f).

    Increasing s moves every jump of the rotated v quantile function (at
    level L_j, from lifted value y_j to y_next_j) to the left, so
    dC+ = sum_j h(Qu(L_j-) - y_next_j) - h(Qu(L_j-) - y_j) and dC- is the same
    sum with Qu(L_j+) (Delon et al. eqs. 6.3/6.4 for general h). Qu(M+) wraps
    to u_0 + 1.
    """
    n = S.us.shape[-1]
    wrapped = S.cb <= r
    lvl = _rotated_levels(nx, S.cb, wrapped, r, S.top)
    period = nx.astype(f, nx.dtype(S.vs))
    period = nx.where(wrapped, period + 1.0, period)

    def jump(q):
        q = q - period
        return nx.sum(h(q - S.vs_next) - h(q - S.vs))

    right = jump(nx.take(S.us, nx.clip_max(nx.searchsorted(S.ca, lvl, side="left"), n - 1)))
    if not left:
        return right, None
    k = nx.searchsorted(S.ca, lvl, side="right")
    return right, jump(nx.where(k >= n, S.us[..., :1] + 1.0, nx.take(S.us, nx.clip_max(k, n - 1))))


def _rotated_v(nx, S, r, f):
    """v after the cut (r, f), m + 1 entries in increasing order: ``(first atom, atoms, lifted values, levels)``."""
    m = S.vs.shape[-1]
    j0 = nx.sum(nx.astype(S.cb <= r, nx.dtype(S.iv)))[..., None]
    q = _iota(nx, m + 1, S.iv) + j0
    jq = q % m
    wrapped = q >= m
    lvl = _rotated_levels(nx, nx.take(S.cb, jq), wrapped, r, S.top)
    vdt = nx.dtype(S.vs)
    return j0, jq, nx.take(S.vs, jq) + (nx.astype(f, vdt) + nx.astype(wrapped, vdt)), lvl


def _cost_at(nx, S, r, f, h, want_plan):
    """C at the cut (r, f) via the line merge with the rotated v sequence (m + 1 entries).

    The last entry of v always has an empty interval, because its mass is carried by the entries of u paired with it, so
    the plan leaves it out and has n + m entries, as on the line.
    """
    _, jq, y, lvl = _rotated_v(nx, S, r, f)
    cost, plan = _merge_cost_plan(nx, S.us, S.iu, S.ca, y, nx.take(S.iv, jq), lvl, h, want_plan)
    if plan is not None:
        n, m = S.us.shape[-1], S.vs.shape[-1]
        plan = Plan1D(plan.i[..., :-1], plan.j[..., :-1], plan.w[..., :-1], n, m)
    return cost, plan


def _dss(nx, u, v, a, b, h, want_plan, n_iter):
    S = _sorted_levels(nx, u, v, *(None if w is None else nx.stop_gradient(w) for w in (a, b)))
    D = S.detached(nx)
    lo, hi = _bracket(nx, D, h, n_iter)
    r, f = _optimal_cut(nx, D, lo, hi)
    cost, plan = _cost_at(nx, S, r, f, h, want_plan)
    if any(w is not None and nx.tracks_gradient(w) for w in (a, b)):
        cost = cost + _zero_with_weight_gradient(nx, S, a, b, cost, *_potentials(nx, S, lo, hi, h))
    return Solve1DResult(cost, plan, nx.astype((f * D.top + r)[..., 0], nx.dtype(cost)))


def _optimal_cut(nx, S, lo, hi):
    """The minimizer ``r + f top`` in the bracket. It is a kink of the cost: the one closest to the middle."""
    r, f = _cut(nx, 0.5 * (lo + hi), S.top)
    return _cut(nx, f * S.top + _nearest_kink(nx, S, r), S.top)


def _bracket(nx, S, h, n_iter):
    """``(lo, hi)`` around the optimal cut, with dC+(lo) < 0 <= dC+(hi), by bisection."""
    def body(_, bracket):
        lo, hi = bracket
        mid = 0.5 * (lo + hi)
        right, _ = _slopes(nx, S, *_cut(nx, mid, S.top), h, left=False)
        decreasing = (right < 0.0)[..., None]
        return nx.where(decreasing, mid, lo), nx.where(decreasing, hi, mid)

    return nx.fori_loop(n_iter, body, (-S.top, S.top))


def _nearest_kink(nx, S, r):
    """The kink of C closest to the cut r.

    At a kink a jump level of the rotated v (cb_j - r, or cb_j + M - r if
    wrapped) meets a u level ca_i, including level 0 (the seam, same as M):
    the kink is cb_j (+ M) - ca_i for the jump level closest to a u level.
    """
    n = S.ca.shape[-1]
    wrapped = S.cb <= r
    lvl = _rotated_levels(nx, S.cb, wrapped, r, S.top)
    zero = nx.zeros(tuple(S.ca.shape[:-1]) + (1,), like=S.ca)
    ca0 = nx.concat([zero, S.ca])
    k = nx.clip_max(nx.searchsorted(ca0, lvl, side="left"), n)
    km = nx.where(k > 0, k - 1, k)
    up, down = nx.take(ca0, k) - lvl, lvl - nx.take(ca0, km)
    lower = down < up
    j = nx.argmin(nx.where(lower, down, up))[..., None]
    i = nx.take(nx.where(lower, km, k), j)
    wrap_j = nx.astype(nx.take(wrapped, j), nx.dtype(S.cb))
    return nx.take(S.cb, j) + wrap_j * S.top - nx.take(ca0, i)


def _potentials(nx, S, lo, hi, h):
    """Optimal dual potentials ``(phi, psi)`` of the sorted atoms, each up to a constant.

    The coupling at a cut s, repeated with period 1, is a monotone
    staircase of pairs (u_i, v_j). Potentials that are tight on it,
    phi_i + psi_j = h(u_i - v_j), are feasible on the whole lifted line, but
    psi (and -phi) grows by dC+(s) at each turn. The bisection ends with
    dC+(lo) < 0 <= dC+(hi), so a convex combination of the potentials at the
    two cuts is periodic, hence feasible on the circle. It is tight on the
    optimal coupling up to a mass hi - lo, the resolution of the cut.
    """
    acc = nx.dtype(S.ca)
    margin = 16.0 * nx.finfo_eps(S.ca) * S.top
    lo, hi = lo - margin, hi + margin
    dphi_lo, dpsi_lo = (nx.astype(d, acc) for d in _potential_steps(nx, S, *_cut(nx, lo, S.top), h))
    dphi_hi, dpsi_hi = (nx.astype(d, acc) for d in _potential_steps(nx, S, *_cut(nx, hi, S.top), h))
    slope_lo, slope_hi = nx.sum(dpsi_lo)[..., None], nx.sum(dpsi_hi)[..., None]
    rise = slope_hi - slope_lo
    t = nx.where(rise > 0.0, -slope_lo / nx.where(rise > 0.0, rise, 1.0), 0.0)
    t = nx.where(t < 0.0, 0.0, nx.where(t > 1.0, 1.0, t))
    dphi, dpsi = dphi_lo + t * (dphi_hi - dphi_lo), dpsi_lo + t * (dpsi_hi - dpsi_lo)
    return nx.cumsum(dphi) - dphi, nx.cumsum(dpsi) - dpsi


def dual_potentials(nx, u, v, a, b, h):
    """Optimal dual potentials (..., n), (..., m) on the circle, with ``sum a f = sum b g``, for weights of sum 1."""
    S = _sorted_levels(nx, _wrap(nx, u), _wrap(nx, v), a, b).detached(nx)
    lo, hi = _bracket(nx, S, h, _default_n_iter(nx, u))
    f, g = _potentials(nx, S, lo, hi, h)
    r, k = _optimal_cut(nx, S, lo, hi)
    cost = nx.astype(_cost_at(nx, S, r, k, h, False)[0], nx.dtype(f))[..., None]
    f = f + (0.5 * cost - _level_mean(nx, f, S.ca))
    g = g + (0.5 * cost - _level_mean(nx, g, S.cb))
    return nx.take(f, nx.sort(S.iu)[1]), nx.take(g, nx.sort(S.iv)[1])


def _potential_steps(nx, S, r, f, h):
    """``(phi_{i+1} - phi_i, psi_{j+1} - psi_j)`` along the staircase of the cut (r, f); the last ones close the turn.

    Where a level of u meets a level of v, v jumps first, as in dC+.
    """
    n, m = S.us.shape[-1], S.vs.shape[-1]
    j0, _, y, lvl = _rotated_v(nx, S, r, f)
    q = nx.take(S.us, nx.clip_max(nx.searchsorted(S.ca, lvl[..., :m], side="left"), n - 1))
    dpsi = h(q - y[..., 1:]) - h(q - y[..., :-1])
    dpsi = nx.take(dpsi, (_iota(nx, m, S.iv) - j0) % m)
    y = nx.take(y, nx.clip_max(nx.searchsorted(lvl, S.ca, side="right"), m))
    us_next = nx.concat([S.us[..., 1:], S.us[..., :1] + 1.0])
    return h(us_next - y) - h(S.us - y), dpsi


def _zero_with_weight_gradient(nx, S, a, b, cost, phi, psi):
    """0, with derivative ``sum phi da + sum psi db``.

    The constants of the potentials are fixed by phi = 0 at the last atom and sum a phi + sum b psi = cost.
    """
    acc = nx.dtype(S.ca)

    def ordered(w, idx, k):
        return _uniform(nx, k, S.ca) if w is None else nx.take(nx.astype(w, acc), idx)

    a, b = ordered(a, S.iu, phi.shape[-1]), ordered(b, S.iv, psi.shape[-1])
    a0, b0 = nx.stop_gradient(a), nx.stop_gradient(b)
    phi = phi - phi[..., -1:]
    rest = nx.astype(cost, acc) - nx.sum(a0 * phi) - nx.sum(b0 * psi)
    psi = psi + (rest / S.top[..., 0])[..., None]
    return nx.astype(nx.sum(phi * (a - a0)) + nx.sum(psi * (b - b0)), nx.dtype(cost))


def _uniform_shift(nx, u, v, h, want_plan, k=None):
    """Uniform weights, n == m: cost and plan of the cyclic shift k (..., 1), the optimal one if None.

    C(k) = mean_i h(us_i - y_{i+k}) with the lifted sequence y_q = vs_{q mod n} + floor(q / n).
    """
    n = u.shape[-1]
    us, iu = nx.sort(u)
    vs, iv = nx.sort(v)
    batch = _broadcast_shapes(tuple(us.shape[:-1]), tuple(vs.shape[:-1]))
    if k is None:
        k = _optimal_shift(nx, nx.stop_gradient(us), nx.stop_gradient(vs), h, nx.full(batch + (1,), n, like=iu))
    i = _iota(nx, n, iu)
    cost = nx.mean(h(us - nx.take(_lifted(nx, vs), i + n + k)))
    plan = None
    if want_plan:
        plan = _matching_plan(nx, iu, nx.take(iv, (i + k) % n), n, us)
    return Solve1DResult(cost, plan, nx.astype(k[..., 0], nx.dtype(vs)) / float(n))


def _lifted(nx, vs):
    """The lifted sequence y_q for q = -n .. 2n, stored at q + n."""
    return nx.concat([vs - 1.0, vs, vs + 1.0, vs[..., :1] + 2.0])


def _optimal_shift(nx, us, vs, h, n_max):
    """Minimizer k (..., 1) of C(k) over [-n, n] by integer bisection: C is convex in k (``n_max`` = n, batched)."""
    n = us.shape[-1]
    y, i = _lifted(nx, vs), _iota(nx, n + 1, n_max) + n

    def body(_, bracket):
        lo, hi = bracket
        mid = (lo + hi) // 2
        ys = nx.take(y, i + mid)
        slope = nx.mean(h(us - ys[..., 1:]) - h(us - ys[..., :-1]))[..., None]
        active, down = lo < hi, slope < 0.0
        return nx.where(active & down, mid + 1, lo), nx.where(active & ~down, mid, hi)

    return nx.fori_loop((2 * n).bit_length(), body, (-n_max, n_max))[0]


def _levmed(nx, u, v, a, b, h, want_plan, uniform_equal):
    """W1 = int_0^1 |F_u - F_v - c| dx, c a weighted median of F_u - F_v (Lebesgue weights)."""
    n, m = u.shape[-1], v.shape[-1]
    acc = nx.acc_dtype(u)
    like = nx.astype(u, acc)
    wa = _uniform(nx, n, like) if a is None else nx.astype(a, acc)
    wb = _uniform(nx, m, like) if b is None else nx.astype(b, acc)
    batch = _broadcast_shapes(tuple(u.shape[:-1]), tuple(v.shape[:-1]),
                              tuple(wa.shape[:-1]), tuple(wb.shape[:-1]))
    x = nx.concat([nx.broadcast_to(u, batch + (n,)), nx.broadcast_to(v, batch + (m,))])
    w = nx.concat([nx.broadcast_to(wa, batch + (n,)), nx.broadcast_to(-wb, batch + (m,))])
    xs, ix = nx.sort(x)
    d = nx.cumsum(nx.take(w, ix))
    gap = nx.concat([xs[..., 1:] - xs[..., :-1], (1.0 - xs[..., -1:]) + xs[..., :1]])

    _, idd = nx.sort(nx.stop_gradient(d))
    cw = nx.cumsum(nx.take(nx.astype(nx.stop_gradient(gap), acc), idd))
    k = nx.clip_max(nx.searchsorted(cw, 0.5 * cw[..., -1:], side="left"), n + m - 1)
    c = nx.stop_gradient(nx.take(d, nx.take(idd, k)))
    at_c = nx.where(nx.stop_gradient(d) == c, nx.astype(nx.stop_gradient(gap), acc), 0.0)
    c = c + nx.sum(at_c * (d - nx.stop_gradient(d)))[..., None] / nx.sum(at_c)[..., None]
    cost = nx.sum(gap * nx.astype(abs(d - c), nx.dtype(xs)))
    shift = -nx.stop_gradient(c)

    plan = None
    if want_plan:
        if uniform_equal:
            kk = nx.astype(nx.floor(shift * float(n) + 0.5), nx.dtype(ix))
            plan = _uniform_shift(nx, u, v, h, True, k=kk).plan
        else:
            S = _sorted_levels(nx, u, v, a, b)
            r, f = _cut(nx, shift, nx.stop_gradient(S.top))
            plan = _cost_at(nx, S, r, f, h, True)[1]
    return Solve1DResult(cost, plan, nx.astype(shift[..., 0], nx.dtype(cost)))


def semidiscrete_w2_uniform_circle(u: Array, a: Array | None = None) -> Array:
    """Squared W_2 on the circle between the points u, in fractions of a turn, and the uniform measure.

    Closed form (Bonet et al. 2023)
    with x sorted in [0, 1) and cumulative weights C_i:

        sum a x^2 - (sum a x)^2 + sum a x (1 - a - 2 C_{i-1}) + 1/12,

    computed as the variance of ``x_i - C_{i-1} - a_i / 2`` plus ``sum a^3 / 12``, which loses no digits.

    ``a`` must sum to 1 (uniform if None). Shapes (..., n) -> (...,).

    References
    ----------
    C. Bonet, P. Berg, N. Courty, F. Septier, L. Drumetz, M.-T. Pham. Spherical sliced-Wasserstein. ICLR
    2023.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> round(float(st.semidiscrete_w2_uniform_circle(np.array([0.3]))), 3)           # 1 / 12
    0.083
    >>> round(float(st.semidiscrete_w2_uniform_circle(np.array([0.3, 0.8]))), 3)      # 1 / 48
    0.021
    """
    nx = get_backend(u, a)
    u = _as_float(nx, u)
    _check_points(nx, u, "u")
    if u.shape[-1] == 0:
        raise ValueError(f"u must not be empty, got shape {tuple(u.shape)}")
    _check_turns(nx, u)
    u = _wrap(nx, u)
    a = _prepare_weights(nx, a, u, "a")
    n = u.shape[-1]
    _maybe_check_mass(nx, a, None, None)
    us, iu = nx.sort(u)
    acc = nx.acc_dtype(us)
    x = nx.astype(us, acc)
    cdf = _cumulative_weights(nx, a, iu, us, n)
    w = nx.full(tuple(cdf.shape), 1.0 / n, like=cdf) if a is None else nx.take(nx.astype(a, acc), iu)
    gap = x - (cdf - 0.5 * w)
    gap = gap - nx.sum(w * gap)[..., None]
    out = nx.sum(w * gap * gap) + nx.sum(w * w * w) / 12.0
    return nx.astype(out, nx.dtype(us))


class CircleSolver:
    """1D OT on the circle [0, 1) with cost h(geodesic distance), h convex and even.

    ``method``, ``n_iter`` and ``index_dtype`` are those of :func:`~sliced_transport.solve_circle`.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> u, v = np.array([350.0, 90.0]) / 360, np.array([126.0, 26.0]) / 360      # degrees to turns
    >>> round(float(st.CircleSolver(cost=2).solve(u, v).cost), 3)      # 36 degrees are 0.1 turn
    0.01
    """

    topology = "circle"

    def __init__(self, cost=2.0, method="auto", n_iter=None, index_dtype: str | None = None):
        if method not in _METHODS:
            raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
        self.cost = as_convex_cost(cost, "the circle solver")
        self.method = method
        self.n_iter = n_iter
        self.index_dtype = index_dtype

    def plan_capacity(self, n: int, m: int, uniform_equal: bool = False) -> int:
        return n if uniform_equal and n == m and self.method != "dss" else n + m

    def solve(self, u, v, a=None, b=None, *, return_plan=False, check_mass=None):
        return solve_circle(u, v, a, b, cost=self.cost, return_plan=return_plan,
                            method=self.method, n_iter=self.n_iter, check_mass=check_mass,
                            index_dtype=self.index_dtype)

    def quantile(self, x, t, w=None):
        """Line quantile of the coordinates reduced to [0, 1)."""
        nx = get_backend(x, t, w)
        return _line_quantile(_wrap(nx, _as_float(nx, x)), t, w)

    def __repr__(self):
        return f"CircleSolver(cost={self.cost!r}, method={self.method!r})"


class LinearCircleSolver:
    """Linear circular optimal transport (LCOT): the circle cut at the shift given by the means, without a search.

    Each measure is described by its optimal displacement from the uniform measure of the circle, and the cost is
    ``int |T_u(t) - T_v(t)|^p dt`` with the geodesic distance between the two displaced points. The uniform measure
    is matched to a measure with a level shift that only depends on the mean of its coordinates in [0, 1), so the
    cost is the one of the cut ``sum(a * u) - sum(b * v)``. It is computed exactly, for any weights.

    Parameters
    ----------
    cost : float or convex function
        Exponent p, or an even convex function h of the geodesic distance.
    index_dtype : {None, "int32", "int64"}
        Type of the plan indices, as in :func:`solve_circle`.

    References
    ----------
    R. Diaz Martin, I. Medri, Y. Bai, X. Liu, K. Yan, G. K. Rohde, S. Kolouri. LCOT: Linear circular optimal
    transport. ICLR 2024, arXiv:2310.06002.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> u, v = np.array([0.0, 0.5]), np.array([0.25, 0.75])
    >>> round(float(st.LinearCircleSolver(cost=1).solve(u, v).cost), 3)        # a quarter of a turn
    0.25
    """

    topology = "circle"

    def __init__(self, cost=2.0, index_dtype: str | None = None):
        self.cost = as_convex_cost(cost, "the linear circle solver")
        self.index_dtype = index_dtype

    def plan_capacity(self, n: int, m: int, uniform_equal: bool = False) -> int:
        return n + m

    def solve(self, u, v, a=None, b=None, *, return_plan=False, check_mass=None):
        """Cost, and the monotone coupling of the cut if ``return_plan``."""
        nx = get_backend(u, v, a, b)
        u, v, a, b = _prepare_inputs(nx, u, v, a, b)
        _check_turns(nx, u, v)
        _maybe_check_mass(nx, a, b, check_mass)
        _even_cost(nx, self.cost, u, "the linear circle solver")
        S = _sorted_levels(nx, _wrap(nx, u), _wrap(nx, v), a, b)
        shift = S.top * (_level_mean(nx, S.us, S.ca) - _level_mean(nx, S.vs, S.cb))
        r, f = _cut(nx, shift, S.top)
        f = nx.stop_gradient(f)

        def geodesic(z):
            return self.cost(z - nx.stop_gradient(nx.floor(z + 0.5)))

        cost, plan = _cost_at(nx, S, r, f, geodesic, return_plan)
        idx = _index_dtype(nx, self.index_dtype, u.shape[-1], v.shape[-1])
        shift = nx.astype(nx.stop_gradient(shift)[..., 0], nx.dtype(cost))
        return _cast_plan(nx, Solve1DResult(cost, plan, shift), idx)

    quantile = CircleSolver.quantile

    def __repr__(self):
        return f"LinearCircleSolver(cost={self.cost!r})"


def _even_cost(nx, cost, u, where):
    """``cost`` as a convex cost of the circle; a function that is not even is refused."""
    h = as_convex_cost(cost, where)
    if isinstance(h, Convex) and nx.can_check(u) and nx.can_check(nx.stop_gradient(u)):
        h.check_even(nx, nx.stop_gradient(u))
    return h


def _level_mean(nx, xs, levels):
    """Mean (..., 1) of the sorted atoms ``xs`` with cumulative levels ``levels`` (0 without mass)."""
    w, top = nx.concat([levels[..., :1], levels[..., 1:] - levels[..., :-1]]), levels[..., -1]
    return (nx.sum(w * nx.astype(xs, nx.dtype(levels))) / nx.where(top > 0.0, top, 1.0))[..., None]
