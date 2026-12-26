# SPDX-License-Identifier: MIT
"""Building blocks shared by the 1D solvers (line, circle).

Everything here is written against the backend op set (``sliced_transport.backends``):
points on the last axis, leading axes are batch axes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..backends import get_backend
from ..backends._numpy import _mixed_seed
from ..backends.checks import broadcast_shapes as _broadcast_shapes

Array = Any


@dataclass(frozen=True, eq=False)
class Plan1D:
    """Batch of 1D couplings in COO form: mass ``w[..., k]`` moves from ``u[i[..., k]]`` to ``v[j[..., k]]``.

    Parameters
    ----------
    i, j : integer arrays (..., K)
        Source indices into ``u`` (``0 <= i < n``) and target indices into
        ``v`` (``0 <= j < m``).
    w : float array (..., K)
        Mass of each entry (no gradient). Each batch row sums to the transported mass.
    n, m : int
        Number of source and target points.

    Notes
    -----
    Layout. Leading axes are batch axes (the L projections in the sliced
    pipeline); the last axis holds K entries per problem. K is static given
    the input shapes, so plans are jit-friendly:

    - no weights and ``n == m`` (line, and circle except
      ``method="dss"``): ``K = n``, entry k couples the k-th smallest ``u``
      with its matched ``v`` (on the line the k-th smallest ``v``); every
      entry has mass ``1 / n``;
    - otherwise ``K = n + m``: entries ``0 .. n-1`` belong to the ``u``
      atoms in increasing order of ``u`` and entries ``n .. n+m-1`` to the
      ``v`` atoms in increasing order of ``v`` (on the circle, starting at
      the cut). Each entry carries the mass
      of one interval of the merged cumulative levels.

    Quantile estimators and unbalanced solvers always use ``K = n + m``, partial solvers ``K = min(n, m)`` (see
    :class:`~sliced_transport.PartialLineSolver`).

    Entries are not sorted by ``(i, j)``, a pair may appear twice, and
    entries may have zero mass (ties of cumulative levels, zero weights):
    this is padding, always with in-range indices, so scatter-adds over all K
    entries are safe. :meth:`to_dense` sums duplicates.

    Indices are int64 by default (int32 for jax without x64); pass
    ``index_dtype="int32"`` to the solvers or to
    :func:`~sliced_transport.sliced_plan` to halve their memory.

    Indexing a batched plan selects batch rows: ``plan[l]`` is the
    :class:`Plan1D` of projection l and ``plan[2:5]`` a sub-batch (the K axis is
    never indexed).

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> plan = st.solve_line(np.array([0.0, 4, 1]), np.array([3.0, 2, 9]), return_plan=True).plan
    >>> plan.i.tolist(), plan.j.tolist(), plan.w.shape                   # u[i[k]] goes to v[j[k]]
    ([0, 2, 1], [1, 0, 2], (3,))
    """

    i: Array
    j: Array
    w: Array
    n: int
    m: int

    @property
    def batch_shape(self) -> tuple:
        """Shape of the leading (batch) axes, ``()`` for a single plan."""
        return _broadcast_shapes(tuple(self.i.shape[:-1]), tuple(self.j.shape[:-1]), tuple(self.w.shape[:-1]))

    def __bool__(self) -> bool:
        return True

    def __len__(self) -> int:
        batch = self.batch_shape
        if not batch:
            raise TypeError("len() of an unbatched Plan1D")
        return batch[0]

    def __iter__(self):
        for l in range(len(self)):
            yield self[l]

    def __getitem__(self, index) -> Plan1D:
        """Select batch rows (ints, slices, integer or boolean arrays); the K axis is kept."""
        key = index if isinstance(index, tuple) else (index,)
        if any(k is None or k is Ellipsis for k in key):
            raise IndexError("Plan1D indexing selects batch rows only; None and ... are not supported")
        batch = self.batch_shape
        if len(key) > len(batch):
            raise IndexError(f"too many indices for a Plan1D with batch shape {batch}")
        nx = get_backend(self.w)
        shape = batch + (self.i.shape[-1],)
        i, j, w = (nx.broadcast_to(x, shape) for x in (self.i, self.j, self.w))
        return Plan1D(i[index], j[index], w[index], self.n, self.m)

    def to_dense(self) -> Array:
        """Dense coupling of shape (..., n, m), duplicates summed."""
        nx, batch = get_backend(self.w), self.batch_shape
        i, j, w = (nx.broadcast_to(z, batch + (self.i.shape[-1],)) for z in (self.i, self.j, self.w))
        return nx.scatter_add_2d(batch + (self.n, self.m), i, j, w)

    def barycentric(self, values: Array, *, transpose: bool = False) -> Array:
        """Barycentric projection of the coupling, without building the dense plan.

        ``T_i = sum_j P_ij values_j / a_i`` with ``a_i = sum_j P_ij`` (scatter-add
        over the K entries); with ``transpose=True``,
        ``S_j = sum_i P_ij values_i / b_j``.

        Parameters
        ----------
        values : array (m, ...) or (n, ...) with ``transpose=True``
            Values attached to the target (source) points, e.g. their
            coordinates; shared by all batch rows. Differentiable.
        transpose : bool
            Map target points to source points instead.

        Returns
        -------
        array
            Shape ``batch_shape + (n,) + values.shape[1:]`` (``m`` instead of
            ``n`` with ``transpose=True``). Rows of zero mass are 0.
        """
        return _barycentric(get_backend(self.w, values), self.i, self.j, self.w, self.n, self.m, values,
                            transpose)


@dataclass(frozen=True, eq=False)
class Solve1DResult:
    """Result of a 1D solver (:func:`~sliced_transport.solve_line`, :func:`~sliced_transport.solve_circle`).

    Parameters
    ----------
    cost : array (...,)
        Optimal transport cost per batch row, e.g. ``W_p^p`` for ``cost=p``.
        Differentiable with respect to the points and the weights.
    plan : Plan1D or None
        Optimal coupling (batch shape ``...``), only with ``return_plan=True``.
    shift : array (...,) or None
        Circle only (``None`` on the line): the optimal cut s*, a level
        shift in units of mass, between -M and M with M the total mass. The
        coupling matches level t of ``u`` with level ``t + s*`` of the
        periodically lifted ``v``. With ``method="shift"`` it is ``k / n`` for
        the optimal integer cyclic shift k. No gradient.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> result = st.solve_line(np.array([0.0, 2.0]), np.array([1.0, 1.0, 3.0]), return_plan=True)
    >>> round(float(result.cost), 3), result.plan.to_dense().shape       # every point moves by 1
    (1.0, (2, 3))
    """

    cost: Array
    plan: Plan1D | Any = None
    shift: Array = None


def _check_object(obj, name, example):
    """Refuse a class or a name where an object is needed."""
    if isinstance(obj, (str, type)):
        raise TypeError(f"{name} must be an object such as {example}, got {obj!r}")
    return obj


def _as_float(nx, x, like=None):
    x = nx.asarray(x) if like is None else nx.asarray(x, like=like)
    if not nx.is_floating(x):
        return nx.to_float(x)
    return nx.single(x) if nx.finfo_eps(x) > 1e-4 else x


def _cast_like(nx, x, like):
    """``x`` with the dtype and device of the floating array ``like``."""
    return nx.astype(_as_float(nx, x, like=like), nx.dtype(like))


def _check_host(nx, name, *arrays):
    """Refuse arrays whose values cannot be read, as inside ``jax.jit``; ``jax.grad`` alone is fine."""
    if not all(nx.is_concrete(nx.stop_gradient(x)) for x in arrays if x is not None):
        raise ValueError(f"{name} needs the values of the arrays: it is not supported inside jax.jit, jax.vmap "
                         "or torch.compile")


_OBJECTIVES = ("regularized", "transport")


def _check_objective(objective):
    if objective not in _OBJECTIVES:
        raise ValueError(f"objective must be one of {_OBJECTIVES}, got {objective!r}")
    return objective


def _host(nx, x):
    """The values as a float64 NumPy array, without gradient."""
    return np.asarray(nx.to_numpy(nx.stop_gradient(x)), np.float64)


def _host_sorted(x):
    """``(sorted rows, order)`` of the projected points x (L, n) of the solvers that run in NumPy."""
    if not np.isfinite(x).all():
        raise ValueError("the projected points contain NaN or infinite values")
    return get_backend(x).sort(x)


def _shape_hint(X, Y):
    """What to change in clouds X and Y of wrong shapes, to end an error message."""
    dims = len(X.shape), len(Y.shape)
    if 0 in dims:
        return ": each must be an array with one point per row, not a number or None"
    if dims in ((1, 2), (2, 1)) and X.shape[-1] == Y.shape[-1]:
        return ": a single point is a cloud with one row, pass x[None]"
    if 1 in dims:
        return ": for 1D data use solve_line, or pass x[:, None]"
    if X.shape[-1] != Y.shape[-1]:
        return (": one point per row, and the same number of columns. Transpose a cloud whose points are the columns; "
                "for clouds in different dimensions, see sliced_gromov_wasserstein")
    return ""


def _prepare_clouds(X, Y, *others):
    """``(nx, X, Y)`` for clouds (n, d) and (m, d): floats of X's dtype, on the backend of all the arrays."""
    nx = get_backend(X, Y, *others)
    X = _as_float(nx, X)
    Y = _cast_like(nx, Y, X)
    if len(X.shape) != 2 or len(Y.shape) != 2 or X.shape[-1] != Y.shape[-1] or 0 in tuple(X.shape) + tuple(Y.shape):
        raise ValueError("X and Y must have shapes (n, d) and (m, d) and not be empty, "
                         f"got {tuple(X.shape)}, {tuple(Y.shape)}{_shape_hint(X, Y)}")
    return nx, X, Y


def _prepare_weights(nx, w, x, name):
    if w is None:
        return None
    w = _cast_like(nx, w, x)
    if len(w.shape) == 0:
        raise ValueError(f"{name} must be an array of weights, one per point; got a number. "
                         "Pass the other options by name")
    if w.shape[-1] != x.shape[-1]:
        hint = ""
        if len(w.shape) == 2 and w.shape[-1] == 1:
            hint = "; for a column of weights, pass w[:, 0]"
        elif len(w.shape) > 1 and math.prod(w.shape) == x.shape[-1]:
            hint = "; for one weight per point, pass w.reshape(-1)"
        raise ValueError(f"{name}: got {w.shape[-1]} weights for {x.shape[-1]} points{hint}")
    return w


def _readable(nx, X):
    """The values as a NumPy array if they may be checked (see :class:`check_values`), else None."""
    if not nx.can_check(X):
        return None
    values = X.detach() if hasattr(X, "detach") else X
    return nx.to_numpy(values) if nx.can_check(values) else None


def _none_if_equal(nx, w):
    """Weights (n,), or None if they are equal up to rounding: uniform weights use the exact levels k / n."""
    if w is None or nx.tracks_gradient(w):
        return w
    values = _readable(nx, w)
    equal = values is not None and np.ptp(values) <= 4 * np.finfo(values.dtype).eps * values.max()
    return None if equal else w


def _first_row(bad, name):
    """Where the first True of ``bad`` (..., n) is, for an error message."""
    *cloud, row = np.argwhere(bad)[0]
    return f"row {row} of {name}" + (f" (cloud {', '.join(map(str, cloud))})" if cloud else "")


def _factors(factors, kind):
    """The list of (object, dimension) of a point made of several components."""
    try:
        return [(piece, int(D)) for piece, D in factors]
    except (TypeError, ValueError):
        raise TypeError(f"factors must be a list of pairs ({kind}, dimension), one per component, "
                        f"got {factors!r}") from None


def _check_factors(factors, nx, X, name):
    """Check every component of the points with its own ``check_points``."""
    k = 0
    for piece, D in factors:
        if hasattr(piece, "check_points"):
            piece.check_points(nx, X[..., k:k + D], f"{name}[:, {k}:{k + D}]")
        k += D


def _check_ball_points(nx, X, name, curvature):
    """Refuse points on or outside the Poincare ball."""
    values = _readable(nx, X)
    if values is None:
        return
    norms, radius = np.linalg.norm(values, axis=-1), (-curvature) ** -0.5
    if (norms >= radius).any():
        raise ValueError(f"{_first_row(norms >= radius, name)} is outside the Poincare ball: its norm is "
                         f"{norms[norms >= radius][0]:.6g}, and it must be below {radius:.6g}")
    edge = 1 + curvature * (values**2).sum(-1) <= 4 * np.finfo(values.dtype).eps
    if edge.any():
        raise ValueError(f"{_first_row(edge, name)} is too close to the boundary of the Poincare ball "
                         f"for {values.dtype}")


def _check_hyperboloid_points(nx, X, name, curvature):
    """Refuse points off the hyperboloid ``-x_0^2 + |x_s|^2 = 1 / curvature``, ``x_0 > 0``."""
    values = _readable(nx, X)
    if values is None:
        return
    time2 = values[..., 0] ** 2
    gap = abs((values[..., 1:] ** 2).sum(-1) - time2 - 1 / curvature)
    bad = (values[..., 0] <= 0) | (gap > 1e-2 / -curvature + 1e-5 * time2)
    if bad.any():
        raise ValueError(f"{_first_row(bad, name)} is not on the hyperboloid -x_0^2 + |x_s|^2 = {1 / curvature:.4g} "
                         "with x_0 > 0")


def _check_sphere_points(nx, X, name):
    """Refuse points off the unit sphere, which the angles would hide."""
    values = _readable(nx, X)
    if values is None:
        return
    norms = np.linalg.norm(values, axis=-1)
    if X.shape[-1] == 2 and norms.max() > 2:
        raise ValueError(f"the points of {name} must be unit vectors. If the columns are latitude and longitude, "
                         "convert them to radians, then to rows (cos(lat) cos(lon), cos(lat) sin(lon), sin(lat))")
    if abs(norms - 1).max() > 1e-2:
        raise ValueError(f"the points of {name} must be on the unit sphere, got norms from {norms.min():.3g} to "
                         f"{norms.max():.3g}; divide each row by its norm")


def _check_points(nx, X, name):
    """Refuse NaN and infinite points, if the values may be checked."""
    values = _readable(nx, X)
    if values is None:
        return
    finite = np.isfinite(values)
    if not finite.all():
        *cloud, row = np.argwhere(~finite)[0, :-1] if finite.ndim > 1 else [None]
        where = f" of cloud {', '.join(map(str, cloud))}" if cloud else ""
        rows = "" if row is None else f": the first is in row {row}{where}"
        raise ValueError(f"{name} contains NaN or infinite values{rows}")


def _as_seed(nx, rng):
    """An integer below 2^63 from an integer ``rng``, a generator or a JAX key (None: the global generator)."""
    if isinstance(rng, (int, np.integer)):
        return _mixed_seed(rng) >> 1
    if hasattr(rng, "shape"):
        nx = get_backend(rng)
    return int(rng.integers(2**63 - 1)) if isinstance(rng, np.random.Generator) else nx.draw_seed(rng)


def _check_rows(nx, X, d, name):
    """Refuse arrays that are not finite points (n, d)."""
    if len(X.shape) != 2 or X.shape[1] != d:
        raise ValueError(f"expected points of shape (n, {d}), got {tuple(X.shape)}")
    _check_points(nx, X, name)


def _check_line(projection, what):
    """Refuse a projection on the circle; ``what`` starts the message, e.g. "a sketch needs"."""
    if getattr(projection, "topology", "line") != "line":
        raise ValueError(f"{what} a projection on the line, got {projection!r}")


def _uniform(nx, n, like):
    """The weights 1 / n of n points."""
    return nx.full((n,), 1.0 / n, like=like)


def _unit_rows(nx, v):
    """The vectors v (..., d) divided by their norm."""
    return v / nx.sum(v * v)[..., None] ** 0.5


def _prepare_measure(nx, X, w, name):
    """Checked weights of the points X (n, d), normalized to sum to 1, or None. Needs the values of the arrays."""
    if not np.isfinite(nx.to_numpy(X)).all():
        raise ValueError(f"the points of {name} contain NaN or infinite values")
    if w is None:
        return None
    w = nx.stop_gradient(_prepare_weights(nx, w, X[:, 0], f"the weights of {name}"))
    values = nx.to_numpy(w)
    if values.ndim != 1 or not (np.isfinite(values).all() and (values >= 0).all() and values.sum() > 0):
        raise ValueError(f"the weights of {name} must be a vector of nonnegative numbers with a positive sum")
    return w / nx.sum(w)


def _check_last_axis(u, v):
    """Refuse u (..., n) and v (..., m) whose batch axes do not broadcast: often clouds with one point per row."""
    for i, j in zip(u.shape[-2::-1], v.shape[-2::-1]):
        if 1 != i != j != 1:
            raise ValueError(f"the points are on the last axis, got shapes {tuple(u.shape)} and {tuple(v.shape)}: "
                             "for one column, pass x[:, 0]; for clouds with one point per row, use a sliced distance "
                             "such as sliced_wasserstein")


def _prepare_inputs(nx, u, v, a, b):
    """Float arrays u, v (v on u's device) and weights cast to the points' dtypes."""
    u = _as_float(nx, u)
    v = _as_float(nx, v, like=u)
    if len(u.shape) == 0 or len(v.shape) == 0:
        raise ValueError("u and v must be arrays of points, got a number")
    if u.shape[-1] == 0 or v.shape[-1] == 0:
        raise ValueError(f"u and v must not be empty, got shapes {tuple(u.shape)} and {tuple(v.shape)}")
    _check_last_axis(u, v)
    _check_points(nx, u, "u")
    _check_points(nx, v, "v")
    return u, v, _prepare_weights(nx, a, u, "a"), _prepare_weights(nx, b, v, "b")


def _check_one_weight(w, x, name):
    """Refuse a batch of weights for one set of points x."""
    if w is not None and len(np.shape(w)) > len(x.shape):
        raise ValueError(f"{name} must have one weight per point, shape {tuple(x.shape)}, "
                         f"got shape {tuple(np.shape(w))}")


def _unit_weights(nx, w, x, name, batches=False):
    """The weights of the points x (..., n), divided by their sum, or None. Invalid values are refused on the CPU.

    ``batches=True`` also accepts several weight vectors for the same points.
    """
    w = _prepare_weights(nx, w, x, name)
    if w is None:
        return None
    if not batches:
        _check_one_weight(w, x, name)
    if nx.can_check(w):
        values = nx.to_numpy(w)
        if not (values >= 0).all() or not ((values.sum(-1) > 0) & (values.sum(-1) < np.inf)).all():
            raise ValueError(f"{name} must hold nonnegative numbers with a positive sum")
    return w / nx.sum(w)[..., None]


def _maybe_check_mass(nx, a, b, check_mass):
    """Apply the ``check_mass`` policy (default: only values on the CPU, outside transformations) of the 1D solvers."""
    if check_mass is None:
        check_mass = all(nx.can_check(w) for w in (a, b) if w is not None)
    if check_mass and (a is not None or b is not None):
        if not all(nx.is_concrete(w) for w in (a, b) if w is not None):
            raise ValueError("check_mass=True is not supported inside jax transformations (jit, grad, vmap)")
        _check_mass(nx, a, b)


def _check_mass(nx, a, b):
    totals, rtol = [], 1e-6
    for name, w in (("a", a), ("b", b)):
        if w is None:
            totals.append(1.0)
            continue
        w = nx.to_numpy(w)
        if not (np.all(w >= 0) and np.isfinite(w).all()):
            raise ValueError(f"the weights {name} must be nonnegative finite numbers, without NaN")
        rtol = max(rtol, 1e3 * float(np.finfo(w.dtype).eps))
        totals.append(w.sum(-1, dtype=np.float64))
    sa, sb = totals
    sa, sb = np.broadcast_arrays(sa, sb)
    wrong = ~np.isclose(sa, sb, rtol=rtol, atol=0.0)
    if wrong.any():
        raise ValueError(f"source and target masses differ (sum a = {sa[wrong][0]}, sum b = {sb[wrong][0]}); 1D OT "
                         "requires equal total mass: divide the weights by their sum")


_GATHERED = 1 << 24


def _barycentric_sums(nx, src, dst, w, n_out, values):
    """``(sum_k w_k values[src_k] at row dst_k, sum_k w_k at row dst_k)`` for flat (K,) src, dst, w."""
    w = nx.astype(w, nx.dtype(values))
    size, total = max(1, _GATHERED // max(1, math.prod(values.shape[1:]))), None
    for s in range(0, max(1, src.shape[0]), size):
        block = slice(s, s + size)
        rows = nx.take_rows(values, src[block])
        contrib = rows * w[block].reshape((-1,) + (1,) * (len(values.shape) - 1))
        part = nx.scatter_add_rows(n_out, dst[block], contrib)
        total = part if total is None else total + part
    return total, nx.scatter_add_rows(n_out, dst, w)


def _divide_mass(nx, num, mass):
    """``num / mass`` row-wise, 0 on rows of zero mass (no NaN, no NaN gradient)."""
    pos = mass > 0.0
    safe = nx.where(pos, mass, mass * 0.0 + 1.0)
    expand = (1,) * (len(num.shape) - len(mass.shape))
    shape = tuple(mass.shape) + expand
    return nx.where(pos.reshape(shape), num / safe.reshape(shape), num * 0.0)


def _prepare_values(nx, values, like, n_in):
    values = _cast_like(nx, values, like)
    if len(values.shape) < 1 or values.shape[0] != n_in:
        raise ValueError(f"values must have shape ({n_in}, ...), got {tuple(values.shape)}")
    return values


def _barycentric(nx, i, j, w, n, m, values, transpose):
    """Barycentric projection of a (batched) COO coupling; see :meth:`Plan1D.barycentric`."""
    src, dst, n_in, n_out = (i, j, n, m) if transpose else (j, i, m, n)
    values = _prepare_values(nx, values, w, n_in)
    batch = _broadcast_shapes(tuple(i.shape[:-1]), tuple(j.shape[:-1]), tuple(w.shape[:-1]))
    K = i.shape[-1]
    rows = 1
    for s in batch:
        rows *= s
    src = nx.broadcast_to(src, batch + (K,)).reshape(-1)
    dst = nx.broadcast_to(dst, batch + (K,)).reshape(rows, K)
    if rows > 1:
        if rows * n_out >= 2 ** 31:
            dst = nx.astype(dst, _wide_int(nx)[0])
        dst = dst + _iota(nx, rows, dst)[:, None] * n_out
    w = nx.broadcast_to(w, batch + (K,)).reshape(-1)
    num, mass = _barycentric_sums(nx, src, dst.reshape(-1), w, rows * n_out, values)
    out = _divide_mass(nx, num, mass)
    return out.reshape(batch + (n_out,) + tuple(values.shape[1:]))


def _cumulative_weights(nx, w, idx, xs, n):
    """Cumulative weights in sorted order, in the accumulation dtype.

    Uniform weights use k / n, which is exact up to one rounding, so that
    mathematically equal levels of the two measures (e.g. n = 45, m = 15)
    compare equal on every backend and device.
    """
    acc = nx.acc_dtype(xs)
    if w is None:
        return nx.uniform_levels(n, acc, xs)
    return nx.cumsum_weights(nx.take(nx.astype(w, acc), idx))


def _iota(nx, k, like):
    """Integer range 0..k-1 on the device of the index array ``like`` (cumsum may widen its dtype)."""
    return nx.cumsum(nx.full((k,), 1, like=like)) - 1


_INDEX_DTYPES = (None, "int32", "int64")


def _wide_int(nx):
    """``(dtype, bits)`` of the widest integer type of the backend (int32 for jax without x64)."""
    try:
        return nx.int_dtype(64), 64
    except ValueError:
        return nx.int_dtype(32), 32


def _pair_keys(nx, i, j, n, m):
    """Integer keys (K,) ordered as the pairs (i, j), equal for equal pairs, and the function from keys to pairs.

    The key is ``i m + j``, or the rank of the pair when that number would overflow (jax without x64).
    """
    wide, bits = _wide_int(nx)
    if bits == 64 or n * m < 2 ** 31:
        return nx.astype(i, wide) * m + nx.astype(j, wide), lambda key: (key // m, key % m)
    order = nx.argsort(j)
    order = nx.take(order, nx.argsort(nx.take(i, order)))
    si, sj = nx.take(i, order), nx.take(j, order)
    new = nx.concat([si[:1] == si[:1], (si[1:] != si[:-1]) | (sj[1:] != sj[:-1])])
    rank = nx.cumsum(nx.astype(new, wide)) - 1
    ui, uj = si[new], sj[new]
    return nx.take(rank, nx.argsort(order)), lambda key: (nx.take(ui, key), nx.take(uj, key))


def _index_dtype(nx, index_dtype, n, m):
    """Backend integer dtype of plan indices.

    ``None`` (default): the backend's widest integer type, int64 (int32 for jax
    without x64), which torch indexing ops such as ``gather`` require.
    ``"int32"``: half the memory, for n, m < 2^31. ``"int64"``: explicit.
    """
    if index_dtype not in _INDEX_DTYPES:
        raise ValueError(f"index_dtype must be one of {_INDEX_DTYPES}, got {index_dtype!r}")
    if index_dtype == "int32":
        if max(n, m) >= 2 ** 31:
            raise ValueError(f"index_dtype='int32' cannot index {max(n, m)} points; use 'int64'")
        return nx.int_dtype(32)
    if index_dtype == "int64":
        return nx.int_dtype(64)
    return _wide_int(nx)[0]


def _cast_plan(nx, res, dtype):
    """``res`` with the plan indices cast to ``dtype`` (no copy if they already have it)."""
    if res.plan is None:
        return res
    p = res.plan
    return Solve1DResult(res.cost, Plan1D(nx.astype(p.i, dtype), nx.astype(p.j, dtype), p.w, p.n, p.m), res.shift)


def _gap_cost(nx, h, parts):
    """Value of the monotone coupling from its parts ``[(mass, gap), ...]``.

    Each part lists entries of the coupling: ``gap`` (..., k) are the
    differences ``u - v`` of the matched quantiles and ``mass`` their masses
    ((..., k), or (k,) shared by the batch, or None for uniform ``1 / k``).
    A convex cost h gives ``sum mass * h(gap)``. A gap functional (an object
    with ``reduce_gaps(nx, parts)``, e.g. :class:`~sliced_transport.Orlicz`)
    computes its own value from the same parts, with shape (...,).
    """
    reduce = getattr(h, "reduce_gaps", None)
    if reduce is not None:
        return reduce(nx, parts)
    total = None
    for mass, gap in parts:
        cost = h(gap)
        if mass is not None and not hasattr(h, "p"):
            values = _readable(nx, cost)
            if values is None or not np.isfinite(values).all():
                used = (nx.stop_gradient(mass) > 0) | (abs(nx.stop_gradient(cost)) < math.inf)
                cost = h(nx.where(used, gap, 0.0 * nx.stop_gradient(gap)))
        part = nx.mean(cost) if mass is None else nx.sum(mass * cost)
        total = part if total is None else total + part
    return total


def _clip_to_top(nx, k, levels):
    """Ranks k clipped to the first index whose level is the total mass.

    Rounding can leave a little mass above the top level of one measure. It must go to the last atom that has mass:
    a sorted-last atom of zero weight may be arbitrarily far away. NaN levels keep the ranks in range: an index out of
    range would stop a CUDA session.
    """
    levels = nx.stop_gradient(levels)
    last = nx.clip_max(nx.searchsorted(levels, levels[..., -1:]), levels.shape[-1] - 1)
    return nx.where(k > last, last, k)


def _matching_plan(nx, iu, iv, n, like):
    """Plan of a matching ``iu[..., k] -> iv[..., k]`` of n points of mass 1/n; its weights are a view."""
    batch = _broadcast_shapes(tuple(iu.shape[:-1]), tuple(iv.shape[:-1]))
    w = nx.full((1,), 1.0 / n, like=like)
    return Plan1D(*(nx.broadcast_to(z, batch + (n,)) for z in (iu, iv, w)), n, n)


def _merge_cost_plan(nx, us, iu, ca, vs, iv, cb, h, want_plan):
    """Cost (and plan) of the monotone coupling of two sorted, leveled sequences.

    ``us`` (..., n) and ``vs`` (..., m) are the sorted support values, ``ca``
    and ``cb`` their nondecreasing cumulative levels (accumulation dtype) and
    ``iu``, ``iv`` the indices reported in the plan for each sorted entry.

    The merged levels of ca and cb cut [0, top] into K = n + m intervals; each
    entry owns (previous merged level, own level]. Merge ranks
    kb_a[i] = #{j : cb_j < ca_i} and ka_b[j] = #{i : ca_i <= cb_j} (a-entries
    first on ties) come from ``nx.merge_ranks``. On the interval of
    a-entry i the quantile indices are (i, kb_a[i]); on that of b-entry j they
    are (ka_b[j], j) (clipped to the last atom that has mass). Returns ``(cost, plan or None)``;
    the plan lists the n a-entries, then the m b-entries.
    """
    n, m = us.shape[-1], vs.shape[-1]
    batch = _broadcast_shapes(tuple(ca.shape[:-1]), tuple(cb.shape[:-1]))
    ca = nx.broadcast_to(ca, batch + (n,))
    cb = nx.broadcast_to(cb, batch + (m,))

    kb_a, ka_b = nx.merge_ranks(ca, cb)
    zero = nx.zeros(batch + (1,), like=ca)
    ca0 = nx.concat([zero, ca])
    cb0 = nx.concat([zero, cb])
    own, other = ca0[..., :-1], nx.take(cb0, kb_a)
    da = ca - nx.where((kb_a > 0) & (other >= own), other, own)
    own, other = cb0[..., :-1], nx.take(ca0, ka_b)
    db = cb - nx.where((other > own) | (_iota(nx, m, ka_b) == 0), other, own)
    da = nx.astype(da, nx.dtype(us))
    db = nx.astype(db, nx.dtype(us))
    kb_a = _clip_to_top(nx, kb_a, cb)
    ka_b = _clip_to_top(nx, ka_b, ca)
    return _ranked_cost_plan(nx, us, iu, vs, iv, kb_a, ka_b, da, db, h, want_plan,
                             _broadcast_shapes(batch, tuple(us.shape[:-1]), tuple(vs.shape[:-1])))


def _ranked_cost_plan(nx, us, iu, vs, iv, kb_a, ka_b, da, db, h, want_plan, batch):
    """Cost (and plan) from the clipped merge ranks and interval masses of :func:`_merge_cost_plan`.

    ``kb_a``, ``da`` (..., n) and ``ka_b``, ``db`` (..., m) may be unbatched
    (shared by all batch rows, uniform weights); the plan weights are then a
    broadcast view, not a copy.
    """
    n, m = us.shape[-1], vs.shape[-1]
    cost = _gap_cost(nx, h, [(da, us - nx.take(vs, kb_a)), (db, nx.take(us, ka_b) - vs)])
    plan = None
    if want_plan:
        iu_b = nx.broadcast_to(iu, batch + (n,))
        iv_b = nx.broadcast_to(iv, batch + (m,))
        w = nx.stop_gradient(nx.concat([da, db]))
        plan = Plan1D(
            nx.concat([iu_b, nx.broadcast_to(nx.take(iu, ka_b), batch + (m,))]),
            nx.concat([nx.broadcast_to(nx.take(iv, kb_a), batch + (n,)), iv_b]),
            nx.broadcast_to(w, batch + (n + m,)),
            n, m,
        )
    return cost, plan


def _integer_levels_fit(nx, n, m):
    """Whether the backend's widest integer type holds the levels of :func:`_uniform_merge` (not jax without x64)."""
    return _wide_int(nx)[1] == 64 or n * m + n + m < 2 ** 31


def _uniform_merge(nx, n, m, like):
    """Merge ranks and interval masses of two uniform measures (n != m allowed), from integers only.

    Levels are ca_i = (i + 1) / n and cb_j = (j + 1) / m; in units of
    1 / (n m) they are the integers (i + 1) m and (j + 1) n, so the ranks of
    :func:`_merge_cost_plan` have closed forms,
    ``kb_a[i] = #{j : (j + 1) n < (i + 1) m} = ((i + 1) m - 1) // n`` and
    ``ka_b[j] = #{i : (i + 1) m <= (j + 1) n} = ((j + 1) n) // m``,
    and the interval masses are exact integer differences divided by n m.
    No float cumulative sums, no searchsorted; the outputs are unbatched,
    shared by all batch rows. Returns ``(kb_a, ka_b, da, db)`` (clipped
    ranks, masses in ``like``'s dtype). Needs :func:`_integer_levels_fit`.
    """
    one = nx.astype(nx.full((1,), 1, like=like), _wide_int(nx)[0])
    t = _iota(nx, n, one) + 1
    s = _iota(nx, m, one) + 1
    kb_a = (t * m - 1) // n
    ka_b = (s * n) // m
    da = t * m - nx.maximum((t - 1) * m, kb_a * n)
    db = s * n - nx.maximum((s - 1) * n, ka_b * m)
    acc = nx.acc_dtype(like)
    scale = 1.0 / (float(n) * float(m))
    da = nx.astype(nx.astype(da, acc) * scale, nx.dtype(like))
    db = nx.astype(nx.astype(db, acc) * scale, nx.dtype(like))
    return nx.clip_max(kb_a, m - 1), nx.clip_max(ka_b, n - 1), da, db
