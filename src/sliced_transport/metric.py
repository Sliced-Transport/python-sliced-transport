# SPDX-License-Identifier: MIT
"""Sliced OT costs: sampler -> projection -> 1D solver -> reducer.

    SOT(mu, nu) = reduce_l  OT_h(P_theta_l # mu, P_theta_l # nu),

with theta_l drawn by a sampler (or given), P a projection onto a line or a
circle, OT_h the exact 1D optimal transport cost (``LineSolver`` /
``CircleSolver`` with convex cost h, e.g. h(z) = |z|^p, i.e. W_p^p), and
``reduce`` a :mod:`sliced_transport.reducers` reducer (mean = sliced Wasserstein).

Lifted cost: with ``ground_cost=c``, projection l contributes sum_k w_k c(X[i_k], Y[j_k])
over its 1D optimal plan (i, j, w) instead of the 1D cost, i.e. the cost in the
original space of the coupling induced by the projection. ``c`` is evaluated
elementwise over pairs, (..., K, d) x (..., K, d) -> (..., K).

Layout: X (..., n, d), Y (..., m, d) with broadcastable leading batch axes
(several pairs of point clouds in one call), weights (..., n), (..., m) or
shared; projected coordinates are (..., L, n) (projections before points). One
theta (L, ...) is shared by the whole batch. Values have the batch shape
(...,), per-projection costs (..., L). Y, the weights and theta are cast to X's
dtype and device.

Gradients flow to X, Y, a, b and theta through the projection and the 1D
cost (see :mod:`sliced_transport.solvers.line`). With a lifted cost, gradients flow to X
and Y through the gathered pairs only: the plan (indices and weights) is
piecewise constant and carries no gradient, so the lifted cost gives no
gradient with respect to a, b or theta.

Everything is written with backend ops: works on numpy, torch (CPU/GPU,
autograd) and jax (jit, vmap, grad; pass ``rng=jax.random.key(...)`` or an
explicit ``theta``).
"""

from __future__ import annotations

import math
import numbers
import operator
import warnings
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ._options import checks_options, takes_options_of, user_line
from .adaptive import AutoProjections, ProjectionEstimate, as_auto
from .backends import get_backend
from .costs import Power, _root, as_cost
from .lifted import as_lifted
from .projections import Linear, SphereToCircle, Stereographic
from .projections.base import _LineProjection
from .reducers import Mean, as_reducer
from .samplers import StiefelIID, StiefelQMC
from .samplers.base import ProjectionSampler
from .solvers import CircleSolver, LineSolver
from .solvers._common import (
    _as_float,
    _broadcast_shapes,
    _cast_like,
    _check_line,
    _check_object,
    _check_points,
    _iota,
    _prepare_weights,
    _readable,
    _shape_hint,
)

__all__ = [
    "SlicedResult", "estimate_n_projections", "sliced_cost", "sliced_cost_details", "sliced_cost_from_projections",
    "sliced_wasserstein",
]

Array = Any

_MEAN = Mean()


@dataclass(frozen=True, eq=False)
class SlicedResult:
    """Details of a sliced cost, returned by :func:`sliced_cost_details`.

    A pytree on jax and torch, so it can be returned from ``jax.jit``,
    ``jax.vmap`` and ``torch.func.vmap``.

    Fields: ``value`` (...,), the reduced cost as returned by
    :func:`sliced_cost`; ``costs`` (..., L), the per-projection costs (1D costs, or
    lifted costs with ``ground_cost=``; with ``split_mean`` they include the
    correction by the exact mean term, use ``split_mean=False`` for the 1D costs); ``theta``, the projection
    parameters used (given or sampled); ``slice_weights`` (..., L), the reducer's projection
    weights, with ``value = sum(slice_weights * costs)``.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> result = st.sliced_cost_details(np.zeros((1, 2)), np.array([[1.0, 2.0]]), theta=np.eye(2))
    >>> result.costs.tolist(), result.slice_weights.tolist(), float(result.value)
    ([1.0, 4.0], [0.5, 0.5], 2.5)
    """

    value: Array
    costs: Array
    theta: Array
    slice_weights: Array


def _resolve_solver(projection, cost, solver):
    """``solver``, or the default one for the 1D space of the projection; the two must agree on that space."""
    space = getattr(projection, "topology", None)
    if solver is None:
        if space not in ("line", "circle"):
            raise ValueError(f"projection topology must be 'line' or 'circle', got {space!r}")
        return LineSolver(cost) if space == "line" else CircleSolver(cost)
    _check_object(solver, "solver", "st.LineSolver()")
    solved = getattr(solver, "topology", None)
    if solved not in ("line", "circle") or not callable(getattr(solver, "solve", None)):
        raise TypeError("solver must have topology, 'line' or 'circle', and solve(u, v, a, b, *, return_plan), like "
                        f"st.LineSolver(); got {solver!r}")
    if space is not None and space != solved:
        raise ValueError(f"{projection!r} gives coordinates on the {space}, but {solver!r} solves on the {solved}")
    return solver


def _check_solver_cost(cost, solver):
    """An error when ``cost`` is given next to a solver that has another one."""
    own = getattr(solver, "cost", None)
    p = cost.p if isinstance(cost, Power) else cost
    if own is None or cost is own or (not callable(p) and p in (2, getattr(own, "p", None))):
        return
    raise ValueError(f"cost= has no effect with solver=: give the cost to the solver, which has {own!r}")


def _ground_cost(ground_cost, cost, solver=None):
    """The lifted cost. An error if a name would have the default exponent 2 next to a solver with another cost."""
    lift = as_lifted(ground_cost, cost)
    own = getattr(solver, "cost", None)
    p = cost.p if isinstance(cost, Power) else cost
    if isinstance(ground_cost, str) and own is not None and p == 2 and getattr(own, "p", own) != 2:
        name = f"ground_cost=sliced_transport.{type(lift).__name__}(p)"
        raise ValueError(f"ground_cost={ground_cost!r} has the exponent 2, but the solver has the cost {own!r}: give "
                         f"the exponent of the ground cost with {name}")
    return lift


def _quantile_solver(projection, cost, solver, quantile, ground_cost=None):
    """``solver``, or the line solver with the quantile estimator ``quantile``."""
    if solver is not None and ground_cost is None:
        _check_solver_cost(cost, solver)
    if quantile is None:
        return solver
    if solver is not None:
        if not isinstance(solver, LineSolver):
            raise ValueError(f"quantile= cannot be combined with {solver!r}: it needs the balanced problem on the line")
        raise ValueError("give quantile= or solver=, not both; LineSolver(cost, estimator=...) combines them")
    _check_line(projection, "quantile= needs")
    return LineSolver(cost, estimator=_check_object(quantile, "quantile", "st.TrimmedQuantile()"))


def _check_exponent(p, solver=None, ground_cost=None):
    """The p-th root of a cost with another exponent is not a distance."""
    Power(p)
    q = getattr(ground_cost, "p", None)
    if q is not None and q != q:
        raise ValueError(f"the components of {ground_cost!r} have different exponents, so there is no root to take; "
                         "use sliced_cost for the cost itself")
    if q is not None and q != p:
        raise ValueError(f"the ground cost {ground_cost!r} has exponent {q:g}, but p={p:g}")
    q = getattr(getattr(solver, "cost", None), "p", getattr(solver, "cost", None))
    if q is not None and not isinstance(q, numbers.Real):
        raise ValueError(f"the cost of the solver {solver!r} has no exponent, so there is no root to take; use "
                         "sliced_cost for the cost itself, or sliced_orlicz_wasserstein")
    if isinstance(q, numbers.Real) and q != p:
        raise ValueError(f"the solver {solver!r} has exponent {q:g}, but p={p:g}")


def _batch_weights(nx, w, like, name):
    """Weights (..., n) cast like ``like`` (..., n); batched weights get a projection axis: (..., 1, n)."""
    w = _prepare_weights(nx, w, like, name)
    values = None if w is None else _readable(nx, w)
    if values is not None and not (np.isfinite(values).all() and (values >= 0).all() and (values.sum(-1) > 0).all()):
        raise ValueError(f"{name} must hold finite, nonnegative weights with a positive sum. If exp(log_weights) "
                         "underflows to 0, subtract the maximum first: exp(log_weights - log_weights.max())")
    if w is not None and len(w.shape) > 1:
        w = w[..., None, :]
    return w


def _check_batch(*shapes):
    """Broadcast batch shapes (a ValueError naming them if they do not broadcast)."""
    try:
        return _broadcast_shapes(*shapes)
    except ValueError:
        raise ValueError(f"batch shapes {', '.join(map(str, shapes))} of X, Y, a, b do not broadcast: the axes before "
                         "the last two are batches of clouds; for one cloud, pass X.reshape(-1, d)") from None


def _as_points(X, Y, projection):
    """Projection and points: the default is linear, and a projection with ``as_points`` (images) shapes its input."""
    if projection is None:
        return Linear(), X, Y
    _check_object(projection, "projection", "st.Linear()")
    convert = getattr(projection, "as_points", None)
    if convert is None:
        return projection, X, Y
    nx = get_backend(X, Y)
    return convert(nx.asarray(X), nx.asarray(Y))


def _prepare(X, Y, a, b, theta, projection, *, batched):
    """Validate and cast the inputs; returns ``(nx, X, Y, a, b, theta, projection)``, with theta None if not given.

    With ``batched``, X (..., n, d), Y (..., m, d) and the weights may have
    broadcastable leading axes, and batched weights get a projection axis
    (..., 1, n) to broadcast against projected coordinates (..., L, n).
    """
    projection, X, Y = _as_points(X, Y, projection)
    nx = get_backend(X, Y, a, b, theta)
    X = _as_float(nx, X)
    Y = _cast_like(nx, Y, X)
    if batched:
        if len(X.shape) < 2 or len(Y.shape) < 2 or X.shape[-1] != Y.shape[-1]:
            raise ValueError(f"X and Y must have shapes (..., n, d) and (..., m, d), "
                             f"got {tuple(X.shape)}, {tuple(Y.shape)}{_shape_hint(X, Y)}")
    elif len(X.shape) != 2 or len(Y.shape) != 2 or X.shape[-1] != Y.shape[-1]:
        raise ValueError(f"X and Y must have shapes (n, d) and (m, d), got {tuple(X.shape)}, {tuple(Y.shape)}"
                         f"{_shape_hint(X, Y) or ': one pair of clouds at a time, without batches'}")
    if X.shape[-2] == 0 or Y.shape[-2] == 0 or X.shape[-1] == 0:
        raise ValueError("X and Y need at least one point and one coordinate, "
                         f"got shapes {tuple(X.shape)}, {tuple(Y.shape)}")
    for Z, name in ((X, "X"), (Y, "Y")):
        _check_points(nx, Z, name)
        if hasattr(projection, "check_points"):
            projection.check_points(nx, Z, name)
    a = _batch_weights(nx, a, X[..., 0], "a")
    b = _batch_weights(nx, b, Y[..., 0], "b")
    if not batched and any(w is not None and len(w.shape) != 1 for w in (a, b)):
        raise ValueError("a and b must be vectors of weights here, not batches")
    _check_batch(tuple(X.shape[:-2]), tuple(Y.shape[:-2]),
                 *[tuple(w.shape[:-2]) for w in (a, b) if w is not None])
    if theta is not None:
        theta = _cast_like(nx, theta, X)
        if len(theta.shape) > 0 and theta.shape[0] == 0:
            raise ValueError("theta has no projection: L must be at least 1")
    return nx, X, Y, a, b, theta, projection


def _project(projection, X, theta):
    """Coordinates (..., L, n) of the points (..., n, d) on the projections."""
    u = projection(X, theta)
    if type(X).__module__ != "numpy" and isinstance(u, (np.ndarray, np.generic)):
        raise TypeError(f"{projection!r} returned a NumPy array for points of another library: write it with the "
                        "operations of get_backend(X)")
    if len(u.shape) < 2 or u.shape[-1] != X.shape[-2] or u.shape[-2] % theta.shape[0]:
        raise ValueError(f"the projection must return one row per projection, shape (..., L, n) with L = "
                         f"{theta.shape[0]} projections and n = {X.shape[-2]} points; {projection!r} returned "
                         f"{tuple(u.shape)}")
    return u


def _draw(sampler, L, d, rng, like):
    """L projection parameters of the sampler, after a check of their number."""
    theta = sampler.sample(L, d, rng=rng, like=like)
    if theta.shape[0] != int(L):
        raise ValueError(f"the sampler must return {L} projection parameters, one per row; {sampler!r} returned "
                         f"shape {tuple(theta.shape)}")
    return theta


def _reduced(reducer, costs):
    """Value of the reducer, one number per pair of clouds."""
    value = reducer(costs)
    if tuple(getattr(value, "shape", ())) != tuple(costs.shape[:-1]):
        raise ValueError(f"the reducer must reduce the last axis: {reducer!r} returned shape "
                         f"{tuple(getattr(value, 'shape', ()))} for costs of shape {tuple(costs.shape)}")
    return value


def _as_sampler(sampler, projection):
    """``sampler``, or the default one of the projection."""
    if sampler is None:
        if not hasattr(projection, "default_sampler"):
            raise TypeError("projection must be a projection function such as st.Linear(), with topology, param_shape, "
                            f"default_sampler and __call__, got {type(projection)!r}; see the guide 'Write your own "
                            "piece'")
        return projection.default_sampler()
    sampler = _check_object(sampler, "sampler", "st.SphereIID()")
    own = isinstance(projection, _LineProjection) and isinstance(projection.default_sampler(), ProjectionSampler)
    directions = getattr(sampler, "uniform", False) or isinstance(sampler, (StiefelIID, StiefelQMC))
    circle = isinstance(projection, SphereToCircle) and getattr(sampler, "uniform", False)
    frames = isinstance(projection, (Linear, Stereographic)) and isinstance(sampler, StiefelQMC)
    if (own and directions) or circle or frames:
        raise ValueError(f"{sampler!r} does not follow the distribution of the projection parameters of "
                         f"{projection!r}; leave out sampler= to use the default one")
    return sampler


def _sample(X, projection, sampler, n_projections, rng):
    """theta for a fixed number of projections."""
    if as_auto(n_projections) is not None:
        raise TypeError("an automatic n_projections needs a distance that averages independent projections, such as "
                        "sliced_wasserstein or Sliced(projection, Mean()); pass an int here "
                        "(estimate_n_projections(X, Y).n_projections suggests one)")
    sampler = _as_sampler(sampler, projection)
    return _draw(sampler, n_projections, X.shape[-1], rng, X)


def _gather_rows(nx, X, idx):
    """Rows of X (..., n, d) at integer idx (..., L, K), batch axes broadcast -> (..., L, K, d)."""
    if len(X.shape) == 2:
        return nx.take_rows(X, idx)
    n, d = X.shape[-2], X.shape[-1]
    batch = _broadcast_shapes(tuple(X.shape[:-2]), tuple(idx.shape[:-2]))
    rows = 1
    for k in batch:
        rows *= k
    flat = nx.broadcast_to(X, batch + (n, d)).reshape(rows * n, d)
    idx = nx.broadcast_to(idx, batch + tuple(idx.shape[-2:]))
    offset = (_iota(nx, rows, idx) * n).reshape(batch + (1, 1))
    return nx.take_rows(flat, idx + offset)


_PAIR_ELEMS = 1 << 20, 1 << 22


def _flattened(nx, piece, X, Y, check=False):
    """A projection or lifted cost and its points after the work that needs no theta, such as matrix logarithms.

    Call it before the chunks, so that this work is done once. Pieces without a method ``flattened`` stay as they are.
    """
    if not hasattr(piece, "flattened"):
        return piece, X, Y
    if check:
        piece.check_points(nx, X, "X")
        piece.check_points(nx, Y, "Y")
    return piece.flattened(nx, X, Y)


def _lifted_costs(nx, lift, X, Y, plan):
    """Per-projection sum_k w_k c(X[i_k], Y[j_k]) over the projection plans (..., L, K).

    A lifted cost with a method ``indexed(nx, X, Y, i, j)`` is given the
    indices instead of the gathered rows (unbatched X, Y), so it can share
    work between entries with the same point. A method ``flattened(nx, X, Y)``
    returns another cost and points with the same costs, computed once per point.
    """
    if hasattr(lift, "flattened"):
        lift, X, Y = lift.flattened(nx, X, Y)
    if hasattr(lift, "indexed") and len(X.shape) == 2 and len(Y.shape) == 2 and len(plan.i.shape) == 2:
        return nx.sum(plan.w * lift.indexed(nx, X, Y, plan.i, plan.j))
    L, K = plan.i.shape[-2:]
    elems = _PAIR_ELEMS[0 if nx.on_host(X) else 1]
    per_projection = math.prod(plan.i.shape[:-2]) * K * X.shape[-1]
    size = max(1, elems // max(1, per_projection)) if nx.is_concrete(X) else L
    parts = []
    for s in range(0, L, size):
        i, j, w = (z[..., s:s + size, :] for z in (plan.i, plan.j, plan.w))
        cost = lift(_gather_rows(nx, X, i), _gather_rows(nx, Y, j))
        shape, expected = tuple(getattr(cost, "shape", ())), tuple(i.shape)
        if shape != expected:
            raise ValueError(f"ground_cost(x, y) must compare the points x[k] and y[k] pair by pair and sum over the "
                             f"last axis: arrays (..., d) of points give costs (...); expected shape {expected}, got "
                             f"{shape}")
        parts.append(nx.sum(w * nx.where(w > 0, cost, 0.0 * w)))
    return parts[0] if len(parts) == 1 else nx.concat(parts)


def _lifted_values(nx, lift, solver, X, Y, a, b, plan):
    """Per-projection lifted costs, with the price of the changed mass for a solver that has a method ``mass_price``."""
    if hasattr(lift, "check_points"):
        lift.check_points(nx, X, "X")
        lift.check_points(nx, Y, "Y")
    costs = _lifted_costs(nx, lift, X, Y, plan)
    return costs + solver.mass_price(plan, a, b) if hasattr(solver, "mass_price") else costs


def _check_chunk_size(chunk_size):
    if chunk_size is None:
        return None
    try:
        size = operator.index(chunk_size)
    except TypeError:
        size = 0
    if isinstance(chunk_size, bool) or size < 1:
        raise ValueError(f"chunk_size must be a positive int or None, got {chunk_size!r}")
    return size


def _in_chunks(nx, fn, theta, chunk_size, piece=None):
    """``fn(theta)`` (..., c), computed for ``chunk_size`` projections at a time and joined along the last axis.

    ``piece`` is the solver or the quantile estimator that ``fn`` uses, if any.
    """
    if chunk_size is None or chunk_size >= theta.shape[0]:
        return fn(theta)
    if getattr(piece, "needs_values", False) and nx.name == "jax":
        return nx.concat([fn(theta[s:s + chunk_size]) for s in range(0, theta.shape[0], chunk_size)])
    return nx.map_chunks(fn, theta, chunk_size)


def _use_split(split_mean, *, projection, theta, sampler, cost, solver=None, reducer=_MEAN, lift=None):
    """Whether the exact mean term is used, fully or in part (see ``split_mean`` in :func:`sliced_cost`)."""
    if split_mean not in (True, False, "auto", "estimated"):
        raise ValueError(f"split_mean must be True, False, 'auto' or 'estimated', got {split_mean!r}")
    if not split_mean:
        return False
    h = as_cost(cost)
    squared = solver is None and isinstance(h, Power) and h.p == 2
    uniform = theta is not None or getattr(sampler, "uniform", False)
    possible = squared and uniform and type(projection) is Linear and isinstance(reducer, Mean) and lift is None
    if split_mean != "auto" and not possible:
        raise ValueError(f"split_mean={split_mean!r} needs the squared cost (p = 2), the linear projection, "
                         "reduce='mean', directions uniform on the sphere, and no lifted cost, solver= or quantile=")
    return possible and (theta is None or split_mean != "auto")


def _center(nx, X, w):
    """(X - mean, mean, total mass) of a weighted cloud; w is None, (n,) or (..., 1, n).

    The mean is a pair of arrays (..., 1, d) to add. In float32 the mean of many points far from 0 is inaccurate, so the
    points are first moved by it, and the second array is the mean of the moved points.
    """
    if w is None:
        mass = 1.0

        def average(Z):
            return nx.mean(nx.matrix_transpose(Z))[..., None, :]
    else:
        w = w if len(w.shape) > 1 else w[None, :]
        mass = nx.sum(w)

        def average(Z):
            return nx.matmul(w, Z) / mass[..., None]
    mean = average(X)
    if nx.finfo_eps(X) < 1e-10:
        return X - mean, (mean, 0.0 * mean), mass
    mean = nx.stop_gradient(mean)
    X = X - mean
    rest = average(X)
    return X - rest, (mean, rest), mass


def _weigh_split(nx, costs, z, theta, scale):
    """Per-projection costs (..., L) between the split and the plain average, weighted to reduce their variance.

    ``costs`` are those of the split, ``z`` (..., 1, d) is the mean difference and ``scale`` (..., 1) the exact mean
    term. Adding ``gap``, the per-projection mean term minus its average, gives the plain costs. Its coefficient
    minimizes the empirical variance over [0, 1], so the value stays between the two estimates. It is a constant for
    gradients.
    """
    theta = Linear.directions(theta)
    gap = nx.matmul(z, nx.matrix_transpose(theta))[..., 0, :]
    gap = scale * (theta.shape[-1] * (gap * gap / _nonzero(nx, nx.sum(z * z))) - 1)
    unit = _nonzero(nx, nx.stop_gradient(scale))
    c, r = nx.stop_gradient(costs), nx.stop_gradient(gap) / unit
    c, r = c - nx.mean(c)[..., None], r - nx.mean(r)[..., None]
    spread, rounding = nx.mean(r * r), (8 * theta.shape[-1] * nx.finfo_eps(r)) ** 2
    weight = -(nx.mean(c * r) / _nonzero(nx, nx.where(spread > rounding, spread, 0 * spread)))[..., None] / unit
    zero = 0 * scale
    weight = 1 - nx.maximum(1 - nx.maximum(weight, zero), zero)
    return costs + nx.astype(weight, nx.dtype(costs)) * gap


def _nonzero(nx, x):
    return nx.where(x > 0, x, 0 * x + 1)


def _sliced(X, Y, a, b, projection, n_projections, theta, sampler, rng, cost, solver, reduce, ground_cost, chunk_size,
            split_mean="auto"):
    """Shared body of :func:`sliced_cost` and :func:`sliced_cost_details`: (value, costs, theta, reducer).

    The per-projection costs are O(L), so with ``chunk_size`` they are computed
    chunk by chunk of theta and concatenated, and the reducer is applied once
    to all of them: the result is that of the unchunked computation for every
    reducer (and for lifted costs, whose projection weights come from the lifted
    per-projection costs).
    """
    reducer = as_reducer(reduce)
    nx, X, sampler, theta, slice_costs, weigh = _pipeline(X, Y, a, b, projection, theta, sampler, cost, solver, reducer,
                                                          ground_cost, chunk_size, split_mean)
    auto = as_auto(n_projections) if theta is None else None
    if auto is not None:
        costs, theta, _ = _adaptive_costs(nx, auto, slice_costs, weigh, X, sampler, rng, reducer)
    else:
        theta = _sample(X, None, sampler, n_projections, rng) if theta is None else theta
        costs = weigh(slice_costs(theta), theta)
    return _reduced(reducer, costs), costs, theta, reducer


def _pipeline(X, Y, a, b, projection, theta, sampler, cost, solver, reducer, ground_cost, chunk_size, split_mean):
    """Checked inputs, and the functions of :func:`_slice_costs_function`."""
    lift = None if ground_cost is None else _ground_cost(ground_cost, cost, solver)
    chunk_size = _check_chunk_size(chunk_size)
    nx, X, Y, a, b, theta, projection = _prepare(X, Y, a, b, theta, projection, batched=True)
    sampler = _as_sampler(sampler, projection)
    split = _use_split(split_mean, projection=projection, theta=theta, sampler=sampler, cost=cost, solver=solver,
                       reducer=reducer, lift=lift)
    solver = _resolve_solver(projection, cost, solver)
    return nx, X, sampler, theta, *_slice_costs_function(nx, X, Y, a, b, projection, solver, lift, chunk_size,
                                                         split and split_mean)


def _solve(solver, u, v, a, b, return_plan=False):
    """The 1D problems of coordinates (..., L, n) and (..., L, m), with a check of what a solver of the user returns."""
    res = solver.solve(u, v, a, b, return_plan=return_plan)
    L = max(u.shape[-2], v.shape[-2])
    if tuple(res.cost.shape[-1:]) != (L,):
        raise ValueError(f"the solver must return one cost per projection, shape (..., {L}), "
                         f"got {tuple(res.cost.shape)}")
    if return_plan and res.plan is None:
        raise ValueError(f"{type(solver).__name__} returns no plan, which plans and lifted costs need")
    return res


def _slice_costs_function(nx, X, Y, a, b, projection, solver, lift, chunk_size, split):
    """``(slice_costs, weigh)`` for a mean split ``split`` (False: none).

    ``slice_costs(theta)`` are the per-projection costs (..., L), in chunks, with the exact mean term if ``split``.
    ``weigh(costs, theta)`` needs all the projections: it estimates the weight of the split unless ``split`` is True.
    """
    shift = z = None
    if split:
        X, mx, mass = _center(nx, X, a)
        Y, my, _ = _center(nx, Y, b)
        z = (mx[0] - my[0]) + (mx[1] - my[1])
        shift = mass * nx.sum(z * z) / X.shape[-1]

    projection, U, V = _flattened(nx, projection, X, Y)
    lift, X, Y = _flattened(nx, lift, X, Y, check=True)

    def slice_costs(th):
        res = _solve(solver, _project(projection, U, th), _project(projection, V, th), a, b, lift is not None)
        if lift is None:
            return res.cost
        if getattr(solver, "objective", "regularized") == "transport":
            raise ValueError("the transport cost of a lifted plan needs the plan: use lifted_sliced_ot, "
                             "lifted_unbalanced_ot, lifted_partial_ot, or return_plan=True")
        return _lifted_values(nx, lift, solver, X, Y, a, b, res.plan)

    def all_costs(th):
        costs = _in_chunks(nx, slice_costs, th, chunk_size, solver)
        return costs if shift is None else costs + shift

    def weigh(costs, th):
        return _weigh_split(nx, costs, z, th, shift) if isinstance(split, str) else costs

    return all_costs, weigh


_MIN_BLOCKS = 10


def _adaptive_costs(nx, auto, all_costs, weigh, X, sampler, rng, reducer, pilot=False):
    """Per-projection costs of batches of independent projections or blocks, drawn until the tolerance of ``auto`` is
    met.

    Returns ``(costs (..., L), theta (L, ...), ProjectionEstimate)``. The
    stopping rule reads detached values, so the costs stay differentiable.
    With ``pilot`` only the first batch is drawn.
    """
    if not isinstance(reducer, Mean):
        raise ValueError("an automatic n_projections needs reduce='mean': the error estimate is that of a "
                         f"Monte Carlo mean, got reduce={reducer!r}. Pass an int")
    d = X.shape[-1]
    if getattr(sampler, "iid", False):
        block = 1
    elif hasattr(sampler, "block_size"):
        block = int(sampler.block_size(d))
    else:
        raise ValueError(f"an automatic n_projections needs a sampler with independent draws (SphereIID, StiefelIID) "
                         f"or independent blocks of them (SphereOrthogonal), got {sampler!r}. If the draws of your own "
                         "sampler are independent, give it the attribute iid = True. Quasi-Monte Carlo directions have "
                         "no variance estimate of this kind: pass an int")
    first = -(-int(auto.n_min) // block) if block == 1 else max(_MIN_BLOCKS, -(-int(auto.n_min) // block))
    most = first if pilot else int(auto.n_max) // block
    if most < first:
        raise ValueError(f"the error estimate needs {first} blocks of {block} orthogonal directions, more than "
                         f"n_max={auto.n_max}: raise n_max, or use independent directions (SphereIID)")
    if not nx.is_concrete(nx.stop_gradient(X)):
        raise ValueError("an automatic n_projections needs concrete arrays (the number of projections depends on "
                         "the data): outside jit / vmap, call estimate_n_projections once and pass the int")
    next_rng = nx.rng_stream(rng)
    total = 0
    costs, thetas = [], []
    target = first
    while True:
        th = _draw(sampler, (target - total) * block, d, next_rng(), X)
        thetas.append(th)
        costs.append(all_costs(th))
        total = target
        costs, thetas = [nx.concat(costs)], [nx.concat_rows(thetas)]
        weighed = weigh(costs[0], thetas[0])
        drawn = nx.to_numpy(nx.stop_gradient(weighed))
        report = auto.assess(drawn.reshape(drawn.shape[:-1] + (total, -1)).mean(-1))
        if report.converged or total >= most:
            break
        target = int(min(most, max(report.n_required, total + first)))
    if block > 1:
        required = report.n_required * block
        report = replace(report, n_required=required, n_used=total * block,
                         n_projections=int(min(required, most * block)))
    if auto.warn and not report.converged:
        warnings.warn(f"n_projections='auto' stopped at n_max={auto.n_max} before the tolerance: half-width "
                      f"{report.half_width:.3g} at value {report.value:.3g} (rtol={auto.rtol}, atol={auto.atol}); "
                      f"about {report.n_required:.3g} projections are needed. Increase n_max, loosen the "
                      f"tolerance, or set atol if the value is close to 0.", stacklevel=user_line())
    return weighed, thetas[0], report


@checks_options
def estimate_n_projections(
    X: Array,
    Y: Array,
    a: Array | None = None,
    b: Array | None = None,
    *,
    rtol: float = 0.05,
    atol: float = 0.0,
    confidence: float = 0.95,
    n_pilot: int = 64,
    n_max: int = 10_000,
    p: float | None = None,
    power: float | None = None,
    projection=None,
    sampler=None,
    rng=None,
    cost=2.0,
    solver=None,
    ground_cost=None,
    chunk_size: int | None = None,
    split_mean: bool | str = "auto",
) -> ProjectionEstimate:
    """Number of projections for a target Monte Carlo error, from the variance of a pilot batch.

    Draws ``n_pilot`` independent projections (or blocks of orthogonal ones), estimates the standard deviation ``s``
    of the per-projection costs, and returns the smallest L with
    ``z s / sqrt(L) <= tolerance`` (propagated to the returned value, see
    :mod:`sliced_transport.adaptive`). Use it once and pass
    ``n_projections=est.n_projections`` afterwards, e.g. in a training loop
    or under ``jax.jit``, where the number must be fixed; for a single
    evaluation ``n_projections="auto"`` does both steps and reuses the pilot
    projections.

    Parameters
    ----------
    X, Y, a, b, projection, sampler, rng, cost, solver, ground_cost, chunk_size, split_mean
        As in :func:`sliced_cost`. The sampler must draw independent projections, or be ``SphereOrthogonal()``.
    rtol, atol, confidence, n_max
        The tolerance (see :class:`~sliced_transport.AutoProjections`).
    n_pilot : int
        Number of pilot projections (default 64), and at least 10 blocks with orthogonal directions.
    p : float, optional
        For the sliced p-Wasserstein distance: replaces ``cost`` by p, with a
        tolerance on the distance (``power=1/p``).
    power : float, optional
        The tolerance is on ``mean(costs) ** power`` (default 1: on the sliced cost).

    Returns
    -------
    ProjectionEstimate
        ``n_projections`` (``n_required``, but at least 32 and at most
        ``n_max``), ``n_required``, and the
        pilot statistics ``value``, ``half_width``, ``mean``, ``std``.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.random.default_rng(1).normal(size=(2, 100, 3))
    >>> estimate = st.estimate_n_projections(X, Y + 1, p=1, rtol=0.1, rng=0)
    >>> estimate.n_projections, estimate.converged
    (115, False)
    >>> distance = st.sliced_wasserstein(X, Y + 1, p=1, n_projections=estimate.n_projections, rng=2)
    """
    if p is not None:
        _check_exponent(p, solver, ground_cost)
        cost, power = p, (1.0 / float(p) if power is None else power)
    if solver is not None and ground_cost is None:
        _check_solver_cost(cost, solver)
    if int(n_max) < 1:
        raise ValueError(f"n_max must be at least 1, got {n_max}")
    pilot = AutoProjections(rtol=rtol, atol=atol, confidence=confidence, n_min=n_pilot, n_max=n_pilot, power=power,
                            warn=False)
    nx, X, sampler, _, slice_costs, weigh = _pipeline(X, Y, a, b, projection, None, sampler, cost, solver, _MEAN,
                                                      ground_cost, chunk_size, split_mean)
    est = _adaptive_costs(nx, pilot, slice_costs, weigh, X, sampler, rng, Mean(), pilot=True)[2]
    n = min(max(est.n_required, AutoProjections.n_min), int(n_max))
    if hasattr(sampler, "block_size"):
        block = int(sampler.block_size(X.shape[-1]))
        if block > int(n_max):
            raise ValueError(f"one block of orthogonal directions has {block} of them, more than n_max={n_max}: "
                             f"raise n_max, or use independent directions (SphereIID)")
        n = max(min(-(-n // block), int(n_max) // block), 1) * block
    return replace(est, n_projections=int(n))


def _with_power(kw, power):
    """Set the power of an automatic ``n_projections`` in ``kw`` (the tolerance is on the returned distance)."""
    auto = as_auto(kw.get("n_projections", 0))
    if auto is not None and auto.power is None:
        kw = {**kw, "n_projections": replace(auto, power=power)}
    return kw


@checks_options
def sliced_cost(
    X: Array,
    Y: Array,
    a: Array | None = None,
    b: Array | None = None,
    *,
    projection=None,
    n_projections: int | str | AutoProjections = 100,
    theta: Array | None = None,
    sampler=None,
    rng=None,
    cost=2.0,
    solver=None,
    reduce="mean",
    ground_cost=None,
    chunk_size: int | None = None,
    split_mean: bool | str = "auto",
    quantile=None,
) -> Array:
    """Sliced OT cost between weighted point clouds.

    Parameters
    ----------
    X, Y : arrays (..., n, d), (..., m, d)
        Support points (on ``S^{d-1}`` for :class:`~sliced_transport.projections.SphereToCircle`).
        Leading axes are batch axes and must broadcast against each other
        (and against those of the weights); one theta is shared by the batch.
    a, b : arrays (..., n), (..., m), optional
        Nonnegative weights with equal total mass (uniform if None, with sum 1); batched or shared. They are checked
        on the CPU only, outside JAX transformations.
    projection : projection object, optional
        Default :class:`~sliced_transport.projections.Linear`.
    n_projections : int, "auto" or AutoProjections
        Number L of projections drawn when ``theta`` is not given. ``"auto"``
        adds independent projections, or blocks of orthogonal ones, until the estimated Monte Carlo error of the value
        is below a tolerance (5% relative at 95% confidence by default;
        :class:`~sliced_transport.AutoProjections` sets it), from the
        standard deviation of the per-projection costs. It needs
        ``reduce="mean"``, one of these two kinds of samplers and concrete arrays (no jit).
    theta : array (L, ``*projection.param_shape(d)``), optional
        Explicit projection parameters (skips sampling; differentiable).
    sampler : sampler object, optional
        Default ``projection.default_sampler()``.
    rng : None, int, generator or jax key, optional
        Randomness for the sampler (see :mod:`sliced_transport.samplers.base`).
        An int seed gives the same theta at every call: use it for a fixed,
        reproducible estimate, not for training, where every step should see
        fresh projections. For fresh projections each step, create a generator
        once, not with the seed of the data, and pass the same object at every
        call (it advances): a
        ``np.random.Generator`` (``np.random.default_rng(0)``), a
        ``torch.Generator`` (``torch.Generator(device).manual_seed(0)``; or
        None for torch's global RNG, seeded by ``torch.manual_seed``), or, on
        jax, split the key every step (``key, sub = jax.random.split(key)``,
        pass ``rng=sub``; jax has no global RNG, so None is an error). On numpy
        None draws from a fresh unseeded generator (not reproducible).
    cost : float, callable or Orlicz
        1D cost: a number p means ``h(z) = |z|^p`` (``W_p^p``), a callable is a convex h. An
        :class:`~sliced_transport.Orlicz` norm is also accepted, on the line.
        With ``solver``, give the cost to the solver. It has no effect on the line with a function as ``ground_cost``.
    solver : 1D solver, optional
        Default ``LineSolver(cost)`` or ``CircleSolver(cost)`` by ``projection.topology``.
    reduce : {"mean", "max", "min", "softmax", "softmin"} or reducer
        Combination of the per-projection costs.
    ground_cost : {"euclidean", "sphere_geodesic"} or callable c(x, y), optional
        Use the lifted cost of each projection's 1D plan instead of the 1D cost.
        The named metrics use ``||x - y||^p`` and ``arccos(<x, y>)^p`` with p from a
        numeric ``cost``. Next to a ``solver`` for another cost than p = 2, give the exponent: ``Euclidean(p)``.
        No gradient w.r.t. a, b, theta (see module docstring).
    chunk_size : int, optional
        Process theta in chunks of ``chunk_size`` projections to bound memory: the
        projections, sorts and plans of only one chunk are alive at a time,
        about ``chunk_size * (n + m)`` entries per batch item instead of
        ``L * (n + m)``. The per-projection costs (O(L)) are concatenated and
        reduced once, so the result equals the unchunked one for every
        reducer and lifted cost. With autograd (torch) and on jax the chunks
        are recomputed in the backward pass (gradient checkpointing), which
        bounds the backward memory too; on jax the chunks run in
        ``jax.lax.map`` (``chunk_size`` is static). Default: no chunking.
    split_mean : bool, "auto" or "estimated"
        For p = 2, a cost on the line is the squared difference of the projected means
        plus the cost of the centred clouds, and the average of the first part over the
        sphere is known: ``|mean(X) - mean(Y)|^2 / d``. ``False`` samples both parts,
        ``True`` samples only the second one, and ``"estimated"`` mixes the two estimates
        with a weight in [0, 1] computed from the projections. This can shift the value
        slightly when there are few of them. The weight is a constant for gradients.
        ``"auto"`` (default) is ``"estimated"`` when a sampler that is uniform on the sphere
        draws theta, with the linear projection, ``cost=2``, ``reduce="mean"`` and no lifted
        cost, ``solver`` or ``quantile``, and ``False`` otherwise, in particular for a given ``theta``.
    quantile : quantile estimator, optional
        Estimate of the quantile functions used instead of the empirical ones, such as
        :class:`~sliced_transport.TrimmedQuantile` (see :mod:`~sliced_transport.quantile_estimators`). For projections
        on the line; ``split_mean`` is then off.

    Returns
    -------
    array (...,)
        The reduced cost, with the broadcast batch shape of the inputs (a
        scalar for X (n, d), Y (m, d)). Batched results equal a loop over the
        batch (or ``vmap``) up to the rounding of the projection matmul. :func:`sliced_cost_details` takes the same
        arguments and also returns the per-projection costs, theta and projection weights.

    References
    ----------
    J. Rabin, G. Peyré, J. Delon, M. Bernot. Wasserstein barycenter and its application to texture mixing.
    SSVM 2011.

    N. Bonneel, J. Rabin, G. Peyré, H. Pfister. Sliced and Radon Wasserstein barycenters of measures. JMIV
    51, 2015.

    K. Nguyen, N. Ho. Sliced Wasserstein estimation with control variates. ICLR 2024 (the default ``split_mean``: their
    estimator LCV-SW, with its coefficient kept in [0, 1]).

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([[3.0, 4.0], [4.0, 4.0]])
    >>> round(float(st.sliced_cost(X, Y, rng=0)), 3)                        # SW_2^2, no root
    12.5
    >>> round(float(st.sliced_cost(X, Y, theta=np.eye(2), reduce="max")), 3)    # max(9, 16)
    16.0
    """
    return _sliced(X, Y, a, b, projection, n_projections, theta, sampler, rng, cost,
                   _quantile_solver(projection, cost, solver, quantile, ground_cost), reduce, ground_cost, chunk_size,
                   split_mean)[0]


def sliced_cost_details(
    X: Array,
    Y: Array,
    a: Array | None = None,
    b: Array | None = None,
    *,
    projection=None,
    n_projections: int | str | AutoProjections = 100,
    theta: Array | None = None,
    sampler=None,
    rng=None,
    cost=2.0,
    solver=None,
    reduce="mean",
    ground_cost=None,
    chunk_size: int | None = None,
    split_mean: bool | str = "auto",
    quantile=None,
) -> SlicedResult:
    """:func:`sliced_cost` with details: the value, per-projection costs, theta and projection weights.

    Arguments are those of :func:`sliced_cost`.

    Returns
    -------
    SlicedResult
        ``value`` (...,) (as :func:`sliced_cost`), per-projection ``costs`` (..., L),
        the ``theta`` used (shared by the batch) and the reducer's
        ``slice_weights`` (..., L). For the sliced Wasserstein
        distance use ``cost=p`` and ``value ** (1 / p)``.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.random.default_rng(1).normal(size=(2, 50, 3))
    >>> details = st.sliced_cost_details(X, Y[:40], cost=1, n_projections=20, rng=0)
    >>> details.costs.shape, details.theta.shape, round(float(details.value), 3)
    ((20,), (20, 3), 0.203)
    """
    value, costs, theta, reducer = _sliced(X, Y, a, b, projection, n_projections, theta, sampler, rng, cost,
                                           _quantile_solver(projection, cost, solver, quantile, ground_cost), reduce,
                                           ground_cost, chunk_size, split_mean)
    return SlicedResult(value, costs, theta, reducer.weights(costs))


def sliced_cost_from_projections(
    U: Array,
    V: Array,
    a: Array | None = None,
    b: Array | None = None,
    *,
    cost=2.0,
    solver=None,
    reduce="mean",
) -> Array:
    """Sliced cost from projected coordinates: the 1D solves and the reduction of :func:`sliced_cost`.

    For advanced use where the projections are reused, e.g. permutation tests:
    project the pooled sample once, then index the coordinates.

    Parameters
    ----------
    U, V : arrays (..., L, n), (..., L, m)
        Projected coordinates, projections before points (as returned by a
        projection). Leading batch axes broadcast.
    a, b : arrays (..., n), (..., m), optional
        Weights with equal total mass (uniform if None), shared by the projections.
    cost : float or callable
        1D cost of the default ``LineSolver(cost)``; a number p means ``h(z) = |z|^p``.
    solver : 1D solver, optional
        E.g. ``CircleSolver(cost)`` for circle coordinates.
    reduce : {"mean", "max", "min", "softmax", "softmin"} or reducer
        Combination of the per-projection costs.

    Returns
    -------
    array (...,)
        The reduced cost.

    Examples
    --------
    A permutation test, which projects the pooled sample once and permutes the projected coordinates:

    >>> import numpy as np, sliced_transport as st
    >>> rng, n = np.random.default_rng(1), 60
    >>> Z = np.concatenate([rng.normal(size=(n, 3)), rng.normal(size=(40, 3)) + 1])
    >>> P = st.Linear()(Z, st.SphereIID().sample(50, 3, rng=0, like=Z))              # (50, 100)
    >>> orders = np.stack([rng.permutation(100) for _ in range(200)])                # (200, 100)
    >>> shuffled = np.moveaxis(P[:, orders], 1, 0)                                   # (200, 50, 100)
    >>> null = st.sliced_cost_from_projections(shuffled[..., :n], shuffled[..., n:])
    >>> observed = st.sliced_cost_from_projections(P[:, :n], P[:, n:])
    >>> bool(observed > null.max())                                                  # the two samples differ
    True
    """
    nx = get_backend(U, V, a, b)
    U = _as_float(nx, U)
    V = _cast_like(nx, V, U)
    if len(U.shape) < 2 or len(V.shape) < 2 or 1 != U.shape[-2] != V.shape[-2] != 1:
        raise ValueError("U and V must have shapes (..., L, n) and (..., L, m), one row per projection, "
                         f"got {tuple(U.shape)}, {tuple(V.shape)}")
    a = _batch_weights(nx, a, U[..., 0, :], "a")
    b = _batch_weights(nx, b, V[..., 0, :], "b")
    if solver is None:
        solver = LineSolver(cost)
    else:
        _check_solver_cost(cost, solver)
    return _reduced(as_reducer(reduce), _solve(solver, U, V, a, b).cost)


@takes_options_of(sliced_cost, "cost")
def sliced_wasserstein(X: Array, Y: Array, a: Array | None = None, b: Array | None = None, *, p: float = 2,
                       n_projections: int | str | AutoProjections = 100, rng=None, **kw) -> Array:
    """Sliced p-Wasserstein distance (reduce(W_p^p over projections))^(1/p).

    Parameters
    ----------
    X, Y : array (n, d) and (m, d)
        Points as rows. More axes are batches: (B, n, d) and (B, m, d) give B distances. For images as points, pass
        ``X.reshape(n, -1)`` or use :func:`convolution_sliced_wasserstein`.
    a, b : array (n,) and (m,), optional
        Weights, nonnegative and with the same total; uniform by default.
    p : float
        Exponent, at least 1. The value is the distance: the root ``1/p`` is taken.
    n_projections : int or "auto"
        Number of random projections, or ``"auto"`` to reach a target error.
    rng : int, generator or JAX key, optional
        Randomness of the projection parameters. An integer gives the same ones at every call. In a
        training loop, create one generator and pass it at every step. JAX needs an integer or a key, and a new key at
        every step. ``numpy.random.seed`` has no effect.
    theta : array (L, d), optional
        Your own projection parameters: directions for the linear projection.
    **kw
        The other options are explained in :func:`sliced_cost`. For the cost ``W_p^p`` of each projection, use
        :func:`sliced_cost_details` with ``cost=p``.

    Returns
    -------
    array (...,)
        The distance, with the root ``1/p``. Differentiable.

    Notes
    -----
    For ``p=2`` with sampled directions, the exact average of the mean term is used in part or in full, which reduces
    the Monte Carlo error. ``split_mean=False`` gives the plain average over the projections, and so does an explicit
    ``theta``.

    References
    ----------
    J. Rabin, G. Peyré, J. Delon, M. Bernot. Wasserstein barycenter and its application to texture mixing.
    SSVM 2011.

    N. Bonneel, J. Rabin, G. Peyré, H. Pfister. Sliced and Radon Wasserstein barycenters of measures. JMIV
    51, 2015.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.random.default_rng(1).normal(size=(2, 500, 3))
    >>> round(float(st.sliced_wasserstein(X, Y[:400] + 1, rng=0)), 3)
    1.094
    >>> round(float(st.sliced_wasserstein(X, Y[:400] + 1, p=1, n_projections=200, rng=0)), 3)
    0.929
    """
    if "cost" in kw:
        raise TypeError("sliced_wasserstein takes p, not cost; use sliced_cost for general costs")
    _check_exponent(p, kw.get("solver"), kw.get("ground_cost"))
    kw = _with_power({**kw, "n_projections": n_projections}, 1.0 / float(p))
    return _root(sliced_cost(X, Y, a, b, cost=p, rng=rng, **kw), p)
