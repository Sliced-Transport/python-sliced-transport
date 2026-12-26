# SPDX-License-Identifier: MIT
"""Sliced OT plan: the reducer-weighted average of the L per-projection 1D plans.

    pi = sum_l omega_l pi^l,    omega = reducer.weights(per-projection costs),

where pi^l is the optimal 1D coupling of projection l, read as a coupling between
the original points (indices i into X, j into Y). P is a transport plan
between a and b (each pi^l is, and the omega_l sum to 1).

:class:`SlicedPlan` stores P in COO form as the concatenation of the L projection
plans: static size L * K (K the 1D plan capacity: at most n + m, and n
without weights and with n == m), duplicates and zero entries allowed, so it is
jit-safe. ``to_dense()`` scatter-adds into (n, m); ``coalesce()`` merges
duplicates (eager numpy / torch / jax only). Plan weights carry no gradient.

Barycentric projection T(x_i) = sum_j P_ij y_j / sum_j P_ij: ``SlicedPlan.barycentric``
scatter-adds over the L * K entries; :func:`sliced_barycentric` accumulates
it chunk of projections by chunk of projections without building the sliced plan.
Averaging over projections contracts T(X) toward the mean of Y: T is not an OT map
(see :func:`sliced_barycentric`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from ._options import checks_options
from .backends import get_backend
from .metric import (
    _as_points,
    _check_chunk_size,
    _flattened,
    _ground_cost,
    _lifted_costs,
    _lifted_values,
    _prepare,
    _project,
    _quantile_solver,
    _resolve_solver,
    _sample,
    _solve,
)
from .reducers import Mean, as_reducer
from .solvers import Plan1D
from .solvers._common import (
    _as_float,
    _barycentric,
    _barycentric_sums,
    _cast_like,
    _divide_mass,
    _index_dtype,
    _pair_keys,
    _prepare_values,
    _readable,
)

__all__ = [
    "SlicedPlan", "lifted_sliced_ot", "sliced_barycentric", "sliced_plan",
]

Array = Any


@dataclass(frozen=True, eq=False)
class SlicedPlan:
    """Transport plan as a list of entries: entry k moves the mass ``w[k]`` from ``X[i[k]]`` to ``Y[j[k]]``.

    :meth:`to_dense` gives the (n, m) matrix. Each of the L projections has K entries: n for two clouds of the same size
    without weights, min(n, m) with a partial solver, otherwise n + m (always with ``quantile`` or an unbalanced
    solver), some of them with mass 0.

    Parameters
    ----------
    i, j, w : arrays (L * K,)
        Source indices, target indices and masses (no gradient). There are fewer entries after
        :meth:`coalesce`, which merges them, or with ``chunk_size``, which leaves
        out the projections of weight 0. Otherwise, entry
        ``l * K + k`` is entry k of projection l's 1D plan with its mass scaled by
        ``slice_weights[l]``; see :class:`~sliced_transport.Plan1D` for the
        layout of the K entries of a projection (order, duplicates, zero-mass
        padding).
    n, m : int
        Number of source and target points.
    theta : array (L, ...) or None
        Projection parameters of the projections (sampled or given).
    slice_weights : array (L,) or None
        Reducer weights ``omega`` of the projections (sum to 1, no gradient).
    costs : array (L,) or None
        Costs of the projections (no gradient): 1D costs, or lifted ones with a ground cost.
    slices : Plan1D or None
        Per-projection 1D plans with batch shape (L,) and unscaled masses (each a
        coupling of ``a`` and ``b``), only with
        ``sliced_plan(..., return_slices=True)``. ``slices[l]`` is the plan of
        projection l and the sliced plan is ``sum_l slice_weights[l] * slices[l]``.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> plan = st.sliced_plan(np.eye(2), np.eye(2)[::-1] + 1, rng=0).coalesce()
    >>> plan.i.tolist(), plan.j.tolist(), plan.w.round(3).tolist()  # X[0] to Y[1], X[1] to Y[0]
    ([0, 1], [1, 0], [0.5, 0.5])
    """

    i: Array
    j: Array
    w: Array
    n: int
    m: int
    theta: Array = None
    slice_weights: Array = None
    costs: Array = None
    slices: Plan1D | Any = None

    def __repr__(self):
        shape = tuple(getattr(self.w, "shape", ()))
        batch = f"batch={shape[:-1]}, " if len(shape) > 1 else ""
        return f"SlicedPlan(n={self.n}, m={self.m}, {batch}{shape[-1] if shape else '?'} entries)"

    def to_dense(self) -> Array:
        """Dense coupling of shape (n, m) (duplicates summed), or (..., n, m) after ``jax.vmap``. jit-safe."""
        nx = get_backend(self.w)
        return nx.scatter_add_2d((*self.w.shape[:-1], self.n, self.m), self.i, self.j, self.w)

    def barycentric(self, values: Array, *, transpose: bool = False) -> Array:
        """Barycentric projection ``T_i = sum_j P_ij values_j / sum_j P_ij``, from the entries.

        ``transpose=True`` gives ``S_j = sum_i P_ij values_i / sum_i P_ij``. ``values``
        has shape (m, ...) (or (n, ...) with ``transpose=True``) and is
        differentiable; the result is (n, ...) (or (m, ...)), 0 on rows of zero
        mass. The dense (n, m) plan is never built. This is not an OT map:
        see :func:`sliced_barycentric`.
        """
        return _barycentric(get_backend(self.w, values), self.i, self.j, self.w, self.n, self.m, values,
                            transpose)

    def coalesce(self) -> SlicedPlan:
        """Merge duplicate (i, j) entries and drop zero-mass entries; sorted by (i, j).

        The output size depends on the data, so this is not jit-safe (eager
        only). ``theta``, ``slice_weights``, ``costs`` and ``slices`` are kept.
        """
        nx = get_backend(self.w)
        if not all(map(nx.is_concrete, (self.i, self.j, self.w))):
            raise ValueError("SlicedPlan.coalesce is not supported inside jax transformations (jit, vmap)")
        if len(self.w.shape) > 1:
            raise ValueError(f"coalesce takes one plan, got a batch {tuple(self.w.shape[:-1])} of plans from jax.vmap: "
                             "select one, for example the first with jax.tree_util.tree_map(lambda z: z[0], plan)")
        keep = self.w != 0
        idx = nx.dtype(self.i)
        key, pairs = _pair_keys(nx, self.i[keep], self.j[keep], self.n, self.m)
        key, w = nx.coalesce(key, self.w[keep])
        i, j = pairs(key)
        return replace(self, i=nx.astype(i, idx), j=nx.astype(j, idx), w=w)


def _prepare_solve(X, Y, a, b, theta, projection, cost, solver, quantile, sampler, n_projections, rng, lift=None):
    """The inputs of a plan between two clouds, as :func:`_prepare` returns them, and the 1D solver."""
    nx, X, Y, a, b, theta, projection = _prepare(X, Y, a, b, theta, projection, batched=False)
    solver = _resolve_solver(projection, cost, _quantile_solver(projection, cost, solver, quantile, lift))
    theta = _sample(X, projection, sampler, n_projections, rng) if theta is None else theta
    return nx, X, Y, a, b, theta, projection, solver


@checks_options
def sliced_plan(
    X: Array,
    Y: Array,
    a: Array | None = None,
    b: Array | None = None,
    *,
    projection=None,
    n_projections: int = 100,
    theta: Array | None = None,
    sampler=None,
    rng=None,
    cost=2.0,
    solver=None,
    reduce="mean",
    ground_cost=None,
    output: str = "coo",
    return_slices: bool = False,
    index_dtype: str | None = None,
    quantile=None,
    chunk_size: int | None = None,
) -> Array:
    """Sliced transport plan between (X, a) and (Y, b).

    Parameters
    ----------
    X, Y, a, b, projection, n_projections, theta, sampler, rng, cost, solver, reduce
        As in :func:`sliced_transport.sliced_cost`, without batches and with an integer ``n_projections``.
    ground_cost : {"euclidean", "sphere_geodesic"} or callable c(x, y), optional
        Combine the projections by the lifted costs of their plans (as in
        :func:`sliced_transport.sliced_cost`): with ``reduce="min"`` the plan
        of the projection that is cheapest in the original space. ``costs`` then
        holds the lifted costs.
    output : {"coo", "dense"}
        ``"coo"``: a :class:`SlicedPlan` with L * K entries (jit-safe), which
        also holds ``theta``, the reducer ``slice_weights`` and the per-projection
        ``costs``. ``"dense"``: the (n, m) array.
    return_slices : bool
        Also keep the per-projection 1D plans in ``SlicedPlan.slices`` (a
        :class:`~sliced_transport.Plan1D` of batch shape (L,), sharing the
        index arrays of the flat plan). Requires ``output="coo"``.
    index_dtype : {None, "int32", "int64"}
        Integer type of ``i`` and ``j``. ``None`` keeps the solver's; ``"int64"`` needs
        ``jax_enable_x64`` on jax.
    quantile : quantile estimator of point clouds, optional
        Estimate used on every projection instead of the empirical quantile function, as in
        :func:`~sliced_transport.sliced_cost`. The marginals of the plan are then the weights that the estimated
        distribution functions give to the points: close to a and b, not equal.
    chunk_size : int, optional
        Compute ``chunk_size`` projections at a time, to use less memory. The plan is the same. Outside jit, only the
        entries of the projections with a positive weight are kept, for example those of one projection with
        ``reduce="min"``. Reducers other than ``"mean"`` need one extra pass for the costs.
        Not with ``return_slices=True``.

    Returns
    -------
    SlicedPlan or array (n, m)

    References
    ----------
    X. Liu, R. Díaz Martín, Y. Bai, A. Shahbazi, M. Thorpe, A. Aldroubi, S. Kolouri. Expected sliced
    transport plans. ICLR 2025, arXiv:2410.12176.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> rng = np.random.default_rng(0)
    >>> X, Y = rng.normal(size=(6, 2)), rng.normal(size=(4, 2)) + 1
    >>> P = st.sliced_plan(X, Y, rng=0).to_dense()  # P[i, j]: the mass from X[i] to Y[j]
    >>> P.shape, np.allclose(P.sum(1), 1 / 6), np.allclose(P.sum(0), 1 / 4)
    ((6, 4), True, True)
    """
    if output not in ("coo", "dense"):
        raise ValueError(f"output must be 'coo' or 'dense', got {output!r}")
    if return_slices and output != "coo":
        raise ValueError("return_slices=True requires output='coo'")
    chunk_size = _check_chunk_size(chunk_size)
    if return_slices and chunk_size is not None:
        raise ValueError("return_slices=True keeps the plans of all projections, so it takes no chunk_size")
    reducer = as_reducer(reduce)
    lift = None if ground_cost is None else _ground_cost(ground_cost, cost, solver)
    nx, X, Y, a, b, theta, projection, solver = _prepare_solve(X, Y, a, b, theta, projection, cost, solver, quantile,
                                                               sampler, n_projections, rng, lift)
    idx = None if index_dtype is None else _index_dtype(nx, index_dtype, X.shape[0], Y.shape[0])
    if chunk_size is not None and chunk_size < theta.shape[0]:
        return _plan_in_chunks(nx, X, Y, a, b, projection, theta, solver, reducer, lift, output, idx, chunk_size)
    res = _solve(solver, _project(projection, X, theta), _project(projection, Y, theta), a, b, True)
    plan = res.plan
    if idx is not None:
        plan = Plan1D(nx.astype(plan.i, idx), nx.astype(plan.j, idx), plan.w, plan.n, plan.m)
    if lift is None:
        costs = nx.stop_gradient(res.cost)
    else:
        stopped = (None if z is None else nx.stop_gradient(z) for z in (X, Y, a, b))
        costs = _lifted_values(nx, lift, solver, *stopped, res.plan)
    slice_weights = _plan_weights(nx, reducer, costs)
    w = nx.stop_gradient(plan.w * slice_weights[..., None])
    out = SlicedPlan(plan.i.reshape(-1), plan.j.reshape(-1), w.reshape(-1), plan.n, plan.m,
                     theta=theta, slice_weights=slice_weights, costs=costs)
    if output == "dense":
        return out.to_dense()
    if return_slices:
        out = replace(out, slices=Plan1D(plan.i, plan.j, nx.stop_gradient(plan.w), plan.n, plan.m))
    return out


def _plan_weights(nx, reducer, costs):
    """The weights of the projections, refused if they do not sum to 1: the plan would lose or gain mass."""
    weights = reducer.weights(costs)
    values = _readable(nx, weights)
    if values is not None and (abs(values.sum(-1) - 1) > 1e-3).any():
        raise ValueError(f"the weights of {reducer!r} must sum to 1 over the projections, got "
                         f"{float(values.sum(-1).max()):.3g}")
    return weights


def _chunks_of_entries(nx, X, Y, a, b, projection, theta, solver, reducer, lift, chunk_size, info):
    """Entries ``(i, j, w)`` of the sliced plan, from ``chunk_size`` projections at a time and without gradient.

    At the end, ``info`` holds the ``costs`` and the ``slice_weights`` of all projections.
    """
    X, Y, a, b, theta = (None if z is None else nx.stop_gradient(z) for z in (X, Y, a, b, theta))
    L = theta.shape[0]
    chunks = [(s, min(s + chunk_size, L)) for s in range(0, L, chunk_size)]
    projection, U, V = _flattened(nx, projection, X, Y)
    lift, X, Y = _flattened(nx, lift, X, Y, check=True)

    def solve(s, e, return_plan):
        th = theta[s:e]
        res = _solve(solver, _project(projection, U, th), _project(projection, V, th), a, b, return_plan)
        return res.plan, res.cost if lift is None else _lifted_values(nx, lift, solver, X, Y, a, b, res.plan)

    slice_weights, seen = None, []
    if not isinstance(reducer, Mean):
        seen = [solve(s, e, lift is not None)[1] for s, e in chunks]
        slice_weights = _plan_weights(nx, reducer, nx.concat(seen))
    for s, e in chunks:
        keep = None
        if slice_weights is not None:
            k = slice_weights.shape[0] // L
            sw = slice_weights[s * k:e * k]
            if not nx.static_shapes(sw):
                keep = sw != 0
                if not bool(keep.any()):
                    continue
        plan, cost = solve(s, e, True)
        if slice_weights is None:
            seen.append(cost)
            sw = nx.full((1,), 1.0 / (L * (cost.shape[0] // (e - s))), like=cost)
        shape = (cost.shape[0], plan.i.shape[-1])
        i, j, w = (nx.broadcast_to(z, shape) for z in (plan.i, plan.j, plan.w * sw[:, None]))
        if keep is not None:
            i, j, w = i[keep], j[keep], w[keep]
        yield i.reshape(-1), j.reshape(-1), w.reshape(-1)
    info["costs"] = nx.concat(seen)
    info["slice_weights"] = reducer.weights(info["costs"]) if slice_weights is None else slice_weights


def _plan_in_chunks(nx, X, Y, a, b, projection, theta, solver, reducer, lift, output, idx, chunk_size):
    """The plan of :func:`sliced_plan` from ``chunk_size`` projections at a time."""
    n, m, info = X.shape[0], Y.shape[0], {}
    chunks = _chunks_of_entries(nx, X, Y, a, b, projection, theta, solver, reducer, lift, chunk_size, info)
    if output == "dense":
        dense = None
        for i, j, w in chunks:
            if dense is None:
                dense = nx.scatter_add_2d((n, m), i, j, w)
            else:
                dense = nx.add_at(dense, i, j, w)
        return dense
    entries = [(i, j, w) if idx is None else (nx.astype(i, idx), nx.astype(j, idx), w) for i, j, w in chunks]
    i, j, w = (nx.concat(list(parts)) for parts in zip(*entries))
    return SlicedPlan(i, j, w, n, m, theta=nx.stop_gradient(theta), **info)


@checks_options
def lifted_sliced_ot(
    X: Array,
    Y: Array,
    a: Array | None = None,
    b: Array | None = None,
    *,
    ground_cost,
    projection=None,
    reduce="min",
    n_projections: int = 100,
    theta: Array | None = None,
    sampler=None,
    rng=None,
    cost=2.0,
    solver=None,
    quantile=None,
    chunk_size: int | None = None,
) -> tuple[Array, SlicedPlan]:
    """Lifted sliced OT: the plans of the projected problems, priced by a ground cost of the original space.

    The lifted counterpart of :func:`~sliced_transport.sliced_cost`, for every
    projection of the library. Each projection's 1D plan is a coupling of (X, a)
    and (Y, b); the projections are compared and combined by their cost under
    ``ground_cost``. The result is a coupling, so the value is an upper bound
    of the OT cost with this ground cost. With an unbalanced or a partial
    solver, the plan is a coupling of the kept mass, and the value includes the
    price of the rest, see :func:`~sliced_transport.lifted_unbalanced_ot`.

    Parameters
    ----------
    X, Y, a, b, projection, n_projections, theta, sampler, rng, cost, solver
        As in :func:`~sliced_transport.sliced_cost` (unbatched).
    ground_cost : {"euclidean", "sphere_geodesic"} or callable c(x, y)
        Required. Cost of pairs of points of the original space, e.g.
        ``lifted.Euclidean(2)``, ``lifted.BuresWasserstein()``.
        See :mod:`sliced_transport.lifted`.
    reduce : {"min", "mean", ...} or reducer
        ``"min"``: the plan of the cheapest projection; ``"mean"``: the average plan;
        ``reducers.SmallestK(k)``: the average of the k cheapest.
    quantile : quantile estimator of point clouds, optional
        Estimate used on every projection instead of the empirical quantile function, as in
        :func:`~sliced_transport.sliced_cost`. The marginals of the plan are then the weights that the estimated
        distribution functions give to the points: close to a and b, not equal.
    chunk_size : int, optional
        Compute ``chunk_size`` projections at a time, to use less memory. The plan is the same. Outside jit, only the
        entries of the projections with a positive weight are kept, for example those of one projection with
        ``reduce="min"``. Reducers other than ``"mean"`` need one extra pass for the costs.

    Returns
    -------
    value : array ()
        ``sum_ij P_ij c(X_i, Y_j)``, differentiable in X and Y (the coupling
        is held fixed).
    plan : SlicedPlan
        The coupling P in COO form (coalesced outside jit); ``plan.costs``
        are the lifted costs of all projections.

    References
    ----------
    G. Mahey, L. Chapel, G. Gasso, C. Bonet, N. Courty. Fast optimal transport through sliced generalized
    Wasserstein geodesics. NeurIPS 2023, arXiv:2307.01770.

    X. Liu, R. Díaz Martín, Y. Bai, A. Shahbazi, M. Thorpe, A. Aldroubi, S. Kolouri. Expected sliced
    transport plans. ICLR 2025, arXiv:2410.12176.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.array([[0.0, 0.0], [0.0, 1.0]]), np.array([[3.0, 1.0], [3.0, 0.0]])
    >>> value, plan = st.lifted_sliced_ot(X, Y, ground_cost="euclidean", rng=0)
    >>> round(float(value), 3), plan.to_dense().round(3).tolist()  # every point moves by 3
    (9.0, [[0.0, 0.5], [0.5, 0.0]])
    """
    lift = _ground_cost(ground_cost, cost, solver)
    projection, X, Y = _as_points(X, Y, projection)
    plan = sliced_plan(X, Y, a, b, projection=projection, n_projections=n_projections, theta=theta, sampler=sampler,
                       rng=rng, cost=cost, solver=solver, reduce=reduce, ground_cost=lift,
                       quantile=quantile, chunk_size=chunk_size)
    nx = get_backend(X, Y, plan.w)
    if not any(map(nx.static_shapes, (plan.i, plan.j, plan.w))):
        plan = plan.coalesce()
    X = _as_float(nx, X)
    Y = _cast_like(nx, Y, X)
    pairs = Plan1D(plan.i[None], plan.j[None], plan.w[None], plan.n, plan.m)
    a, b = (None if z is None else _cast_like(nx, z, X) for z in (a, b))
    if getattr(solver, "objective", "regularized") == "transport":
        return _lifted_costs(nx, lift, X, Y, pairs)[0], plan
    return _lifted_values(nx, lift, solver, X, Y, a, b, pairs)[0], plan


_CHUNK_ELEMS = 1 << 22


def sliced_barycentric(
    X: Array,
    Y: Array,
    a: Array | None = None,
    b: Array | None = None,
    *,
    values: Array | None = None,
    transpose: bool = False,
    projection=None,
    n_projections: int = 100,
    theta: Array | None = None,
    sampler=None,
    rng=None,
    cost=2.0,
    solver=None,
    reduce="mean",
    chunk_size: int | None = None,
    quantile=None,
) -> Array:
    """Barycentric projection of the sliced plan, accumulated without building it.

    Computes ``T(x_i) = sum_j P_ij y_j / sum_j P_ij`` for the sliced plan
    ``pi = sum_l omega_l pi^l`` of :func:`sliced_plan`, projection chunk by projection
    chunk: each chunk's 1D plans are scatter-added into an (n, d)
    accumulator and dropped, so memory is ``O(n d)`` plus one chunk, never
    the L * K entries of the sliced plan or a dense (n, m) array. The result
    equals ``sliced_plan(...).barycentric(values)`` up to rounding.

    Parameters
    ----------
    X, Y, a, b, projection, n_projections, theta, sampler, rng, cost, solver, reduce
        As in :func:`sliced_transport.sliced_cost`, without batches and with an integer ``n_projections``.
    values : array (m, ...), optional
        Values averaged over the plan (default ``Y``; with ``transpose=True``,
        (n, ...), default ``X``), e.g. colors attached to the target points.
    transpose : bool
        Return ``S(y_j) = sum_i P_ij x_i / sum_i P_ij`` (m, ...) instead.
    chunk_size : int, optional
        Projections per chunk. Default: about ``2**22 / (n + m)`` projections (all of
        them for small problems). Reducers other than ``"mean"`` need the
        costs of all projections first, which costs one extra cost-only pass.
    quantile : quantile estimator of point clouds, optional
        Estimate used on every projection instead of the empirical quantile function, as in
        :func:`~sliced_transport.sliced_cost`. The marginals of the plan are then the weights that the estimated
        distribution functions give to the points: close to a and b, not equal.

    Returns
    -------
    array (n, ...) or (m, ...)
        Rows of zero mass are 0.

    Notes
    -----
    **This is not an optimal transport map.** Each projection's plan matches
    points that are close along one direction only, and averaging the
    matched points over many directions contracts ``T(X)`` toward the mean
    of ``Y`` (in high dimension the sliced plan is close to the independent
    coupling and ``T(x) ~ mean(Y)`` for every x). ``T`` does not push ``a``
    to ``b``. To move ``X`` onto ``Y``, iterate one-dimensional
    displacements along fresh directions instead (iterative distribution
    transfer / sliced Wasserstein flow, see the user guide), e.g. gradient
    steps on :func:`sliced_transport.sliced_cost`.

    Gradients flow to ``values`` (default ``Y``) only: the plan is
    piecewise constant in ``X``, ``Y`` and ``theta``. jit-safe on JAX (the
    chunk loop is unrolled).

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.array([[0.0], [4.0]]), np.array([[0.0], [2.0], [4.0], [6.0]])
    >>> st.sliced_barycentric(X, Y, rng=0).round(3).tolist()  # the means of 0, 2 and of 4, 6
    [[1.0], [5.0]]
    >>> st.sliced_barycentric(X, Y, values=np.array([1.0, 2.0, 3.0, 3.0]), rng=0).round(3).tolist()
    [1.5, 3.0]
    """
    reducer = as_reducer(reduce)
    if values is None:
        values = X if transpose else Y
    nx, X, Y, a, b, theta, projection, solver = _prepare_solve(X, Y, a, b, theta, projection, cost, solver, quantile,
                                                               sampler, n_projections, rng)
    n, m = X.shape[0], Y.shape[0]
    chunk_size = _check_chunk_size(chunk_size) or max(1, _CHUNK_ELEMS // (n + m))
    values = _prepare_values(nx, values, X, n if transpose else m)
    n_out = m if transpose else n
    num = mass = 0.0
    for i, j, w in _chunks_of_entries(nx, X, Y, a, b, projection, theta, solver, reducer, None, chunk_size, {}):
        src, dst = (i, j) if transpose else (j, i)
        num_c, mass_c = _barycentric_sums(nx, src, dst, w, n_out, values)
        num, mass = num + num_c, mass + mass_c
    return _divide_mass(nx, num, mass)
