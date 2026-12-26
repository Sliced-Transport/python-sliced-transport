# SPDX-License-Identifier: MIT
"""Sliced unbalanced and sliced partial optimal transport, for clouds that should not be matched entirely.

- :func:`sliced_unbalanced_ot`: an unbalanced problem on every projection, so a point can lose its mass on some
  projections and keep it on others.
- :func:`unbalanced_sliced_ot`: the points are reweighted once, for all projections. The new weights show the
  outliers.
- :func:`sliced_partial_ot`: a chosen number of points is matched on every projection, or a price is paid for each
  unmatched point.

:func:`lifted_unbalanced_ot` and :func:`lifted_partial_ot` are the lifted versions: they give a plan between the
original points, and an upper bound of the unbalanced or partial cost of the original space.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from ._options import takes_options_of, user_line
from .backends import get_backend
from .costs import as_convex_cost
from .metric import _prepare, _project, _sample, sliced_cost
from .plan import SlicedPlan, lifted_sliced_ot
from .solvers._common import _check_host, _check_line, _check_objective, _readable
from .solvers.line import solve_line
from .solvers.partial import PartialCircleSolver, PartialLineSolver
from .solvers.unbalanced import (
    LinePotentials,
    UnbalancedLineSolver,
    _as_penalties,
    _host,
    host_weights,
    solve_dual,
    transport_reweighted,
)

Array = Any

__all__ = ["lifted_partial_ot", "lifted_unbalanced_ot", "sliced_partial_ot", "sliced_unbalanced_ot",
           "unbalanced_sliced_ot"]


def _no_solver(name, kw):
    for key, instead in (("solver", "p"), ("cost", "p"), ("ground_cost", name.replace("sliced", "lifted", 1))):
        if key in kw:
            raise TypeError(f"{name} takes no {key}; use {instead}")


@takes_options_of(sliced_cost, "cost", "solver", "ground_cost", "split_mean", "quantile")
def sliced_unbalanced_ot(X: Array, Y: Array, a: Array | None = None, b: Array | None = None, *, reg_m,
                         p: float = 2, rtol: float = 1e-5, max_iter: int = 200,
                         objective: str = "regularized", **kw) -> Array:
    """Sliced unbalanced OT: the average over the projections of the 1D unbalanced costs.

    A point has its own new weight on every projection. In :func:`unbalanced_sliced_ot`, it has one for all of them.

    It needs the values of the arrays, so it does not run inside ``jax.jit``.

    Parameters
    ----------
    X, Y, a, b
        As in :func:`~sliced_transport.sliced_cost`. The total masses of a and b may differ.
    reg_m : float or pair of floats
        Price of changing the mass of the two clouds, see :class:`~sliced_transport.UnbalancedLineSolver`.
        Compare it with the transport costs ``|u - v|^p``: a point that is much farther than that loses its mass.
    p : float
        Exponent of the 1D cost.
    rtol, max_iter : float, int
        Accuracy of the 1D problems.
    objective : {"regularized", "transport"}
        ``"regularized"`` returns the transport cost plus the prices, ``"transport"`` only the transport cost of
        the same solution. It is small when little mass is kept, and it has no gradient in the weights.
        The reducer combines the returned costs.
    **kw
        Other arguments of :func:`~sliced_transport.sliced_cost`: ``projection`` (on the line),
        ``n_projections``, ``rng``, ``reduce``...

    Returns
    -------
    array (...,)
        The cost, without a p-th root. Differentiable in the points and the weights.

    References
    ----------
    C. Bonet, K. Nadjahi, T. Séjourné, K. Fatras, N. Courty. Slicing unbalanced optimal transport. TMLR 2025.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X = np.random.default_rng(0).normal(size=(50, 2))
    >>> a, b = np.full(50, 1 / 50), np.full(50, 2 / 50)                  # total masses 1 and 2
    >>> round(float(st.sliced_unbalanced_ot(X, X, a, b, reg_m=1.0, rng=0)), 3)  # (sqrt(2) - 1) ** 2
    0.172
    """
    _no_solver("sliced_unbalanced_ot", kw)
    return sliced_cost(X, Y, a, b, solver=UnbalancedLineSolver(reg_m, p, rtol=rtol, max_iter=max_iter,
                                                               objective=objective), **kw)


def unbalanced_sliced_ot(X: Array, Y: Array, a: Array | None = None, b: Array | None = None, *, reg_m,
                         p: float = 2, projection=None, n_projections: int = 100, theta: Array | None = None,
                         sampler=None, rng=None, rtol: float = 1e-4, max_iter: int = 200,
                         return_weights: bool = False,
                         objective: str = "regularized") -> Array:
    """Unbalanced sliced OT: the points are reweighted once, then compared with the sliced cost.

    The value is ``min_{A, B} SW_p^p(A, B) + rho_1 KL(A | a) + rho_2 KL(B | b)``. Unlike in
    :func:`sliced_unbalanced_ot`, a point has the same new weight on all projections.

    It needs the values of the arrays, so it does not run inside ``jax.jit``.

    Parameters
    ----------
    X, Y, a, b, projection, n_projections, theta, sampler, rng
        As in :func:`~sliced_transport.sliced_cost`, without batches. The projection must be on the line.
    reg_m, p : float or pair of floats, float
        As in :func:`sliced_unbalanced_ot`.
    rtol, max_iter : float, int
        Relative duality gap to reach (1e-4 by default), and maximum number of iterations. Each one solves a 1D problem
        per projection, for one pair of new weights shared by all projections.
    return_weights : bool
        Also return the new weights A (n,) and B (m,), which have the same total mass. A small ratio ``A / a``
        marks an outlier.
    objective : {"regularized", "transport"}
        As in :func:`sliced_unbalanced_ot`.

    Returns
    -------
    value : array ()
        The cost, without a p-th root. Differentiable in the points and the weights.
    A, B : arrays (n,), (m,)
        Only with ``return_weights=True``. No gradient.

    References
    ----------
    C. Bonet, K. Nadjahi, T. Séjourné, K. Fatras, N. Courty. Slicing unbalanced optimal transport. TMLR 2025.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.random.default_rng(0).normal(size=(2, 40, 2))
    >>> Y[7] = 100.0                                                     # an outlier
    >>> value, A, B = st.unbalanced_sliced_ot(X, Y, reg_m=1.0, return_weights=True, rng=0)
    >>> int(np.argmin(B)), bool(B[7] < 1e-6)                             # it loses its mass
    (7, True)
    """
    penalties, h = _as_penalties(reg_m), as_convex_cost(p, "unbalanced_sliced_ot")
    _check_objective(objective)
    nx, X, Y, a, b, theta, projection = _prepare(X, Y, a, b, theta, projection, batched=False)
    _check_line(projection, "unbalanced_sliced_ot needs")
    _check_host(nx, "unbalanced_sliced_ot", X, Y, a, b)
    if theta is None:
        theta = _sample(X, projection, sampler, n_projections, rng)
    u, v = _project(projection, X, theta), _project(projection, Y, theta)
    (L, n), m = u.shape, v.shape[-1]
    potentials, slices = LinePotentials(_host(nx, u), _host(nx, v), h), np.arange(L)

    def average(_, A, B):
        f, g = potentials(slices, np.broadcast_to(A, (L, n)), np.broadcast_to(B, (L, m)))
        return f.mean(0, keepdims=True), g.mean(0, keepdims=True)

    f, g, _ = solve_dual(average, host_weights(nx, a, (1, n), "a"), host_weights(nx, b, (1, m), "b"), penalties,
                         float(rtol), int(max_iter))
    res, mass, price, A, B = transport_reweighted(nx, u, v, a, b, f[0], g[0], penalties, h)
    value = mass * nx.mean(res.cost)
    if objective == "regularized":
        value = value + price
    _warn_if_removed(nx, a, b, A)
    return (value, A, B) if return_weights else value


def _warn_if_removed(nx, a, b, A):
    """Warn when almost no mass is left: the weights then say nothing about the points."""
    kept = _readable(nx, nx.sum(A))
    if kept is None:
        return
    masses = [1.0 if w is None else float(_host(nx, w).sum()) for w in (a, b)]
    if kept.sum() < 1e-2 * min(masses):
        warnings.warn(f"only {float(kept.sum()):.2g} of the mass is left: reg_m is small compared with the transport "
                      "costs. Rescale the points, or increase reg_m", stacklevel=user_line())


def _partial_solver(n_matched, penalty, p, objective, kw):
    """The partial solver for the line or the circle, whichever the projection in ``kw`` maps to."""
    if getattr(kw.get("projection"), "topology", None) != "circle":
        return PartialLineSolver(n_matched, penalty, p, objective=objective)
    if p != 1:
        raise ValueError(f"partial OT on the circle needs p=1, got p={p!r}")
    return PartialCircleSolver(n_matched, penalty, objective=objective)


@takes_options_of(sliced_cost, "a", "b", "cost", "solver", "ground_cost", "split_mean", "quantile")
def sliced_partial_ot(X: Array, Y: Array, *, n_matched: int | None = None, penalty: float | None = None,
                      p: float = 2, objective: str = "regularized", **kw) -> Array:
    """Sliced partial OT: on every projection only some of the points are matched.

    Every point has the mass 1 / max(n, m). Give exactly one of ``n_matched`` and ``penalty``.

    It needs the values of the arrays, so it does not run inside ``jax.jit``.

    Parameters
    ----------
    X, Y : arrays (..., n, d), (..., m, d)
        The clouds. Weights are not supported.
    n_matched : int, optional
        Number of points of each cloud matched on every projection.
    penalty : float, optional
        Price of a unit of unmatched mass, in the unit of ``|u - v|^p``.
    p : float
        Exponent of the 1D cost. A projection on the circle, such as ``SphereToCircle()``, needs ``p=1``. For ``p=1``
        several matchings have the same 1D cost; the plan is one without crossings.
    objective : {"regularized", "transport"}
        With ``penalty``, ``"transport"`` returns the cost of the matched pairs without the price of the others. With
        ``n_matched`` there is no price, and both are equal.
    **kw
        Other arguments of :func:`~sliced_transport.sliced_cost`: ``projection``,
        ``n_projections``, ``rng``, ``reduce``...

    Returns
    -------
    array (...,)
        The cost, without a p-th root. Differentiable in the points. For a plan, use
        :func:`lifted_partial_ot`.

    References
    ----------
    N. Bonneel, D. Coeurjolly. SPOT: Sliced partial optimal transport. ACM Transactions on Graphics 38, 2019.

    Y. Bai, B. Schmitzer, M. Thorpe, S. Kolouri. Sliced optimal partial transport. CVPR 2023.

    S. Kolouri. Partial optimal transport on the circle for all transported masses in O(N log N).
    arXiv:2608.23910, 2026.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X = np.random.default_rng(0).normal(size=(30, 2))
    >>> Y = np.concatenate([X[:25] + 0.1, np.full((5, 2), 50.0)])     # the last 5 rows are far away
    >>> value = st.sliced_partial_ot(X, Y, n_matched=25, rng=0)
    >>> float(st.sliced_cost(X, Y, rng=0)) > 100, float(value) < 0.1
    (True, True)
    """
    _no_solver("sliced_partial_ot", kw)
    if "a" in kw or "b" in kw:
        raise TypeError("sliced_partial_ot takes no weights; use sliced_unbalanced_ot for weighted points")
    return sliced_cost(X, Y, solver=_partial_solver(n_matched, penalty, p, objective, kw), **kw)


@takes_options_of(lifted_sliced_ot, "cost", "solver", "quantile")
def lifted_unbalanced_ot(X: Array, Y: Array, a: Array | None = None, b: Array | None = None, *, reg_m,
                         ground_cost="euclidean", reduce="min", reweight: str = "projection", p: float = 2,
                         projection=None, n_projections: int = 100, theta: Array | None = None, sampler=None,
                         rng=None, rtol: float = 1e-5, max_iter: int = 200, objective: str = "regularized",
                         **kw) -> tuple[Array, SlicedPlan]:
    """Unbalanced plan between the original points, from the unbalanced plans of the projections.

    The lifted version of :func:`sliced_unbalanced_ot` and :func:`unbalanced_sliced_ot`. A plan P of a projection is a
    plan between the points of X and Y, with the marginals A and B, and costs
    ``sum_ij P_ij c(X_i, Y_j) + rho_1 KL(A | a) + rho_2 KL(B | b)``. This is an upper bound of the unbalanced OT
    cost of the original space with the ground cost c.

    It needs the values of the arrays, so it does not run inside ``jax.jit``.

    Parameters
    ----------
    X, Y, a, b, reg_m, p, projection, n_projections, theta, sampler, rng, max_iter
        As in :func:`unbalanced_sliced_ot`.
    rtol : float
        Relative duality gap to reach, 1e-5 by default as in :func:`sliced_unbalanced_ot`.
    ground_cost, reduce, chunk_size
        As in :func:`~sliced_transport.lifted_sliced_ot`. ``"euclidean"`` is ``|x - y|^p``.
    reweight : {"projection", "once"}
        ``"projection"``: every projection changes the mass in its own way. ``"once"``: the points are reweighted once
        for all projections, as in :func:`unbalanced_sliced_ot`.
    objective : {"regularized", "transport"}
        ``"transport"`` returns ``sum_ij P_ij c(X_i, Y_j)`` without the prices. This is not an upper bound. The
        projections are still compared by their full cost.

    Returns
    -------
    value : array ()
        The cost, without a p-th root. Differentiable in the points, with the plan held fixed. As the plan is not
        optimal for the ground cost, this leaves out the effect of a change of the masses.
    plan : SlicedPlan
        The plan. Its marginals are the new weights. ``plan.costs`` are the costs of all projections.

    References
    ----------
    C. Bonet, K. Nadjahi, T. Séjourné, K. Fatras, N. Courty. Slicing unbalanced optimal transport. TMLR 2025.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.array([[0.0, 0.0], [1.0, 0.0], [90.0, 90.0]]), np.array([[0.0, 0.0], [1.0, 0.0]])
    >>> value, plan = st.lifted_unbalanced_ot(X, Y, reg_m=1.0, rng=0)
    >>> plan.to_dense().round(2).tolist()                             # the far point loses its mass
    [[0.41, 0.0], [0.0, 0.41], [0.0, 0.0]]
    """
    if reweight not in ("projection", "once"):
        raise ValueError(f"reweight must be 'projection' or 'once', got {reweight!r}")
    for key in ("solver", "cost"):
        if key in kw:
            raise TypeError(f"lifted_unbalanced_ot takes no {key}; use p")
    solver = UnbalancedLineSolver(reg_m, p, rtol=rtol, max_iter=max_iter, objective=objective)
    kw.update(ground_cost=ground_cost, reduce=reduce, projection=projection, sampler=sampler, rng=rng)
    if reweight == "projection":
        return lifted_sliced_ot(X, Y, a, b, solver=solver, cost=p, theta=theta, n_projections=n_projections, **kw)
    if theta is None:
        nx, X1, _, _, _, _, resolved = _prepare(X, Y, a, b, None, projection, batched=False)
        theta = _sample(X1, resolved, sampler, n_projections, rng)
    _, A, B = unbalanced_sliced_ot(X, Y, a, b, reg_m=reg_m, p=p, projection=projection, theta=theta, rtol=rtol,
                                   max_iter=max_iter, return_weights=True)
    nx = get_backend(A)
    A, B = nx.stop_gradient(A), nx.stop_gradient(B)
    return lifted_sliced_ot(X, Y, a, b, solver=_FixedMarginals(A, B, solver), cost=p, theta=theta, **kw)


class _FixedMarginals:
    """Balanced plans between given weights (A, B) of equal mass, with the mass prices of ``solver``."""

    topology = "line"

    def __init__(self, A, B, solver):
        self.A, self.B, self.cost = A, B, solver.cost
        self.mass_price, self.objective = solver.mass_price, solver.objective

    def solve(self, u, v, a=None, b=None, *, return_plan=False, check_mass=None):
        return solve_line(u, v, self.A, self.B, cost=self.cost, return_plan=return_plan, check_mass=False)


@takes_options_of(lifted_sliced_ot, "a", "b", "cost", "solver", "quantile")
def lifted_partial_ot(X: Array, Y: Array, *, n_matched: int | None = None, penalty: float | None = None,
                      ground_cost="euclidean", reduce="min", p: float = 2, objective: str = "regularized",
                      **kw) -> tuple[Array, SlicedPlan]:
    """Partial matching of the original points, from the partial matchings of the projections.

    The lifted version of :func:`sliced_partial_ot`. The value is the cost of the matching under ``ground_cost``,
    plus the price of the unmatched mass with ``penalty``. It is an upper bound of the partial OT cost of the
    original space.

    It needs the values of the arrays, so it does not run inside ``jax.jit``.

    Parameters
    ----------
    X, Y, n_matched, penalty, p
        As in :func:`sliced_partial_ot`, without batches.
    objective : {"regularized", "transport"}
        ``"transport"`` leaves out the price of the unmatched mass, as in :func:`lifted_unbalanced_ot`.
    ground_cost, reduce
        As in :func:`~sliced_transport.lifted_sliced_ot`. ``"euclidean"`` is ``|x - y|^p``.
    **kw
        Other options: ``projection``, ``n_projections``, ``theta``, ``sampler``, ``rng``, ``chunk_size``.

    Returns
    -------
    value : array ()
        The cost, without a p-th root. Differentiable in the points, with the plan held fixed.
    plan : SlicedPlan
        With ``reduce="min"``, a matching: every point is used at most once.

    References
    ----------
    N. Bonneel, D. Coeurjolly. SPOT: Sliced partial optimal transport. ACM Transactions on Graphics 38, 2019.

    Y. Bai, B. Schmitzer, M. Thorpe, S. Kolouri. Sliced optimal partial transport. CVPR 2023.

    L. Chapel, R. Tavenard. One for all and all for one: Efficient computation of partial Wasserstein distances on
    the line. ICLR 2025. Section 4 keeps the cheapest matching in the same way.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X = np.array([[0.0, 0.0], [1.0, 0.0], [90.0, 90.0]])
    >>> Y = np.array([[0.0, 1.0], [1.0, 1.0]])
    >>> value, plan = st.lifted_partial_ot(X, Y, n_matched=2, rng=0)
    >>> round(float(value), 3), np.argwhere(plan.to_dense() > 0).tolist()       # (1 + 1) / 3, pairs
    (0.667, [[0, 0], [1, 1]])
    """
    _no_solver("lifted_partial_ot", kw)
    if "a" in kw or "b" in kw:
        raise TypeError("lifted_partial_ot takes no weights; use lifted_unbalanced_ot for weighted points")
    return lifted_sliced_ot(X, Y, solver=_partial_solver(n_matched, penalty, p, objective, kw), ground_cost=ground_cost,
                            reduce=reduce, cost=p, **kw)
