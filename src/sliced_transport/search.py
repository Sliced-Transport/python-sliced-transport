# SPDX-License-Identifier: MIT
r"""Search of the projection whose plan is the cheapest in the original space.

The lifted cost of one projection is piecewise constant in its projection, so it has no useful gradient. Its average
over Gaussian perturbations of the projection is smooth, and Stein's lemma gives the gradient of this average from
values of the cost only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ._matrix import _gauss_dim
from .metric import sliced_cost_details
from .plan import SlicedPlan, lifted_sliced_ot
from .projections import Linear
from .projections.gaussian import _GaussianProjection
from .solvers._common import _cast_like, _check_one_weight, _prepare_clouds, _unit_rows

Array = Any

__all__ = ["OptimizedLiftedSlice", "optimize_lifted_slice"]


@dataclass(frozen=True, eq=False)
class OptimizedLiftedSlice:
    """Result of :func:`optimize_lifted_slice`.

    ``value`` is the best lifted cost, ``plan`` its plan, ``theta`` (1, ...) its projection, ``initial_value`` the
    cost of the best sampled projection, and ``history`` (numpy, ``n_steps + 2`` values) the best cost at the start,
    after each step and at the end.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> result = st.optimize_lifted_slice(np.eye(3), np.eye(3) + 2, n_steps=5, rng=0)
    >>> round(float(result.value), 3), result.plan, result.theta.shape, len(result.history)
    (12.0, SlicedPlan(n=3, m=3, 3 entries), (1, 3), 7)
    """

    value: Array
    plan: SlicedPlan
    theta: Array
    initial_value: float
    history: np.ndarray


def _parametrization(projection):
    """``(unconstrained(nx, theta, d), normalize(nx, raw, d))`` of a projection: to free parameters and back."""
    if hasattr(projection, "normalize") and hasattr(projection, "unconstrained"):
        return projection.unconstrained, projection.normalize
    if getattr(projection.default_sampler(), "uniform", False):
        return (lambda nx, theta, d: _unit_rows(nx, theta)), (lambda nx, raw, d: _unit_rows(nx, raw))
    raise ValueError(f"the search needs directions on a sphere, or a projection with the methods 'normalize' and "
                     f"'unconstrained', got {projection!r}")


def search_slice(nx, costs_of, projection, theta, d, *, n_steps, n_samples, noise, update, next_rng,
                 costs=None):
    """Smoothed descent on ``costs_of(theta)`` from the best row of theta, whose ``costs`` may be given.

    ``update(grad, step)`` turns the numpy gradient estimate into the move of the parameters. Returns
    ``(best theta (1, ...), initial cost, history)``. The best projection seen is kept, so the cost never increases.
    """
    unconstrained, normalize = _parametrization(projection)
    costs = costs_of(theta) if costs is None else costs
    k = int(np.argmin(costs))
    best, best_theta = float(costs[k]), theta[k:k + 1]
    history = [best]
    u = nx.stop_gradient(unconstrained(nx, best_theta, d))
    for step in range(n_steps + 1):
        last = step == n_steps
        raw = u
        if not last:
            draws = nx.rng_normal(next_rng(), (int(n_samples), u.shape[1]), u)
            raw = nx.concat_rows([u, u + noise * draws])
        th = normalize(nx, raw, d)
        costs = costs_of(th)
        k = int(np.argmin(costs))
        if costs[k] < best:
            best, best_theta = float(costs[k]), th[k:k + 1]
        history.append(best)
        if not last:
            z = nx.to_numpy(draws).astype(np.float64)
            grad = ((costs[1:] - costs[0])[:, None] * z).mean(0) / noise
            u = u + _cast_like(nx, update(grad, step)[None], u)
    return best_theta, history[0], np.asarray(history)


def optimize_lifted_slice(X: Array, Y: Array, a: Array | None = None, b: Array | None = None, *,
                          ground_cost="euclidean", cost=2.0, projection=None, n_projections: int = 100,
                          theta: Array | None = None, n_steps: int = 50, n_samples: int = 20, noise: float = 0.05,
                          lr: float = 0.2, sampler=None, rng=None,
                          chunk_size: int | None = None) -> OptimizedLiftedSlice:
    """Projection with the cheapest lifted plan, improved by descent on its parameters.

    Experimental: the interface may change.

    The search starts from the best of ``n_projections`` sampled projections. Every step evaluates ``n_samples`` random
    perturbations of the current projection and moves along the gradient estimated from their costs.

    Parameters
    ----------
    X, Y, a, b, ground_cost, cost, sampler, rng, chunk_size
        As in :func:`~sliced_transport.lifted_sliced_ot`. With the defaults, the cost is ``|x - y|^2``.
    projection : projection, optional
        A projection with directions on a sphere, such as the default :class:`~sliced_transport.Linear`, or one with
        the methods ``normalize`` and ``unconstrained``, such as those of Gaussians.
    n_projections, theta
        Number of projections sampled for the start, or the directions themselves.
    n_steps, n_samples : int
        Number of steps, and of perturbations per step. The work is that of
        ``n_projections + n_steps * (n_samples + 1) + 1`` projections.
    noise, lr : float
        Size of the perturbations, and of the first move. The moves decrease linearly to 0, and do not depend on the
        scale of the costs.

    Returns
    -------
    OptimizedLiftedSlice
        ``value``, ``plan``, ``theta``, ``initial_value`` and ``history``. The value never exceeds ``initial_value``.

    Notes
    -----
    It needs the values of the arrays, so it does not run inside ``jax.jit``. The value is differentiable in
    the points, with the plan held fixed. The search can stop at a local minimum.

    References
    ----------
    L. Chapel, R. Tavenard, S. Vaiter. Differentiable generalized sliced Wasserstein plans. NeurIPS 2025,
    arXiv:2505.22049.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> rng = np.random.default_rng(0)
    >>> X, Y = rng.normal(size=(40, 5)), rng.normal(size=(30, 5)) + 1
    >>> result = st.optimize_lifted_slice(X, Y, n_steps=20, rng=0)
    >>> bool(result.value < result.initial_value), result.plan.to_dense().shape
    (True, (40, 30))
    """
    if n_steps < 0 or n_samples < 1 or not (noise > 0 and lr > 0):
        raise ValueError("need n_steps >= 0, n_samples >= 1 and positive noise and lr")

    def update(grad, step):
        return -lr * (1 - step / n_steps) * grad / max(float(np.linalg.norm(grad)), 1e-300)

    projection = Linear() if projection is None else projection
    d = _gauss_dim(X.shape[1]) if isinstance(projection, _GaussianProjection) else None
    return OptimizedLiftedSlice(*_search_lifted(
        "optimize_lifted_slice", X, Y, a, b, d, theta, update, projection=projection, ground_cost=ground_cost,
        cost=cost, n_projections=n_projections, sampler=sampler, rng=rng, n_steps=n_steps,
        n_samples=n_samples, noise=noise, chunk_size=chunk_size))


def _search_lifted(name, X, Y, a, b, d, theta, update, *, n_projections, sampler, rng, n_steps, n_samples, noise,
                   **options):
    """``(value, plan, theta, initial value, history)`` of :func:`search_slice` on the lifted costs of two clouds.

    ``d`` is the dimension of the projection's parameters (None: that of the points), and ``options`` holds the
    projection and the costs.
    """
    projection = options["projection"]
    nx, X, Y = _prepare_clouds(X, Y, a, b, theta)
    _check_one_weight(a, X[:, 0], "a")
    _check_one_weight(b, Y[:, 0], "b")
    fixed = [None if z is None else nx.stop_gradient(z) for z in (X, Y, a, b)]
    if not all(z is None or nx.is_concrete(z) for z in fixed):
        raise ValueError(f"{name} needs concrete arrays: "
                         "it cannot run inside jax.jit or jax.vmap")
    next_rng = nx.rng_stream(rng)

    def costs_of(th):
        return nx.to_numpy(sliced_cost_details(*fixed, theta=th, **options).costs).astype(np.float64)

    costs = None
    if theta is None:
        start = sliced_cost_details(*fixed, n_projections=n_projections, sampler=sampler, rng=next_rng(), **options)
        theta, costs = start.theta, nx.to_numpy(start.costs).astype(np.float64)
    else:
        theta = _cast_like(nx, theta, X)
    if isinstance(projection, Linear):
        theta = Linear.directions(theta)

    best, initial, history = search_slice(nx, costs_of, projection, theta, d or X.shape[1], n_steps=int(n_steps),
                                          n_samples=n_samples, noise=noise, update=update, next_rng=next_rng,
                                          costs=costs)
    value, plan = lifted_sliced_ot(X, Y, a, b, theta=best, **options)
    return value, plan, best, initial, history
