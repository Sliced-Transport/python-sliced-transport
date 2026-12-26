# SPDX-License-Identifier: MIT
r"""Dual (Kantorovich) potentials of one-dimensional problems, and their averages over projections.

The dual of the problem on a line maximizes ``sum_i a_i f_i + sum_j b_j g_j`` over ``f_i + g_j <= h(u_i - v_j)``.
Its solution follows from the sorted points in one pass. On a circle, the cost is ``h`` of the geodesic distance, and
the solution follows from the optimal cut.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .adaptive import as_auto
from .backends import get_backend
from .costs import as_convex_cost
from .metric import _prepare, _project, _sample, sliced_cost_details
from .solvers._common import (
    _as_float,
    _cast_like,
    _check_host,
    _check_last_axis,
    _host,
    _prepare_inputs,
    _prepare_weights,
    _readable,
)
from .solvers.circle import _check_turns, _even_cost, dual_potentials
from .solvers.unbalanced import LinePotentials, host_weights

Array = Any

__all__ = ["circle_potentials", "line_potentials", "sliced_potentials"]


def _normalized(nx, w):
    return w / nx.sum(w)[..., None]


def line_potentials(u: Array, v: Array, a: Array | None = None, b: Array | None = None, *,
                    cost=2.0) -> tuple[Array, Array]:
    """Optimal dual potentials of 1D optimal transport, for every row of the inputs.

    It needs the values of the arrays, so it does not run inside ``jax.jit``.

    Parameters
    ----------
    u, v : arrays (..., n), (..., m)
        Points on the line, as in :func:`~sliced_transport.solve_line`.
    a, b : arrays (..., n), (..., m), optional
        Weights (uniform if None). They are normalized to sum to 1.
    cost : float or cost
        The exponent p of ``|u - v|^p``, or a convex cost.

    Returns
    -------
    f, g : arrays (..., n), (..., m)
        ``f_i + g_j <= h(u_i - v_j)`` for all pairs, with equality where the optimal plan puts mass, so that
        ``sum a f + sum b g`` is the optimal cost. The potentials are defined up to a constant, chosen here so
        that ``sum a f = sum b g``. No gradient.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> f, g = st.line_potentials(np.array([0.0, 1.0]), np.array([2.0, 3.0]))
    >>> float(f.mean() + g.mean())
    4.0
    """
    nx = get_backend(u, v, a, b)
    u = _as_float(nx, u)
    v = _cast_like(nx, v, u)
    a, b = _prepare_weights(nx, a, u, "a"), _prepare_weights(nx, b, v, "b")
    _check_host(nx, "line_potentials", u, v, a, b)
    n, m = u.shape[-1], v.shape[-1]
    if 0 in (n, m):
        raise ValueError(f"u and v need at least one point, got shapes {tuple(u.shape)}, {tuple(v.shape)}")
    _check_last_axis(u, v)
    batch = np.broadcast_shapes(tuple(u.shape[:-1]), tuple(v.shape[:-1]),
                                *[np.shape(w)[:-1] for w in (a, b) if w is not None])
    rows = [np.array(np.broadcast_to(_host(nx, z), batch + (k,))).reshape(-1, k) for z, k in ((u, n), (v, m))]
    A, B = host_weights(nx, a, batch + (n,), "a"), host_weights(nx, b, batch + (m,), "b")
    A, B = A / A.sum(1, keepdims=True), B / B.sum(1, keepdims=True)
    f, g = LinePotentials(*rows, as_convex_cost(cost, "line_potentials"), exact_ties=True)(slice(None), A, B)
    shift = 0.5 * ((A * f).sum(1) - (B * g).sum(1))[:, None]
    return tuple(_cast_like(nx, z.reshape(batch + (-1,)), u) for z in (f - shift, g + shift))


def circle_potentials(u: Array, v: Array, a: Array | None = None, b: Array | None = None, *,
                      cost=2.0) -> tuple[Array, Array]:
    """Optimal dual potentials of optimal transport on the circle, for every row of the inputs.

    Parameters
    ----------
    u, v : arrays (..., n), (..., m)
        Coordinates on the circle of length 1, as in :func:`~sliced_transport.solve_circle`.
    a, b : arrays (..., n), (..., m), optional
        Weights (uniform if None). They are normalized to sum to 1.
    cost : float or cost
        The exponent p of the geodesic distance, or a convex cost ``h`` with ``h(-z) = h(z)``.

    Returns
    -------
    f, g : arrays (..., n), (..., m)
        As in :func:`line_potentials`, with the geodesic distance between ``u_i`` and ``v_j``. The constraints hold up
        to rounding. No gradient.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> f, g = st.circle_potentials(np.array([0.1, 0.4]), np.array([0.9, 0.5]), cost=1)
    >>> round(float(f.mean() + g.mean()), 6)
    0.15
    """
    nx = get_backend(u, v, a, b)
    u, v, a, b = _prepare_inputs(nx, u, v, a, b)
    _check_turns(nx, u, v)
    for w, name in ((a, "a"), (b, "b")):
        values = None if w is None else _readable(nx, w)
        if values is not None:
            host_weights(get_backend(values), values, values.shape, name)
    a, b = (None if w is None else _normalized(nx, w) for w in (a, b))
    f, g = dual_potentials(nx, u, v, a, b, _even_cost(nx, cost, u, "circle_potentials"))
    return nx.astype(f, nx.dtype(u)), nx.astype(g, nx.dtype(u))


def sliced_potentials(X: Array, Y: Array, a: Array | None = None, b: Array | None = None, *, cost=2.0,
                      projection=None, n_projections=100, theta: Array | None = None, sampler=None, rng=None,
                      average: bool = True) -> tuple[Array, Array]:
    """Dual potentials of the projections, at the points of the two clouds.

    With a projection on the line, it needs the values of the arrays, so it does not run inside ``jax.jit``.

    Parameters
    ----------
    X, Y, a, b, cost, projection, n_projections, theta, sampler, rng
        As in :func:`~sliced_transport.sliced_cost`: any projection, to the line or to the circle, any sampler,
        ``n_projections="auto"``, and batches of clouds.
    average : bool
        Average over the projections (default). With False, return those of every projection.

    Returns
    -------
    f, g : arrays (..., n), (..., m), or (..., L, n), (..., L, m) with ``average=False``
        ``sum a f + sum b g`` is the plain average of the costs of the projections (:func:`sliced_cost` with
        ``split_mean=False``), or the cost of every projection, for weights normalized to sum to 1.
        No gradient.

    Notes
    -----
    The averages are the dual potentials of the sliced cost. They are not the potentials of the original problem.

    References
    ----------
    M.-P. Truong, K. Nguyen. Amortized optimal transport from sliced potentials. NeurIPS 2026, arXiv:2604.15114
    (the potentials of the projections are the inputs of their regression).

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> rng = np.random.default_rng(0)
    >>> X, Y = rng.normal(size=(40, 3)), rng.normal(size=(30, 3)) + 1
    >>> f, g = st.sliced_potentials(X, Y, rng=0)
    >>> np.allclose(f.mean() + g.mean(), st.sliced_cost(X, Y, rng=0, split_mean=False))
    True
    """
    weights = [a, b]
    nx, X, Y, a, b, theta, projection = _prepare(X, Y, a, b, theta, projection, batched=True)
    line = projection.topology == "line"
    if line:
        _check_host(nx, "sliced_potentials", X, Y, a, b)
    if theta is None and as_auto(n_projections) is not None:
        weights = [None if w is None else _normalized(nx, nx.asarray(w, like=X)) for w in weights]
        theta = sliced_cost_details(*(nx.stop_gradient(Z) for Z in (X, Y)), *weights, cost=cost, projection=projection,
                                    n_projections=n_projections, sampler=sampler, rng=rng, split_mean=False).theta
    elif theta is None:
        theta = _sample(X, projection, sampler, n_projections, rng)
    solve = line_potentials if line else circle_potentials
    f, g = solve(_project(projection, X, theta), _project(projection, Y, theta), a, b, cost=cost)
    if not average:
        return f, g
    return nx.mean(nx.matrix_transpose(f)), nx.mean(nx.matrix_transpose(g))
