# SPDX-License-Identifier: MIT
r"""Sliced Wasserstein barycenters of point clouds, with free support points.

The barycenter minimizes ``sum_k w_k SW_2^2(mu, mu_k)`` over the clouds mu of n points with equal weights. On a
projection, the gradient moves every projected point to the average of its matched points in the clouds. A step of the
algorithm averages these moves over new projections.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .backends import get_backend
from .projections import Linear
from .samplers import SphereOrthogonal
from .solvers._common import _as_float, _cast_like, _check_host, _check_object, _prepare_measure
from .solvers.line import solve_line

Array = Any

__all__ = ["sliced_wasserstein_barycenter"]


def _matched_positions(nx, u, v, b):
    """Mean position in v of the mass matched to each point of u, and the costs, projection by projection.

    ``u`` (L, n), sorted, has equal weights, ``v`` (L, m) the weights ``b`` (m,) or None. Returns arrays (L, n), (L,).
    """
    L, n = u.shape
    if b is None and v.shape == u.shape:
        v = nx.sort_values(v)
        return v, nx.mean((u - v) ** 2)
    res = solve_line(u, v, None, b, return_plan=True, check_mass=False)
    plan = res.plan
    shape = (L, plan.i.shape[-1])
    i, j, w = (nx.broadcast_to(z, shape) for z in (plan.i, plan.j, plan.w))
    moved = nx.scatter_add_2d((L, 1, n), 0 * i, i, w * nx.take(v, j))[..., 0, :]
    return n * moved, res.cost


def _shares(weights, K):
    """Weights of K measures as float64 NumPy numbers with sum 1 (uniform if None)."""
    if hasattr(weights, "keys") and not hasattr(weights, "to_numpy"):
        raise TypeError("weights must be a sequence in the order of the clouds; for a dict, "
                        "pass list(weights.values())")
    share = np.full(K, 1.0 / K) if weights is None else np.asarray(get_backend(weights).to_numpy(weights), np.float64)
    if share.shape != (K,) or not (share >= 0).all() or not share.sum() > 0:
        raise ValueError(f"weights must be {K} nonnegative numbers with a positive sum, got {weights!r}")
    return share / share.sum()


def sliced_wasserstein_barycenter(Xs, a=None, *, weights=None, fair: bool = False, n_points: int | None = None,
                                  init: Array | None = None, n_iter: int = 200, n_projections: int = 100,
                                  sampler=None, rng=None) -> Array:
    """Free-support barycenter of point clouds for the sliced Wasserstein distance of order 2.

    It needs the values of the arrays, so it does not run inside ``jax.jit``.

    Parameters
    ----------
    Xs : list of arrays (n_k, d)
        The clouds. Their sizes may differ.
    a : list of arrays (n_k,), optional
        Weights of the points of each cloud, normalized to sum to 1 (uniform if None; entries may be None).
    weights : array (K,), optional
        Weights of the clouds in the barycenter (uniform if None). They are normalized to sum to 1.
    fair : bool
        Minimize the average over the projections of the largest of the K costs instead of their weighted mean. The
        distances to the clouds are then usually closer to each other. It takes no ``weights``.
    n_points : int, optional
        Number of points of the barycenter (default: the size of the first cloud).
    init : array (n_points, d), optional
        Starting points. Default: points drawn from all the clouds.
    n_iter : int
        Number of steps. The first half are full steps, and then the step size decreases to 0 to average out the
        randomness of the projections.
    n_projections, sampler, rng
        New projections drawn at every step (default sampler: orthogonal directions).

    Returns
    -------
    array (n_points, d)
        The points of the barycenter, with equal weights. No gradient.

    Notes
    -----
    The problem is not convex in the points, so the result depends on the start. It is the barycenter for the
    sliced distance, which is not the Wasserstein barycenter in general.

    References
    ----------
    N. Bonneel, J. Rabin, G. Peyré, H. Pfister. Sliced and Radon Wasserstein barycenters of measures. Journal of
    Mathematical Imaging and Vision 51, 2015.

    K. Nguyen, H. Nguyen, N. Ho. Towards marginal fairness sliced Wasserstein barycenter. ICLR 2025
    (``fair=True`` is their second surrogate problem).

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X = np.random.default_rng(1).normal(size=(60, 2))
    >>> Z = st.sliced_wasserstein_barycenter([X - 2, X + 2], n_points=40, n_iter=50, rng=0)
    >>> Z.shape, np.allclose(Z.mean(0), X.mean(0), atol=0.1)
    ((40, 2), True)
    """
    Xs = list(Xs)
    if not Xs:
        raise ValueError("Xs must hold at least one cloud")
    nx = get_backend(*Xs)
    first = _as_float(nx, Xs[0])
    Xs = [nx.stop_gradient(_cast_like(nx, X, first)) for X in Xs]
    wrong = [k for k, X in enumerate(Xs) if len(X.shape) != 2 or X.shape[1] != first.shape[1] or X.shape[0] == 0]
    if wrong:
        other = f", and cloud 0 {tuple(first.shape)}" if wrong[0] else ""
        raise ValueError("Xs must be a list of clouds, [X, Y], of shapes (n_k, d) with the same d; cloud "
                         f"{wrong[0]} has shape {tuple(Xs[wrong[0]].shape)}{other}")
    _check_host(nx, "sliced_wasserstein_barycenter", *Xs)
    K, d = len(Xs), first.shape[1]
    a = [None] * K if a is None else list(a)
    if len(a) != K:
        raise ValueError(f"a must hold one entry per cloud ({K}), got {len(a)}")
    if any(w is not None and np.ndim(w) == 0 for w in a):
        raise ValueError("a must hold one vector of weights per cloud, got numbers. To weigh the clouds, use "
                         "weights=")
    a = [_prepare_measure(nx, X, w, f"cloud {k}") for k, (X, w) in enumerate(zip(Xs, a))]
    if fair and weights is not None:
        raise ValueError("fair=True treats all the clouds alike and takes no weights")
    share = _shares(weights, K)
    if int(n_iter) < 1:
        raise ValueError(f"n_iter must be at least 1, got {n_iter}")

    next_rng = nx.rng_stream(rng)
    if init is None:
        n = first.shape[0] if n_points is None else int(n_points)
        if n < 1:
            raise ValueError(f"n_points must be at least 1, got {n_points}")
        Z = _draw_points(nx, Xs, a, share, n, nx.draw_seed(next_rng()))
    else:
        Z = nx.stop_gradient(_cast_like(nx, init, first))
        if len(Z.shape) != 2 or Z.shape[1] != d or Z.shape[0] == 0 or n_points not in (None, Z.shape[0]):
            raise ValueError(f"init must have shape (n_points, {d}), got {tuple(Z.shape)}")
        _prepare_measure(nx, Z, None, "init")
    sampler = SphereOrthogonal() if sampler is None else _check_object(sampler, "sampler", "st.SphereOrthogonal()")
    line = Linear()
    for step in range(int(n_iter)):
        theta = Linear.directions(sampler.sample(n_projections, d, rng=next_rng(), like=Z))
        L = theta.shape[0]
        u, order = nx.sort(line(Z, theta))
        targets, costs = zip(*(_matched_positions(nx, u, line(X, theta), w) for X, w in zip(Xs, a)))
        if fair:
            worst = nx.argmax(nx.concat([c[:, None] for c in costs]))
            target = sum(t * nx.where(worst == k, 1.0 + 0 * costs[0], 0 * costs[0])[:, None]
                         for k, t in enumerate(targets))
        else:
            target = sum(float(s) * t for s, t in zip(share, targets))
        size = min(1.0, 2.0 * (1 - step / int(n_iter))) * min(d, L) / L
        if not isinstance(sampler, SphereOrthogonal):
            A = np.asarray(nx.to_numpy(theta), np.float64)
            size = min(size, 1.5 / np.linalg.eigvalsh(A.T @ A if L > d else A @ A.T)[-1])
        move = nx.scatter_add_2d((L, 1, u.shape[1]), 0 * order, order, target - u)[..., 0, :]
        Z = Z + size * nx.matmul(nx.matrix_transpose(move), theta)
    return Z


def _draw_points(nx, Xs, a, share, n, seed):
    """n points drawn from the mixture of the clouds."""
    gen = np.random.default_rng(seed)
    cloud = gen.choice(len(Xs), size=n, p=share)
    rows = []
    for k, (X, w) in enumerate(zip(Xs, a)):
        count = int((cloud == k).sum())
        if count:
            p = None if w is None else nx.to_numpy(w).astype(np.float64)
            index = gen.choice(X.shape[0], size=count, replace=count > X.shape[0] or p is not None,
                               p=None if p is None else p / p.sum())
            rows.append(nx.to_numpy(X)[index])
    return nx.asarray(np.concatenate(rows), like=Xs[0])
