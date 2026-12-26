# SPDX-License-Identifier: MIT
r"""Sliced Wasserstein kernels and embeddings between many measures.

In one dimension :math:`\mathrm{W}_p(\mu, \nu) = \|F_\mu^{-1} - F_\nu^{-1}\|_{L^p}`, so
slicing embeds measures in an :math:`L^p` space:

- :func:`sliced_wasserstein_embedding` evaluates the quantile functions of the
  projections on a grid, a vector whose Euclidean distances (p = 2) are the
  sliced Wasserstein distances up to the discretization of the grid
  (Kolouri, Zou, Rohde, "Sliced Wasserstein Kernels for Probability
  Distributions", CVPR 2016; Naderializadeh et al., "Pooling by Sliced-Wasserstein
  Embedding", NeurIPS 2021);
- :func:`sliced_wasserstein_kernel` is :math:`\exp(-\gamma\, \mathrm{SW}_p^p)`, positive
  definite for p = 1 and p = 2 (Kolouri et al. 2016; Carrière, Cuturi, Oudot,
  ICML 2017; Meunier, Pontil, Ciliberto, ICML 2022).

All measures share the same projection parameters: with fresh ones for every pair
the Gram matrix need not be positive semidefinite.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._options import takes_options_of
from .backends import get_backend
from .costs import Power, _root, as_cost
from .metric import _as_sampler, _center, _check_chunk_size, _draw, _in_chunks, _project, _use_split
from .projections import Linear
from .quantile_estimators import GridQuantile
from .solvers._common import (
    _as_float,
    _cast_like,
    _check_line,
    _check_object,
    _check_points,
    _cumulative_weights,
    _merge_cost_plan,
    _none_if_equal,
    _unit_weights,
)

Array = Any

__all__ = ["pairwise_sliced_wasserstein", "sliced_wasserstein_embedding", "sliced_wasserstein_kernel"]


def _measures(Xs, weights, name):
    """Lists of clouds (n_i, d) and weights (or None) from a list or a stacked array (N, n, d)."""
    if hasattr(Xs, "keys") or not hasattr(Xs, "__len__"):
        raise TypeError(f"{name} must be a list of clouds; for a dict of clouds, pass list({name}.values()), and for a "
                        f"generator or a pandas Series of arrays, list({name})")
    clouds = [Xs[i] if hasattr(Xs[i], "shape") else np.asarray(Xs[i], float) for i in range(len(Xs))]
    if not clouds or any(len(x.shape) != 2 for x in clouds) or len({int(x.shape[1]) for x in clouds}) != 1:
        shapes = [tuple(x.shape) for x in clouds]
        odd = next((i for i, s in enumerate(shapes) if len(s) != 2 or s[1] != shapes[0][-1]), None)
        found = ""
        if odd is not None:
            hint = f", and cloud 0 {shapes[0]}" if odd else (f"; a single cloud goes in a list, {name}=[X], "
                                                             f"and two clouds, {name}=[X, Y]")
            found = f"; cloud {odd} has shape {shapes[odd]}{hint}"
        raise ValueError(f"{name} must be a nonempty list of arrays (n_i, d) or an array (N, n, d){found}")
    for i, x in enumerate(clouds):
        if 0 in tuple(x.shape):
            raise ValueError(f"cloud {i} of {name} is empty, with shape {tuple(x.shape)}")
        nx = get_backend(x)
        clouds[i] = _as_float(nx, x)
        _check_points(nx, clouds[i], f"cloud {i} of {name}")
    if weights is None:
        return clouds, [None] * len(clouds)
    if hasattr(weights, "keys"):
        raise TypeError("the weights must be a list with one vector per cloud, in the order of the clouds; for a dict, "
                        "pass list(weights.values())")
    if len(weights) != len(clouds):
        raise ValueError(f"{len(weights)} weight vectors for the {len(clouds)} clouds of {name}: pass a list with one "
                         "vector, or None, per cloud")
    return clouds, [weights[i] for i in range(len(clouds))]


def _line_projection(projection, *lists):
    """The projection, which must be on the line, and the lists of clouds with their points as rows."""
    projection = Linear() if projection is None else _check_object(projection, "projection", "st.Linear()")
    _check_line(projection, "embeddings, kernels and pairwise distances need")
    convert = getattr(projection, "as_points", None)
    if convert is None:
        _check_domain(projection, lists)
        return projection, *lists
    first = None
    out = []
    for clouds in lists:
        rows = []
        for i in range(len(clouds)):
            first = clouds[i] if first is None else first
            bound, _, x = convert(first, clouds[i])
            rows.append(x)
        out.append(rows)
    _check_domain(bound, out)
    return bound, *out


def _check_domain(projection, lists):
    """Refuse points outside the domain of the projection."""
    if hasattr(projection, "check_points"):
        for clouds in lists:
            for i, x in enumerate(clouds):
                projection.check_points(get_backend(x), x, f"cloud {i}")


def _check_estimator(estimator):
    if estimator is not None and not callable(getattr(estimator, "distribution", None)):
        raise TypeError(f"quantile must be a quantile estimator such as st.TrimmedQuantile(), got {estimator!r}")


def _directions(nx, projection, theta, sampler, n_projections, d, rng, like):
    if theta is None:
        theta = _draw(sampler, n_projections, d, rng, like)
    theta = _cast_like(nx, theta, like)
    shape = tuple(projection.param_shape(d))
    if len(theta.shape) != 1 + len(shape) or tuple(theta.shape[1:]) != shape:
        raise ValueError(f"theta must have shape (L, {', '.join(map(str, shape))}), got {tuple(theta.shape)}")
    if not theta.shape[0]:
        raise ValueError("theta has no projection: L must be at least 1")
    return theta


def _prepared(nx, clouds, weights, like, split):
    """Per measure ``(points, normalized weights or None, mean or None)``, centred if ``split``."""
    out = []
    for x, w in zip(clouds, weights):
        x = _cast_like(nx, x, like)
        mean = None
        if w is not None:
            w = _none_if_equal(nx, _unit_weights(nx, w, x[:, 0], "the weights"))
        if split:
            x, mean, _ = _center(nx, x, w)
        out.append((x, w, mean))
    return out


def _projected(nx, projection, measures, theta, estimator):
    """Per measure ``(coordinates (L, n), weights)``."""
    out = []
    for x, w, _ in measures:
        u = _project(projection, x, theta)
        if estimator is not None:
            u, w = estimator.distribution(u, None if w is None else nx.broadcast_to(w, tuple(u.shape)))
        out.append((u, w))
    return out


def _sorted_measure(nx, u, w):
    """``(sorted coordinates (L, n), their cumulative weights or None if uniform)`` of a measure."""
    if w is None:
        return nx.sort_values(u), None
    us, iu = nx.sort(u)
    return us, _cumulative_weights(nx, w, iu, us, u.shape[1])


def _pairwise_split(split_mean, projection, theta, sampler, p, estimator):
    """Whether the exact mean term is used, with the same formula for every pair."""
    if split_mean == "estimated":
        raise ValueError("split_mean must be True, False or 'auto' here: pairs of measures share one formula")
    return _use_split(split_mean, projection=projection, theta=theta, sampler=sampler, cost=p, solver=estimator)


def _shared_projections(Xs, Ys, a, b, p, n_projections, theta, sampler, rng, split_mean, projection, estimator):
    """``(nx, projection, theta, split, X, Y)``: the same directions for all the measures, and :func:`_prepared`."""
    _check_estimator(estimator)
    projection, *lists = _line_projection(projection, *([Xs] if Ys is None else [Xs, Ys]))
    measures = [_measures(Z, w, name) for Z, w, name in zip(lists, (a, b), ("Xs", "Ys"))]
    first = [clouds[0] for clouds, _ in measures]
    nx = get_backend(*first, theta)
    like = _as_float(nx, first[0])
    if len({x.shape[1] for x in first}) > 1:
        raise ValueError("Xs and Ys have different dimensions")
    sampler = _as_sampler(sampler, projection)
    split = _pairwise_split(split_mean, projection, theta, sampler, p, estimator)
    theta = _directions(nx, projection, theta, sampler, n_projections, like.shape[1], rng, like)
    prepared = [_prepared(nx, clouds, w, like, split) for clouds, w in measures]
    if hasattr(projection, "flattened"):
        prepared = [[(projection.flattened(nx, x)[1], w, mean) for x, w, mean in side] for side in prepared]
        projection = Linear()
    return nx, projection, theta, split, prepared[0], prepared[-1]


def pairwise_sliced_wasserstein(Xs, Ys=None, a=None, b=None, *, p: float = 2, n_projections: int = 100, theta=None,
                                sampler=None, rng=None, split_mean="auto", projection=None, quantile=None,
                                chunk_size: int | None = None) -> Array:
    """Matrix of the distances ``SW_p(Xs[i], Ys[j])`` (N, M) with one set of projections shared by all pairs.

    Parameters
    ----------
    Xs, Ys : list of arrays (n_i, d), or array (N, n, d)
        The measures; ``Ys=None`` compares Xs with itself (only the upper
        triangle is computed).
    a, b : list of arrays (n_i,), optional
        Weights of each measure (normalized to 1; uniform if None).
    p : float
        Order (>= 1).
    n_projections, theta, sampler, rng
        Projection parameters, as in :func:`~sliced_transport.sliced_cost`.
    split_mean : bool or "auto"
        For p = 2, use the exact mean term for all pairs (``split_mean=True`` in :func:`~sliced_transport.sliced_cost`),
        by default when the directions are sampled. Its weight is not estimated, because the kernel and the embedding
        need the same formula for every pair.
    projection : projection on the line, optional
        :class:`~sliced_transport.Linear` by default; see :mod:`~sliced_transport.projections`.
    quantile : quantile estimator of point clouds, optional
        Estimate used for every projected measure, such as :class:`~sliced_transport.TrimmedQuantile`.
    chunk_size : int, optional
        Compute ``chunk_size`` projections at a time, to use less memory. The values are the same.

    Returns
    -------
    array (N, M)

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> Xs = [np.zeros((5, 2)), np.ones((3, 2)), np.full((4, 2), 3.0)]       # clouds at 0, 1 and 3
    >>> np.round(st.pairwise_sliced_wasserstein(Xs, rng=0), 3).tolist()
    [[0.0, 1.0, 3.0], [1.0, 0.0, 2.0], [3.0, 2.0, 0.0]]
    """
    return _root(_pairwise_powers(Xs, Ys, a, b, p=p, n_projections=n_projections, theta=theta, sampler=sampler,
                                  rng=rng, split_mean=split_mean, projection=projection, quantile=quantile,
                                  chunk_size=chunk_size), p)


def _pairwise_powers(Xs, Ys, a, b, *, p, n_projections=100, theta=None, sampler=None, rng=None, split_mean="auto",
                     projection=None, quantile=None, chunk_size=None):
    """``SW_p^p`` of all pairs (see :func:`pairwise_sliced_wasserstein`)."""
    Power(p)
    chunk_size, same = _check_chunk_size(chunk_size), Ys is None
    if same and b is not None:
        raise ValueError("b given without Ys")
    nx, projection, theta, split, X, Y = _shared_projections(Xs, Ys, a, b, p, n_projections, theta, sampler, rng,
                                                             split_mean, projection, quantile)
    L, h = theta.shape[0], as_cost(p)

    def powers(th):
        U = [_sorted_measure(nx, *u) for u in _projected(nx, projection, X, th, quantile)]
        V = U if same else [_sorted_measure(nx, *v) for v in _projected(nx, projection, Y, th, quantile)]
        return (_power_matrix(nx, U, V, h, same) * (th.shape[0] / L))[..., None]

    D = nx.sum(_in_chunks(nx, powers, theta, chunk_size, quantile))
    if not split:
        return D
    gap = 0.0
    for part in (0, 1):
        mx = nx.concat_rows([mean[part] for _, _, mean in X])
        gap = gap + (mx[:, None] - (mx if same else nx.concat_rows([mean[part] for _, _, mean in Y]))[None])
    return D + nx.sum(gap * gap) / gap.shape[-1]


def _power_matrix(nx, U, V, h, same):
    """Costs (N, M) between sorted measures, averaged over their projections."""
    like, size = U[0][0], max(u.shape[1] for u, _ in U + V)
    if nx.name != "numpy":
        if all(c is None and u.shape == like.shape for u, c in U + V):
            return _equal_sizes(nx, U, V, h, same)
        if (nx.name == "jax" or nx.is_concrete(like)) and 2 * size <= _pair_elems(nx, like):
            return _many_pairs(nx, U, V, h, same)
    rows = {}
    for i, (u, cu) in enumerate(U):
        for j, (v, cv) in enumerate(V):
            if same and j <= i:
                rows[i, j] = rows[j, i] if j < i else nx.zeros((1,), like=like)
                continue
            if cu is None and cv is None and u.shape == v.shape:
                costs = nx.mean(h(u - v))
            else:
                costs = _merge_cost_plan(nx, u, None, _levels(nx, u, cu), v, None, _levels(nx, v, cv), h, False)[0]
            rows[i, j] = nx.mean(costs).reshape(1)
    return nx.concat(list(rows.values())).reshape(len(U), len(V))


def _levels(nx, u, c):
    """The cumulative weights c of the sorted points u, uniform if None."""
    return _cumulative_weights(nx, None, None, u, u.shape[1]) if c is None else c


def _equal_sizes(nx, U, V, h, same):
    """The matrix for sorted uniform measures of one size, one row at a time: few calls, which a GPU needs."""
    stacked = nx.concat_rows([v[None] for v, _ in V])
    rows = []
    for i, (u, _) in enumerate(U):
        start = i + 1 if same else 0
        row = nx.zeros((start,), like=u)
        if start < len(V):
            row = nx.concat([row, nx.mean(nx.mean(h(u[None] - stacked[start:])))])
        rows.append(row[None])
    D = nx.concat_rows(rows)
    return D + nx.matrix_transpose(D) if same else D


def _pair_elems(nx, like):
    """Points per projection that _many_pairs compares at a time: 2^16 coordinates on the CPU, 2^22 on a GPU."""
    return (1 << (16 if nx.on_host(like) else 22)) // like.shape[0]


def _many_pairs(nx, U, V, h, same):
    """The matrix for measures of any sizes, many pairs in one call."""
    n, m = (np.array([u.shape[1] for u, _ in Z]) for Z in (U, V))
    i, j = np.triu_indices(len(U), 1) if same else (k.ravel() for k in np.indices((len(U), len(V))))
    order = np.argsort(-np.maximum(n[i], m[j]), kind="stable")
    i, j, like, first = i[order], j[order], U[0][0], 0
    U, V = ([(u, _levels(nx, u, c)) for u, c in Z] for Z in (U, V))
    elems, costs = _pair_elems(nx, like), [nx.zeros((0,), like=like)]
    while first < len(i):
        end = first + max(1, elems // int(max(n[i[first]], m[j[first]])))
        (u, cu), (v, cv) = _side_by_side(nx, U, i[first:end]), _side_by_side(nx, V, j[first:end])
        costs.append(nx.mean(nx.matrix_transpose(_merge_cost_plan(nx, u, None, cu, v, None, cv, h, False)[0])))
        first = end
    D = nx.scatter_add_2d((len(U), len(V)), nx.asarray(i, like=like), nx.asarray(j, like=like), nx.concat(costs))
    return D + nx.matrix_transpose(D) if same else D


def _side_by_side(nx, measures, chosen):
    """Points (L, B, K) and levels (L or 1, B, K) of B sorted measures. The last point of the smaller ones is repeated,
    without mass."""
    names, index = np.unique(chosen, return_inverse=True)
    parts = [measures[k] for k in names]
    n = np.array([u.shape[1] for u, _ in parts])
    at = (np.cumsum(n) - n)[index][:, None] + np.minimum(np.arange(n.max()), n[index][:, None] - 1)
    levels = [c[None] if len(c.shape) == 1 else c for _, c in parts]
    rows = max(c.shape[0] for c in levels)
    at, shape = nx.asarray(at.reshape(1, -1), like=parts[0][0]), (-1,) + at.shape
    return (nx.take(nx.concat([u for u, _ in parts]), at).reshape(shape),
            nx.take(nx.concat([nx.broadcast_to(c, (rows, c.shape[-1])) for c in levels]), at).reshape(shape))


@takes_options_of(pairwise_sliced_wasserstein)
def sliced_wasserstein_kernel(Xs, Ys=None, a=None, b=None, *, gamma: float = 1.0, p: float = 2, **kw) -> Array:
    """Gram matrix ``exp(-gamma * SW_p^p(Xs[i], Ys[j]))`` (N, M) of the sliced Wasserstein kernel.

    ``p`` must be 1 or 2: the kernel is then positive definite, for every fixed set of projections.
    For a test set use the same projection parameters as in training: the same int
    ``rng`` or the same ``theta``. Other arguments as in
    :func:`pairwise_sliced_wasserstein`; to choose ``gamma``, e.g. one over the
    median of the p-th power of that matrix, compute it once and apply ``exp`` yourself.

    Returns
    -------
    array (N, M)
        The kernel. The exponent has the p-th power of the distance, without a root.

    References
    ----------
    S. Kolouri, Y. Zou, G. K. Rohde. Sliced Wasserstein kernels for probability distributions. CVPR 2016.

    M. Carrière, M. Cuturi, S. Oudot. Sliced Wasserstein kernel for persistence diagrams. ICML 2017.

    D. Meunier, M. Pontil, C. Ciliberto. Distribution regression with sliced Wasserstein kernels. ICML 2022,
    arXiv:2202.03926.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> train, test = np.random.default_rng(1).normal(size=(2, 6, 50, 2))
    >>> K = st.sliced_wasserstein_kernel(train, gamma=0.5, rng=0)
    >>> K_test = st.sliced_wasserstein_kernel(test[:4], train, gamma=0.5, rng=0)     # the same rng
    >>> K.shape, K_test.shape
    ((6, 6), (4, 6))
    """
    if p not in (1, 2):
        raise ValueError(f"the kernel is positive definite for p = 1 or p = 2, got p={p}")
    if not gamma > 0:
        raise ValueError(f"gamma must be > 0, got {gamma}")
    D = _pairwise_powers(Xs, Ys, a, b, p=p, **kw)
    return get_backend(D).exp(-gamma * D)


def sliced_wasserstein_embedding(Xs, a=None, *, p: float = 2, n_projections: int = 100, n_quantiles: int = 100,
                                 theta=None, sampler=None, rng=None, split_mean="auto", projection=None,
                                 quantile=None, chunk_size: int | None = None) -> Array:
    """Embedding of measures in a vector space where the l_p distance approximates the sliced p-Wasserstein distance.

    The vector of a measure holds the quantiles of its projections at the
    levels ``(q + 1/2) / n_quantiles``, scaled by ``(L * n_quantiles)^(-1/p)``;
    with the split (p = 2) the projections are centred and ``mean / sqrt(d)``
    is appended. Then ``|e_i - e_j|_p`` is ``SW_p`` for those projections, exactly
    when the numbers of points of both (uniform) measures divide ``n_quantiles``,
    and up to the quantile discretization otherwise.

    Parameters
    ----------
    Xs : list of arrays (n_i, d), or array (N, n, d)
    a : list of arrays (n_i,), optional
        Weights (normalized to 1; uniform if None).
    p, n_projections, theta, sampler, rng, split_mean, projection, quantile, chunk_size
        As in :func:`pairwise_sliced_wasserstein`. Embed all measures with the
        same projection parameters (same int ``rng`` or ``theta``).
    n_quantiles : int
        Number of quantile levels per projection.

    Returns
    -------
    array (N, L * n_quantiles), or (N, L * n_quantiles + d) with the split
        Differentiable in the points.

    References
    ----------
    S. Kolouri, Y. Zou, G. K. Rohde. Sliced Wasserstein kernels for probability distributions. CVPR 2016.

    N. Naderializadeh, J. Comer, R. Andrews, H. Hoffmann, S. Kolouri. Pooling by sliced-Wasserstein
    embedding. NeurIPS 2021.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X = np.random.default_rng(1).normal(size=(50, 3))
    >>> E = st.sliced_wasserstein_embedding([X, X + 1, X + 3], n_quantiles=50, rng=0)
    >>> E.shape, round(float(np.linalg.norm(E[0] - E[2])), 3)
    ((3, 5003), 3.0)
    """
    Power(p)
    if int(n_quantiles) < 1:
        raise ValueError(f"n_quantiles must be at least 1, got {n_quantiles}")
    chunk_size = _check_chunk_size(chunk_size)
    nx, projection, theta, split, X, _ = _shared_projections(Xs, None, a, None, p, n_projections, theta, sampler, rng,
                                                             split_mean, projection, quantile)
    grid = GridQuantile(int(n_quantiles))

    def quantiles(th):
        out = []
        for u, w in _projected(nx, projection, X, th, quantile):
            w = None if w is None else nx.broadcast_to(w, tuple(u.shape))
            out.append(grid.distribution(u, w)[0].reshape(1, -1))
        return nx.concat_rows(out)

    E = _in_chunks(nx, quantiles, theta, chunk_size, quantile)
    E = E / float(E.shape[1]) ** (1.0 / p)
    if not split:
        return E
    means = nx.concat_rows([mean[0] + mean[1] for _, _, mean in X])
    return nx.concat([E, means / means.shape[-1] ** 0.5])
