# SPDX-License-Identifier: MIT
r"""Sliced multi-marginal optimal transport: one number for how far apart several measures are.

The cost of a tuple of points, one per measure, is ``sum_k w_k |x_k - sum_j w_j x_j|^2``, their weighted spread. In one
dimension, an optimal plan pairs the points of all the measures at the same quantile level, so the cost is the
integral over the levels of the spread of the quantile functions.
"""

from __future__ import annotations

from typing import Any

from .barycenter import _shares
from .costs import _root
from .kernels import _projected, _shared_projections, _sorted_measure
from .metric import _check_chunk_size, _in_chunks
from .solvers._common import _clip_to_top, _cumulative_weights

Array = Any

__all__ = ["sliced_multimarginal_wasserstein"]


def _spread(values, share):
    """``sum_k w_k (z_k - sum_j w_j z_j)^2`` elementwise, for a list of arrays z_k."""
    center = spread = total = 0.0
    for s, z in zip(share, values):
        gap, total = z - center, total + s
        center = center + (s / total if s else 0.0) * gap
        spread = spread + s * gap * (z - center)
    return spread


def _line_costs(nx, measures, share):
    """Multi-marginal costs (L,) between sorted measures ``(points (L, n_k), cumulative weights or None)``."""
    first = measures[0][0]
    if all(c is None and u.shape == first.shape for u, c in measures):
        return nx.mean(_spread([u for u, _ in measures], share))
    rows = 1 if all(c is None for _, c in measures) else first.shape[0]
    cums = [nx.broadcast_to(_cumulative_weights(nx, None, None, u, u.shape[1]) if c is None else c, (rows, u.shape[1]))
            for u, c in measures]
    levels, order = nx.sort(nx.concat(cums))
    below = nx.concat([0 * levels[:, :1], levels[:, :-1]])

    def quantiles():
        start = 0
        for (u, _), c in zip(measures, cums):
            own = (order >= start) & (order < start + u.shape[1])
            own, start = nx.where(own, 0 * order + 1, 0 * order), start + u.shape[1]
            rank = nx.cumsum(own) - own
            yield nx.take(u, nx.where(own > 0, rank, _clip_to_top(nx, rank, c)))

    return nx.sum(nx.astype(levels - below, nx.dtype(first)) * _spread(quantiles(), share))


def sliced_multimarginal_wasserstein(Xs, a=None, *, weights=None, n_projections: int = 100, theta: Array | None = None,
                                     sampler=None, rng=None, split_mean="auto", projection=None, quantile=None,
                                     chunk_size: int | None = None) -> Array:
    r"""Sliced multi-marginal Wasserstein distance (SMW) between two or more measures.

    The cost of matching one point of every measure is :math:`\sum_k w_k \|x_k - \sum_j w_j x_j\|^2`. The square of the
    distance is the average over the projections of the 1D multi-marginal costs. It is also
    :math:`\frac12 \sum_{j,k} w_j w_k SW_2^2(\mu_j, \mu_k)`, computed here with one sort per measure and projection
    instead of a problem per pair.

    Parameters
    ----------
    Xs : list of arrays (n_k, d), or array (K, n, d)
        The measures. Their sizes may differ.
    a : list of arrays (n_k,), optional
        Weights of the points of each measure, normalized to sum to 1 (uniform if None; entries may be None).
    weights : array (K,), optional
        Weights w of the measures (uniform if None). They are normalized to sum to 1.
    n_projections, theta, sampler, rng, split_mean, projection, quantile, chunk_size
        As in :func:`~sliced_transport.pairwise_sliced_wasserstein`.

    Returns
    -------
    array ()
        The distance, with a square root. Differentiable in the points and in ``a``. With two measures and equal
        ``weights`` it is ``SW_2 / 2``.

    References
    ----------
    S. Cohen, A. Terenin, Y. Pitcan, B. Amos, M. P. Deisenroth, K. S. Sesh Kumar. Sliced multi-marginal optimal
    transport. NeurIPS Workshop on Optimal Transport and Machine Learning, 2021, arXiv:2102.07115.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X = np.random.default_rng(1).normal(size=(50, 3))
    >>> distance = st.sliced_multimarginal_wasserstein([X, X + 1, X + 2], rng=0)
    >>> round(float(distance) ** 2, 3)                                       # 2 / 3
    0.667
    """
    chunk_size = _check_chunk_size(chunk_size)
    nx, projection, theta, split, X, _ = _shared_projections(Xs, None, a, None, 2, n_projections, theta, sampler, rng,
                                                             split_mean, projection, quantile)
    share = _shares(weights, len(X)).tolist()

    def costs(th):
        return _line_costs(nx, [_sorted_measure(nx, *u) for u in _projected(nx, projection, X, th, quantile)], share)

    value = nx.mean(_in_chunks(nx, costs, theta, chunk_size, quantile))
    if split:
        first = X[0][2]
        gaps = [(mean[0] - first[0]) + (mean[1] - first[1]) for _, _, mean in X]
        center = sum(s * gap for s, gap in zip(share, gaps))
        value = value + sum(s * nx.sum((gap - center) ** 2)[0] / gap.shape[-1] for s, gap in zip(share, gaps))
    return nx.astype(_root(value, 2), nx.dtype(theta))
