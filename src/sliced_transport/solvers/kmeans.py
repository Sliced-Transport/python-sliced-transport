# SPDX-License-Identifier: MIT
r"""Weighted k-means of points on the line, exact and batched over the projections.

The clusters of an optimal solution are intervals of the sorted points, so dynamic programming finds the global optimum:
with D_m(j) the smallest cost of the first j points in m clusters,

.. math:: D_m(j) = \min_{i \le j} D_{m-1}(i) + c(i, j),

where c(i, j) is the weighted sum of squares of the points i+1, ..., j around their mean. The best i does not decrease
with j. Solving the middle j first therefore halves the candidates of the others, for :math:`O(M n \log n)` operations.
"""

from __future__ import annotations

import numpy as np

__all__ = ["line_clusters"]

_BLOCK = 2**18


def _first_argmin(values, start):
    """Position of the first minimum of each segment ``values[start[s]:start[s + 1]]``."""
    lengths = np.diff(np.append(start, len(values)))
    hits = np.flatnonzero(values == np.repeat(np.minimum.reduceat(values, start), lengths))
    return hits[np.searchsorted(hits, start)]


def _clusters(x, w, k):
    """Boundaries (L, k + 1) of the clusters of the sorted points x (L, n) with weights w (L, n)."""
    L, n = x.shape
    x = x - np.sum(w * x, axis=1, keepdims=True) / np.sum(w, axis=1, keepdims=True)
    zero = np.zeros((L, 1))
    S0, S1, S2 = (np.concatenate([zero, np.cumsum(z, axis=1)], axis=1).ravel() for z in (w, w * x, w * x * x))

    def cost(i, j):
        mass, first = S0[j] - S0[i], S1[j] - S1[i]
        return np.maximum(S2[j] - S2[i] - first * first / np.where(mass > 0, mass, 1.0), 0.0)

    row = np.arange(L)[:, None] * (n + 1)
    D = cost(np.broadcast_to(row, (L, n + 1)), row + np.arange(n + 1)).ravel()
    best = np.zeros((k, L, n + 1), dtype=np.int32)
    steps = 2 ** np.arange(int(np.ceil(np.log2(n + 1))), -1, -1)
    for m in range(1, k):
        opt, new = best[m], np.zeros(L * (n + 1))
        opt[:, n] = n
        for step in steps:
            js = np.arange(step, n + 1, 2 * step) if step < steps[0] or step == 1 else np.arange(step, n + 1, step)
            if not js.size:
                continue
            low = opt[:, js - step]
            above = opt[:, np.minimum(js + step, n)] if step < steps[0] else js
            high = np.broadcast_to(np.minimum(above, js), low.shape)
            count = (high - low + 1).ravel()
            start = np.concatenate([[0], np.cumsum(count)[:-1]])
            i = np.arange(count.sum()) - np.repeat(start - (low + row).ravel(), count)
            j = (js + row).ravel()
            values = D[i] + cost(i, np.repeat(j, count))
            pick = _first_argmin(values, start)
            new[j] = values[pick]
            opt[:, js] = i[pick].reshape(low.shape) - row
        D = new
    ends = np.empty((L, k + 1), dtype=np.int64)
    ends[:, k], ends[:, 0] = n, 0
    for m in range(k - 1, 0, -1):
        ends[:, m] = best[m][np.arange(L), ends[:, m + 1]]
    return ends


def line_clusters(x, w, k):
    """Optimal clusters of weighted points on the line, one problem per row.

    Parameters
    ----------
    x : numpy array (L, n)
        Sorted points.
    w : numpy array (L, n)
        Nonnegative weights.
    k : int
        Largest number of clusters.

    Returns
    -------
    numpy array (L, k + 1)
        Cluster m of a row is ``x[ends[m]:ends[m + 1]]``. Clusters can be empty when ``k`` exceeds the
        number of different points.

    References
    ----------
    A. Grønlund, K. G. Larsen, A. Mathiasen, J. S. Nielsen, S. Schneider, M. Song. Fast exact k-means, k-medians and
    Bregman divergence clustering in 1D. arXiv:1701.07204, 2017.
    """
    x, w = np.asarray(x, dtype=np.float64), np.asarray(w, dtype=np.float64)
    L, n = x.shape
    if k >= n:
        return np.broadcast_to(np.minimum(np.arange(k + 1), n), (L, k + 1)).copy()
    rows = max(1, _BLOCK // (k * (n + 1)))
    return np.concatenate([_clusters(x[r:r + rows], w[r:r + rows], k) for r in range(0, L, rows)])
