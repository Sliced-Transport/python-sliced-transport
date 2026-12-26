# SPDX-License-Identifier: MIT
r"""Approximation of the sliced 2-Wasserstein distance without random projections.

The projections of a centered cloud in high dimension are often close to a normal law whose variance does not depend on
the direction. Replacing them by that law gives a formula in the means and the average squared norms:

.. math:: \mathrm{SW}_2^2(\mu, \nu) \approx \frac{1}{d} \big(\sqrt{m_2(\bar\mu)} - \sqrt{m_2(\bar\nu)}\big)^2
          + \frac{1}{d} \|m_\mu - m_\nu\|^2, \qquad m_2(\bar\mu) = E \|X - m_\mu\|^2.
"""

from __future__ import annotations

from typing import Any

from .backends import get_backend
from .metric import _center, _root
from .solvers._common import _as_float, _cast_like, _check_points, _shape_hint, _unit_weights

Array = Any

__all__ = ["fast_sliced_wasserstein"]


def fast_sliced_wasserstein(X: Array, Y: Array, a: Array | None = None, b: Array | None = None) -> Array:
    """Approximate sliced 2-Wasserstein distance from the means and the average squared norms.

    It has no random projections and no sorting: the cost is O((n + m) d). It is made for data of high dimension whose
    coordinates are not strongly dependent. It only sees the means and the total variances: two different clouds that
    share them are at distance 0.

    Parameters
    ----------
    X, Y : arrays (..., n, d), (..., m, d)
    a, b : arrays (..., n), (..., m), optional
        Weights (normalized to 1; uniform if None).

    Returns
    -------
    array (...)
        The distance, with a square root. Differentiable in the points and the weights.

    References
    ----------
    K. Nadjahi, A. Durmus, P. E. Jacob, R. Badeau, U. Şimşekli. Fast approximation of the sliced-Wasserstein distance
    using concentration of random projections. NeurIPS 2021, arXiv:2106.15427, Eq. 14.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.random.default_rng(1).normal(size=(2, 100, 1000))          # high dimension
    >>> round(float(st.fast_sliced_wasserstein(X, 2 * Y + 1)), 2)
    1.43
    >>> round(float(st.sliced_wasserstein(X, 2 * Y + 1, rng=0)), 2)
    1.46
    """
    nx = get_backend(X, Y, a, b)
    X = _as_float(nx, X)
    Y = _cast_like(nx, Y, X)
    if len(X.shape) < 2 or len(Y.shape) < 2 or X.shape[-1] != Y.shape[-1] or 0 in (*X.shape[-2:], *Y.shape[-2:]):
        raise ValueError(f"X and Y must have shapes (..., n, d) and (..., m, d), got {tuple(X.shape)}, "
                         f"{tuple(Y.shape)}{_shape_hint(X, Y)}")
    means, spreads = [], []
    for Z, w, name, weights in ((X, a, "X", "a"), (Y, b, "Y", "b")):
        _check_points(nx, Z, name)
        w = _unit_weights(nx, w, Z[..., 0], weights, batches=True)
        centered, mean, _ = _center(nx, Z, None if w is None else w[..., None, :])
        norms = nx.sum(centered * centered)
        means.append(mean)
        spreads.append(_root(nx.mean(norms) if w is None else nx.sum(w * norms), 2))
    shift = (means[0][0] - means[1][0]) + (means[0][1] - means[1][1])
    squared = (spreads[0] - spreads[1]) ** 2 + nx.sum(shift * shift)[..., 0]
    return nx.astype(_root(squared / X.shape[-1], 2), nx.dtype(X))
