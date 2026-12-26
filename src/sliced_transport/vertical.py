# SPDX-License-Identifier: MIT
r"""Vertical sliced Wasserstein (VSW): a distance between two collections of clouds.

A projection is a random smooth function f. It replaces each cloud by one number, the average of f over the points
of the cloud. A collection of clouds becomes a set of numbers, and the two sets are compared by 1D optimal transport.

The function f is a Gaussian process with a Gaussian kernel. With random Fourier features,

.. math:: f(x) = \langle g, \phi(x) \rangle, \quad
          \phi(x) = M^{-1/2} (\cos \langle w_1, x\rangle, \sin \langle w_1, x\rangle, \ldots,
                               \cos \langle w_M, x\rangle, \sin \langle w_M, x\rangle), \quad g \sim N(0, I),

so the average of f over a cloud is the inner product of g with the average of :math:`\phi`, the embedding of the
cloud. VSW is therefore the sliced Wasserstein distance between the embeddings, times a constant: a Gaussian g is a
uniform direction times an independent length.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

from ._options import takes_options_of
from .adaptive import as_auto
from .backends import get_backend
from .costs import Power
from .distances import sliced_wasserstein
from .kernels import _measures
from .solvers._common import _as_float, _cast_like, _unit_weights

Array = Any

__all__ = ["fourier_mean_embedding", "vertical_sliced_wasserstein"]


def fourier_mean_embedding(Xs, frequencies: Array, *, a=None) -> Array:
    """Average of random Fourier features over the points of each cloud.

    The squared Euclidean distance between two embeddings approximates the squared maximum mean discrepancy (MMD)
    between the clouds.

    Parameters
    ----------
    Xs : list of arrays (n_i, d) or array (N, n, d)
        The clouds.
    frequencies : array (M, d)
        Frequencies of the features. For the Gaussian kernel ``exp(-|x - y|^2 / (2 s^2))``, draw them from
        ``N(0, I / s^2)``.
    a : list of arrays (n_i,), optional
        Weights of the points of each cloud, normalized to sum to 1. Entries may be None.

    Returns
    -------
    array (N, 2 M)
        One row per cloud. Differentiable in the points.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> clouds = [np.zeros((5, 2)), np.ones((3, 2))]
    >>> frequencies = np.random.default_rng(0).normal(size=(5000, 2))   # Gaussian kernel, s = 1
    >>> E = st.fourier_mean_embedding(clouds, frequencies)
    >>> E.shape, round(float(((E[0] - E[1]) ** 2).sum()), 1)      # near 2 - 2 exp(-1)
    ((2, 10000), 1.3)
    """
    clouds, weights = _measures(Xs, a, "Xs")
    nx = get_backend(clouds[0], frequencies)
    first = _as_float(nx, clouds[0])
    W = _cast_like(nx, frequencies, first)
    if len(W.shape) != 2 or W.shape[1] != first.shape[1]:
        raise ValueError(f"frequencies must have shape (M, {first.shape[1]}), got {tuple(W.shape)}")
    rows = []
    for X, w in zip(clouds, weights):
        angles = nx.matmul(W, nx.matrix_transpose(_cast_like(nx, X, first)))
        values = nx.concat_rows([nx.cos(angles), nx.sin(angles)])
        w = _unit_weights(nx, w, angles, "the weights of a cloud")
        rows.append((nx.mean(values) if w is None else nx.sum(values * w))[None])
    return nx.concat_rows(rows) / W.shape[0] ** 0.5


@takes_options_of(sliced_wasserstein, "projection", "theta")
def vertical_sliced_wasserstein(Xs, Ys, a=None, b=None, *, bandwidth: float,
                                p: float = 2, n_features: int = 512, weights_x=None, weights_y=None, rng=None,
                                **kw) -> Array:
    """Vertical sliced Wasserstein (VSW) distance between two collections of clouds.

    Experimental: the interface may change.

    Use it to compare two sets of shapes, or two datasets seen as one cloud per class. Inside the clouds it compares
    averages of smooth functions, as the MMD does; between the clouds it is an optimal transport distance.

    Parameters
    ----------
    Xs, Ys : lists of arrays (n_i, d), (m_j, d), or arrays (N, n, d), (M, m, d)
        The two collections. The clouds may have different sizes.
    a, b : lists of arrays (n_i,), (m_j,), optional
        Weights of the points of each cloud (normalized to 1; uniform if None). Entries may be None.
    bandwidth : float
        Standard deviation s of the kernel ``exp(-|x - y|^2 / (2 s^2))`` behind the random functions, in the unit of
        the points. Details much smaller than s are not seen, and clouds much farther apart than s all look equally
        far. The median distance between points of the pooled data is a common choice.
    p : float
        Order of the 1D Wasserstein distances.
    n_features : int
        Number of frequencies of the random functions, shared by all projections. Their error is not part of the
        tolerance of an automatic ``n_projections``.
    weights_x, weights_y : arrays (N,), (M,), optional
        Weights of the clouds, with equal total mass (uniform if None).
    rng : int, generator or key
        Randomness of the frequencies and of the projections. A fixed seed gives a fixed distance.
    **kw
        Other arguments of :func:`~sliced_transport.sliced_wasserstein`: ``n_projections``, ``sampler``...

    Returns
    -------
    array ()
        The distance, with the root ``1/p``. Differentiable in the points.

    Notes
    -----
    With a finite ``n_features``, two different collections can in principle be at distance zero. With one cloud on
    each side and ``p=2``, the value is the MMD between the two clouds, up to the error of the features.

    References
    ----------
    E. Akbari, A. Moradipari, K. Han, H. Pirsiavash, Y. Bai, R. Diaz Martin, S. Kolouri. Vertical sliced Wasserstein
    distances for meta-measures. arXiv:2610.20743, 2026.

    A. Rahimi, B. Recht. Random features for large-scale kernel machines. NeurIPS 2007.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> shapes = np.random.default_rng(1).normal(size=(9, 30, 2))            # nine clouds
    >>> Xs, Ys = shapes[:5], shapes[5:] * [3.0, 1.0]
    >>> round(float(st.vertical_sliced_wasserstein(Xs, Ys, bandwidth=2.0, rng=0)), 3)
    0.437
    """
    if not bandwidth > 0:
        raise ValueError(f"bandwidth must be positive, got {bandwidth!r}")
    if int(n_features) != n_features or n_features < 1:
        raise ValueError(f"n_features must be a positive integer, got {n_features!r}")
    for key in ("projection", "theta"):
        if key in kw:
            raise TypeError(f"vertical_sliced_wasserstein takes no {key}: its projections are random functions")
    first = _measures(Xs, None, "Xs")[0][0]
    nx = get_backend(first)
    first = _as_float(nx, first)
    next_rng = nx.rng_stream(rng)
    W = nx.rng_normal(next_rng(), (int(n_features), first.shape[1]), first) / bandwidth
    U = fourier_mean_embedding(Xs, W, a=a)
    V = fourier_mean_embedding(Ys, W, a=b)
    p = Power(p).p
    D = U.shape[1]
    length = math.exp((math.lgamma((D + p) / 2) - math.lgamma(D / 2)) / p) * 2 ** 0.5
    auto = as_auto(kw.get("n_projections", 0))
    if auto is not None:
        kw["n_projections"] = replace(auto, atol=auto.atol / length)
    distance = sliced_wasserstein(U, V, weights_x, weights_y, p=p, rng=next_rng(), **kw)
    return nx.astype(length * distance, nx.dtype(distance))
