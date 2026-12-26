# SPDX-License-Identifier: MIT
r"""Sketches of point clouds: a few weighted points per projection, with bounds on the error of the distances.

A sketch replaces each projected measure by its best approximation with M weighted points
(:class:`~sliced_transport.KMeansQuantile`). Two sketches with the same projections are compared without the clouds.

On one projection, let D be the distance between the two sketches, and :math:`\varepsilon_\mu, \varepsilon_\nu` the
distances between each measure and its sketch, which are known. Then

.. math:: \max\{D - \varepsilon_\mu - \varepsilon_\nu,\ \sqrt{(D^2 - H)_+}\} \le W_2
    \le \sqrt{D^2 + \varepsilon_\mu^2 + \varepsilon_\nu^2},

where H is computed from the clusters and vanishes when both sketches have the same weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .backends import get_backend
from .kernels import _directions
from .metric import _as_sampler, _project, _root
from .projections import Linear
from .quantile_estimators import KMeansQuantile
from .solvers._common import _as_float, _check_line, _check_points, _unit_weights
from .solvers.line import LineSolver
from .streaming import _same_slices

Array = Any

__all__ = ["SlicedSketch", "sketch_sliced_wasserstein", "sliced_sketch"]


@dataclass(frozen=True, eq=False)
class SlicedSketch:
    """Summary of a cloud made by :func:`sliced_sketch`: arrays of one library, which can be saved.

    Parameters
    ----------
    atoms, weights : arrays (L, M)
        The points kept on each projection and their weights, which sum to 1.
    energies : array (L, M)
        Weighted sum of the squared distances of the points of each cluster to its center.
    theta : array (L, ...)
        The projection parameters.
    projection : projection

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> mu = st.sliced_sketch(np.random.default_rng(0).normal(size=(200, 3)), n_atoms=8, rng=0)
    >>> mu.atoms.shape, mu.weights.shape, mu.theta.shape            # 100 projections, 8 points each
    ((100, 8), (100, 8), (100, 3))
    """

    atoms: Array
    weights: Array
    energies: Array
    theta: Array
    projection: Any = Linear()

    @property
    def error(self) -> Array:
        """Sliced 2-Wasserstein distance between the cloud and its sketch, for these projections."""
        nx = get_backend(self.energies)
        return _root(nx.mean(nx.sum(self.energies)), 2)

    def __repr__(self):
        return f"SlicedSketch(L={self.atoms.shape[0]}, n_atoms={self.atoms.shape[1]}, projection={self.projection!r})"


def sliced_sketch(X: Array, a: Array | None = None, *, n_atoms: int = 16, projection=None, n_projections: int = 100,
                  theta=None, sampler=None, rng=None) -> SlicedSketch:
    """Summarize a cloud by at most ``n_atoms`` weighted points per projection.

    The points are the best ones for the 2-Wasserstein distance on the line. Compare two sketches with
    :func:`sketch_sliced_wasserstein`; they must share their projections, so pass ``theta=sketch.theta``.

    It needs the values of the arrays, so it does not run inside ``jax.jit``.

    Parameters
    ----------
    X : array (n, d)
    a : array (n,), optional
        Weights (normalized to 1; uniform if None).
    n_atoms : int
        Points kept per projection. More points give a smaller error.
    projection : projection on the line, optional
        Default: the linear projection.
    n_projections, theta, sampler, rng
        As in :func:`~sliced_transport.sliced_wasserstein`.

    Returns
    -------
    SlicedSketch

    References
    ----------
    E. Akbari, J. Liu, K. Hamm, S. Kolouri. Sliced Wasserstein sketches with error certificates. arXiv:2610.20788, 2026.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> rng = np.random.default_rng(0)
    >>> mu = st.sliced_sketch(rng.normal(size=(300, 3)), n_projections=20, rng=0)
    >>> nu = st.sliced_sketch(rng.normal(size=(300, 3)) + 1, theta=mu.theta)
    >>> value, lower, upper = st.sketch_sliced_wasserstein(mu, nu, return_bounds=True)
    >>> bool(lower <= value <= upper)
    True
    """
    projection = Linear() if projection is None else projection
    _check_line(projection, "a sketch needs")
    nx = get_backend(X, a, theta)
    X = _as_float(nx, X)
    if len(X.shape) != 2 or 0 in tuple(X.shape):
        raise ValueError(f"X must have shape (n, d) and at least one point, got {tuple(X.shape)}")
    _check_points(nx, X, "X")
    a = _unit_weights(nx, a, X[:, 0], "a")
    if hasattr(projection, "check_points"):
        projection.check_points(nx, X, "X")
    theta = _directions(nx, projection, theta, _as_sampler(sampler, projection), n_projections, X.shape[1], rng, X)
    u = _project(projection, X, theta)
    atoms, weights, energies, _ = KMeansQuantile(n_atoms).cells(u, None if a is None else
                                                                nx.broadcast_to(a, tuple(u.shape)))
    return SlicedSketch(atoms, weights, energies, nx.concat([theta]), projection)


def _mismatch(nx, s, t):
    """Bound (L,) of the terms at the boundaries of the clusters of s, from the energies of the clusters of t."""
    level = nx.cumsum(s.weights)[..., :-1]
    end = nx.cumsum(t.weights)
    k = nx.clip_max(nx.searchsorted(end, level), end.shape[-1] - 1)
    mass, end = nx.take(t.weights, k), nx.take(end, k)
    left, right = nx.maximum(level - end + mass, 0 * level), nx.maximum(end - level, 0 * level)
    size = left * right / nx.where(mass > 0, mass, 0 * mass + 1) * nx.take(t.energies, k)
    jump = nx.maximum(s.atoms[..., 1:] - s.atoms[..., :-1], 0 * level)
    return nx.sum(jump * _root(nx.maximum(size, 0 * size), 2))


def sketch_sliced_wasserstein(mu: SlicedSketch, nu: SlicedSketch, *,
                              return_bounds: bool = False) -> Array:
    """Sliced 2-Wasserstein distance between two sketches, with bounds on the distance between the clouds.

    Parameters
    ----------
    mu, nu : SlicedSketch
        With the same projections.
    return_bounds : bool
        Also return a lower and an upper bound of the sliced distance between the two clouds for the same projections
        (``sliced_wasserstein(X, Y, theta=mu.theta, split_mean=False)``). They hold up to rounding. They do not include
        the error of using a finite number of projections.

    Returns
    -------
    value : array ()
    lower, upper : arrays ()
        Only with ``return_bounds=True``.

    References
    ----------
    E. Akbari, J. Liu, K. Hamm, S. Kolouri. Sliced Wasserstein sketches with error certificates. arXiv:2610.20788, 2026.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.random.default_rng(0).normal(size=(2, 300, 3))
    >>> mu = st.sliced_sketch(X, n_projections=30, rng=0)
    >>> value = st.sketch_sliced_wasserstein(mu, st.sliced_sketch(3 * Y, theta=mu.theta))
    >>> abs(float(value) - float(st.sliced_wasserstein(X, 3 * Y, theta=mu.theta))) < 0.05
    True
    """
    if not isinstance(mu, SlicedSketch) or not isinstance(nu, SlicedSketch):
        raise TypeError("mu and nu must be sketches made by sliced_sketch")
    _same_slices(mu, nu)
    nx = get_backend(mu.atoms, nu.atoms)
    squared = LineSolver(cost=2.0).solve(mu.atoms, nu.atoms, mu.weights, nu.weights).cost
    value = _root(nx.mean(squared), 2)
    if not return_bounds:
        return value
    energies = nx.sum(mu.energies), nx.sum(nu.energies)
    error = _root(energies[0], 2) + _root(energies[1], 2)
    gap = 2 * (_mismatch(nx, mu, nu) + _mismatch(nx, nu, mu))
    zero = 0 * squared
    low = nx.maximum(nx.maximum(_root(squared, 2) - error, zero) ** 2, nx.maximum(squared - gap, zero))
    return value, _root(nx.mean(low), 2), _root(nx.mean(squared + energies[0] + energies[1]), 2)
