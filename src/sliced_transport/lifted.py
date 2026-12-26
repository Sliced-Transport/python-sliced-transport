# SPDX-License-Identifier: MIT
"""Lifted ground costs: metrics between points of the original space.

A lifted cost ``c(x, y)`` is evaluated elementwise over pairs: inputs of shape
(..., K, d) -> (..., K). The sliced pipeline evaluates it on the pairs of each
projection's 1D optimal plan, giving the cost of that (generally suboptimal)
coupling in the original space. Any callable with this signature works, e.g.
``lambda x, y: abs(x - y).sum(-1)`` (L1) with the array library's operators.
"""

from __future__ import annotations

import math
from typing import Any, Protocol, runtime_checkable

from ._matrix import (
    _as_matrices,
    _check_metric,
    _check_spd,
    _decode,
    _matrix_function,
    _sym,
    _trace,
    _trace_sqrt,
    _wide,
)
from .backends import get_backend
from .costs import Power, _safe_power, as_cost
from .solvers._common import (
    _cast_like,
    _check_ball_points,
    _check_factors,
    _check_hyperboloid_points,
    _check_sphere_points,
    _factors,
    _pair_keys,
)

__all__ = [
    "AffineInvariantDistance", "BuresWasserstein", "Euclidean", "HybridDistance", "LiftedCost",
    "LogEuclideanDistance", "LorentzDistance", "MahalanobisDistance", "PoincareDistance", "SphereGeodesic",
    "as_lifted",
]

Array = Any


@runtime_checkable
class LiftedCost(Protocol):
    """Ground cost between points of the original space, evaluated over pairs.

    ``c(x, y)`` maps x, y of shape (..., K, d) to (..., K). Write it with
    backend ops (``nx = get_backend(x, y)``) and Python operators so it runs
    on every backend; with ``ground_cost=c`` gradients flow to X and Y through
    ``c``.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.array([[0.0, 0.0], [0.0, 1.0]]), np.array([[3.0, 2.0], [3.0, 1.0]])
    >>> manhattan = lambda x, y: abs(x - y).sum(-1)  # one cost per pair of rows
    >>> value = st.Lifted(st.Linear(), st.Min(), manhattan, p=1)(X, Y, rng=0)
    >>> isinstance(manhattan, st.LiftedCost), round(float(value), 3)
    (True, 4.0)
    """

    def __call__(self, x: Array, y: Array, /) -> Array:
        """Costs c(x_k, y_k) of shape (..., K)."""
        ...


def _power(z, p):
    if p == 1.0:
        return z
    if p == 2.0:
        return z * z
    return z ** p


class _MetricPower:
    """d(x, y)^p for a distance d, p >= 1."""

    def __init__(self, p: float = 2.0):
        self.p = Power(p).p

    def __repr__(self):
        return f"{type(self).__name__}(p={self.p:g})"


class Euclidean(_MetricPower):
    """c(x, y) = ||x - y||^p (p >= 1). The gradient at x == y is 0 (p > 1) or a subgradient 0 (p = 1).

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> x, y = np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([[3.0, 4.0], [1.0, 3.0]])
    >>> st.Euclidean(p=1)(x, y).round(3).tolist()  # one cost per pair of rows
    [5.0, 2.0]
    >>> round(float(st.Lifted(st.Linear(), st.Min(), st.Euclidean(p=1), p=1)(x, y, rng=0)), 3)
    3.384
    """

    def __call__(self, x, y):
        nx = get_backend(x, y)
        z = x - y
        return _safe_power(nx.sum(z * z), 0.5 * self.p)


class MahalanobisDistance:
    """``((x - y)^T A (x - y))^(p / 2)`` for vectors and a positive definite matrix A (d, d), p >= 1.

    Ground cost of :class:`~sliced_transport.projections.Mahalanobis`; ``A = I`` gives :class:`Euclidean`. A is not
    copied: pass a copy if you change it in place later.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> c = st.lifted.MahalanobisDistance(np.diag([4.0, 1.0]))
    >>> c(np.array([[0.0, 0.0]]), np.array([[1.0, 2.0]])).round(3).tolist()  # 4 * 1^2 + 1 * 2^2
    [8.0]
    """

    def __init__(self, A, p: float = 2.0):
        self.A, self._norm = A, Euclidean(p)
        self.p = self._norm.p

    def __call__(self, x, y):
        nx = get_backend(x, y)
        A = _cast_like(nx, self.A, x)
        if tuple(A.shape) != (x.shape[-1],) * 2:
            raise ValueError(f"A has shape {tuple(A.shape)}, the points have dimension {x.shape[-1]}")
        return self._norm(nx.matmul(x - y, nx.cholesky(A)), 0.0 * x)

    def check_points(self, nx, X, name):
        """Refuse a matrix A that is not symmetric positive definite."""
        _check_metric(self.A)

    def __repr__(self):
        return f"MahalanobisDistance(p={self.p:g})"


class SphereGeodesic(_MetricPower):
    """c(x, y) = arccos(<x, y>)^p for unit vectors.

    Computed as ``2 atan2(|x - y|, |x + y|)``, which is precise for close points. For
    equal or opposite points the gradient is set to 0.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> x, y = np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    >>> st.SphereGeodesic(p=1)(x, y).round(3).tolist()  # a quarter and a half of a great circle
    [1.571, 3.142]
    """

    def __call__(self, x, y):
        nx = get_backend(x, y)
        minus, plus = nx.sum((x - y) * (x - y)), nx.sum((x + y) * (x + y))
        inside = (minus > 0.0) & (plus > 0.0)
        ang = 2.0 * nx.atan2(nx.where(inside, minus, 1.0) ** 0.5, nx.where(inside, plus, 1.0) ** 0.5)
        zero = 0.0 * minus
        ang = nx.where(inside, ang, nx.where(minus > 0.0, zero + math.pi, zero))
        return _power(ang, self.p)

    check_points = staticmethod(_check_sphere_points)


class BuresWasserstein:
    r"""Squared 2-Wasserstein distance between Gaussians, for ``ground_cost=``.

    Each row of the points is one Gaussian, made by :func:`~sliced_transport.encode_gaussians`. The cost is
    :math:`\|m - n\|^2 + \mathrm{tr}(S + T - 2 (S^{1/2} T S^{1/2})^{1/2})`
    for rows ``[m, vec(S)]``, ``[n, vec(T)]`` of :func:`encode_gaussians`.

    References
    ----------
    M. Gelbrich. On a formula for the L2 Wasserstein metric between measures on Euclidean and Hilbert
    spaces. Mathematische Nachrichten 147, 1990.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> x = st.encode_gaussians(np.zeros((1, 2)), np.eye(2)[None])  # N(0, I)
    >>> y = st.encode_gaussians(np.array([[3.0, 0.0]]), 4 * np.eye(2)[None])  # deviations 2
    >>> st.BuresWasserstein()(x, y).round(3).tolist()  # 3^2 + 1^2 + 1^2
    [11.0]
    """

    p = 2.0

    @staticmethod
    def _from_root(nx, x, y, root):
        m, S = _decode(x)
        n, T = _decode(y)
        z = m - n
        cost = nx.sum(z * z) + _trace(nx, S) + _trace(nx, T) - 2.0 * _trace_sqrt(nx, nx.matmul(root, T, root))
        return nx.maximum(cost, 0.0 * cost)

    def __call__(self, x, y):
        nx = get_backend(x, y)
        return _wide(nx, lambda x, y: self._from_root(nx, x, y, _matrix_function(nx, _decode(x)[1], "sqrt")), x, y)

    def indexed(self, nx, X, Y, i, j):
        """Costs of the pairs ``(X[i], Y[j])``: one matrix root per row of X, and each distinct pair priced once."""
        m, dtype = Y.shape[0], nx.dtype(X)
        X, Y = nx.astype(X, nx.acc_dtype(X)), nx.astype(Y, nx.acc_dtype(Y))
        shape = tuple(i.shape)
        i, j = i.reshape(-1), j.reshape(-1)
        inverse = None
        if not nx.static_shapes(i):
            key, decode = _pair_keys(nx, i, j, X.shape[0], m)
            pairs, _ = nx.coalesce(key, nx.stop_gradient(0.0 * nx.take_rows(X[:, :1], i)[:, 0]))
            inverse = nx.searchsorted(pairs, key)
            i, j = decode(pairs)
        roots = _matrix_function(nx, _decode(X)[1], "sqrt")
        d = roots.shape[-1]
        root = nx.take_rows(roots.reshape(-1, d * d), i).reshape(-1, d, d)
        cost = nx.astype(self._from_root(nx, nx.take_rows(X, i), nx.take_rows(Y, j), root), dtype)
        return (cost if inverse is None else nx.take(cost, inverse)).reshape(shape)

    def __repr__(self):
        return "BuresWasserstein()"


class _HyperbolicDistance(_MetricPower):
    def __init__(self, p: float = 2.0, curvature: float = -1.0):
        super().__init__(p)
        if not curvature < 0:
            raise ValueError(f"curvature must be < 0, got {curvature}")
        self.curvature = float(curvature)

    def __call__(self, x, y):
        nx = get_backend(x, y)
        u = self._cosh_minus_one(nx, x, y)
        pos = u > 0.0
        s = nx.where(pos, u, 0.0 * u + 1.0)
        d = nx.log1p(s + (s * (s + 2.0)) ** 0.5) / (-self.curvature) ** 0.5
        return nx.where(pos, _power(d, self.p), 0.0 * u)

    def __repr__(self):
        return f"{type(self).__name__}(p={self.p:g}, curvature={self.curvature:g})"


class LorentzDistance(_HyperbolicDistance):
    """d(x, y)^p on the hyperboloid model, rows ``(x_0, x_s)`` (see :class:`~sliced_transport.projections.Lorentz`).

    ``curvature`` is negative (default -1) and must be that of the projection.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> x, y = np.array([[1.0, 0.0, 0.0]]), np.array([[np.cosh(2.0), np.sinh(2.0), 0.0]])
    >>> st.lifted.LorentzDistance(p=1)(x, y).round(3).tolist()  # x is the origin
    [2.0]
    """

    def check_points(self, nx, X, name):
        """Refuse points off the hyperboloid."""
        _check_hyperboloid_points(nx, X, name, self.curvature)

    def _cosh_minus_one(self, nx, x, y):
        c = (-self.curvature) ** 0.5
        s, t = 1.0 + c * x[..., 0], 1.0 + c * y[..., 0]
        z = c * x[..., 1:] / s[..., None] - c * y[..., 1:] / t[..., None]
        return 0.5 * nx.sum(z * z) * s * t


class PoincareDistance(_HyperbolicDistance):
    """d(x, y)^p on the Poincare ball (see :class:`~sliced_transport.projections.Poincare`).

    ``curvature`` is negative (default -1) and must be that of the projection.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> x, y = np.array([[0.0, 0.0]]), np.array([[0.5, 0.0], [0.9, 0.0]])
    >>> st.lifted.PoincareDistance(p=1)(x, y).round(3).tolist()  # log((1 + r) / (1 - r))
    [1.099, 2.944]
    """

    def check_points(self, nx, X, name):
        """Refuse points outside the ball."""
        _check_ball_points(nx, X, name, self.curvature)

    def _cosh_minus_one(self, nx, x, y):
        k, z = self.curvature, x - y
        return -2.0 * k * nx.sum(z * z) / ((1.0 + k * nx.sum(x * x)) * (1.0 + k * nx.sum(y * y)))


class LogEuclideanDistance(_MetricPower):
    """``|log S - log T|_F^p`` for rows vec(S), vec(T) of positive definite matrices.

    References
    ----------
    V. Arsigny, P. Fillard, X. Pennec, N. Ayache. Log-Euclidean metrics for fast and simple calculus on
    diffusion tensors. Magnetic Resonance in Medicine 56(2), 2006.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> S, T = np.eye(2), np.diag([np.exp(3.0), np.exp(4.0)])
    >>> st.lifted.LogEuclideanDistance(p=1)(S.reshape(1, 4), T.reshape(1, 4)).round(3).tolist()
    [5.0]
    """

    def __call__(self, x, y):
        cost, x, y = self.flattened(get_backend(x, y), x, y)
        return cost(x, y)

    def flattened(self, nx, X, Y):
        """The Euclidean cost and the logarithms of the points."""
        logs = (_matrix_function(nx, _as_matrices(Z), "log").reshape(tuple(Z.shape)) for Z in (X, Y))
        return Euclidean(self.p), *logs

    check_points = staticmethod(_check_spd)


class AffineInvariantDistance(_MetricPower):
    """``|log(S^{-1/2} T S^{-1/2})|_F^p`` for rows vec(S), vec(T) of positive definite matrices.

    References
    ----------
    X. Pennec, P. Fillard, N. Ayache. A Riemannian framework for tensor computing. IJCV 66(1), 2006.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> S, T, G = np.eye(2), np.diag([np.exp(3.0), np.exp(4.0)]), np.array([[1.0, 2.0], [0.0, 1.0]])
    >>> rows = [np.stack([M, G @ M @ G.T]).reshape(2, 4) for M in (S, T)]
    >>> st.lifted.AffineInvariantDistance(p=1)(*rows).round(3).tolist()  # G does not change it
    [5.0, 5.0]
    """

    def __call__(self, x, y):
        nx = get_backend(x, y)

        def cost(x, y):
            R = _matrix_function(nx, _as_matrices(x), "rsqrt")
            L = _matrix_function(nx, _sym(nx, nx.matmul(R, _as_matrices(y), R)), "log").reshape(tuple(x.shape))
            L = nx.where(nx.sum(abs(x - y))[..., None] > 0, L, 0.0 * L)
            return Euclidean(self.p)(L, 0.0 * L)

        return _wide(nx, cost, x, y)

    check_points = staticmethod(_check_spd)


class HybridDistance:
    """Sum over the components of a point of their ground costs ``c_k(x_k, y_k)``.

    Ground cost of :class:`~sliced_transport.projections.HierarchicalHybrid`. With costs ``d_k^p`` of the same
    exponent p, it is the p-th power of a metric on the product space.

    Parameters
    ----------
    factors : list of (ground cost, D)
        Ground costs and dimensions of the components, in the order of the concatenation, e.g.
        ``[(Euclidean(2), 3), (SphereGeodesic(2), 3)]`` for positions and unit normals.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> c = st.lifted.HybridDistance([(st.Euclidean(), 2), (st.SphereGeodesic(), 2)])
    >>> x, y = np.array([[0.0, 0.0, 1.0, 0.0]]), np.array([[3.0, 4.0, 0.0, 1.0]])
    >>> c(x, y).round(3).tolist()  # 5^2 + (pi / 2)^2
    [27.467]
    """

    def __init__(self, factors) -> None:
        self.factors = _factors(factors, "ground cost")
        if not self.factors or not all(callable(c) for c, _ in self.factors):
            raise ValueError("factors must be a nonempty list of (ground cost, dimension), where a ground cost is an "
                             f"object such as st.Euclidean() or a function c(x, y), got {factors!r}")
        exponents = {getattr(c, "p", None) for c, _ in self.factors}
        self.p = exponents.pop() if len(exponents) == 1 else None
        if self.p is None and None not in exponents:
            self.p = math.nan

    def __call__(self, x, y):
        dim = sum(D for _, D in self.factors)
        if x.shape[-1] != dim or y.shape[-1] != dim:
            raise ValueError(f"points must have dimension {dim}, got {x.shape[-1]} and {y.shape[-1]}")
        out, k = 0.0, 0
        for c, D in self.factors:
            out = out + c(x[..., k:k + D], y[..., k:k + D])
            k += D
        return out

    def check_points(self, nx, X, name):
        """The checks of the components."""
        _check_factors(self.factors, nx, X, name)

    def __repr__(self):
        return f"HybridDistance({self.factors!r})"


def as_lifted(lifted, cost) -> LiftedCost:
    """Normalize ``lifted``: "euclidean" / "sphere_geodesic" (exponent p from ``cost``) or a callable.

    Parameters
    ----------
    lifted : {"euclidean", "sphere_geodesic"} or LiftedCost
        A name selects :class:`Euclidean` or :class:`SphereGeodesic` with the
        exponent of the power cost ``cost``; a callable is returned as is.
    cost : float or callable
        The 1D cost; must be a number p (or ``Power(p)``) for the named metrics.

    Returns
    -------
    LiftedCost
    """
    if isinstance(lifted, str):
        named = {"euclidean": Euclidean, "sphere_geodesic": SphereGeodesic}
        if lifted not in named:
            raise ValueError(f"ground_cost must be one of {sorted(named)} or a callable, got {lifted!r}")
        h = as_cost(cost)
        if not isinstance(h, Power):
            raise ValueError(f"ground_cost={lifted!r} takes its exponent p from a power cost; got cost={h!r}. "
                             f"Pass e.g. ground_cost=sliced_transport.lifted.Euclidean(p) explicitly.")
        return named[lifted](h.p)
    if callable(lifted) and not isinstance(lifted, type):
        return lifted
    got = f"an array of shape {tuple(lifted.shape)}" if hasattr(lifted, "shape") else repr(lifted)
    raise TypeError(f"ground_cost must be a string or a callable c(x, y), got {got}")
