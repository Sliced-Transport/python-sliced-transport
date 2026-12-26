# SPDX-License-Identifier: MIT
r"""Projections of Cartan-Hadamard manifolds onto geodesics through the origin.

Formulas of Bonet, Drumetz, Courty, "Sliced-Wasserstein Distances and Flows
on Cartan-Hadamard Manifolds", JMLR 26(32), 2025,
arXiv:2403.06560.
Points are rows of an array ``(..., n, D)``:

========================  =====================================  ==========================
projection                points                                 D
========================  =====================================  ==========================
:class:`Lorentz`          hyperboloid model of hyperbolic space  d + 1
:class:`Poincare`         Poincare ball model                    d
:class:`SPDLogEuclidean`  ``vec(S)``, S positive definite        d^2
:class:`SPDLogCholesky`   ``vec(S)``                             d^2
:class:`SPDAffineInvariant`  ``vec(S)``                          d^2
:class:`Mahalanobis`      vectors, metric ``x^T A y``            d
========================  =====================================  ==========================

``kind="busemann"`` is the horospherical projection (Busemann function) and
``kind="geodesic"`` the coordinate of the closest point of the geodesic; on
the flat cases both coincide up to the sign, which does not change the 1D costs.
"""

from __future__ import annotations

import functools

import numpy as np

from .._matrix import (
    _as_matrices,
    _check_metric,
    _check_spd,
    _haar_conjugate,
    _matrix_dim,
    _matrix_function,
    _sym,
    _unit,
    _wide,
)
from ..backends import get_backend
from ..samplers.sphere import SphereIID
from ..solvers._common import _cast_like, _check_ball_points, _check_hyperboloid_points
from .base import _LineProjection
from .linear import Linear


def _log_above(nx, z, bound):
    """log(z) for z >= bound > 0, where rounding can leave z below its exact lower bound. The gradient is that of z."""
    return nx.log(nx.where(z >= bound, z, bound + (z - nx.stop_gradient(z))))


class _Hyperbolic(_LineProjection):
    def __init__(self, kind: str = "busemann", curvature: float = -1.0):
        if kind not in ("busemann", "geodesic"):
            raise ValueError(f"kind must be 'busemann' or 'geodesic', got {kind!r}")
        if not curvature < 0:
            raise ValueError(f"curvature must be < 0, got {curvature}")
        self.kind, self.curvature = kind, float(curvature)

    def draw(self, L, D, *, rng, like):
        """Uniform directions."""
        nx = get_backend(like)
        return _unit(nx, nx.rng_normal(rng, (L,) + self.param_shape(D), like))

    def __repr__(self):
        return f"{type(self).__name__}(kind={self.kind!r}, curvature={self.curvature:g})"


class Lorentz(_Hyperbolic):
    """Hyperbolic space, hyperboloid model: ``x = (x_0, x_s)`` with ``-x_0^2 + |x_s|^2 = 1 / curvature``, ``x_0 > 0``.

    theta (L, d) are unit directions of the tangent space at the origin
    (without its zero time coordinate).

    Parameters
    ----------
    kind : {"busemann", "geodesic"}
        The Busemann function (default), or the coordinate of the closest point of the geodesic.
    curvature : float
        Curvature of the space, negative (default -1); a constant, without gradient.

    References
    ----------
    C. Bonet, L. Chapel, L. Drumetz, N. Courty. Hyperbolic sliced-Wasserstein via geodesic and horospherical
    projections. TAG-ML workshop at ICML 2023, PMLR 221, arXiv:2211.10066.

    C. Bonet, L. Drumetz, N. Courty. Sliced-Wasserstein distances and flows on Cartan-Hadamard manifolds.
    JMLR 26(32):1-76, 2025, arXiv:2403.06560.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> r = np.array([[0.0], [1.0], [2.0]])
    >>> X = np.hstack([np.cosh(r), np.sinh(r), 0 * r])  # three points of a geodesic
    >>> P = st.projections.Lorentz(kind="geodesic")
    >>> P(X, np.array([[1.0, 0.0]])).round(3).tolist()
    [[0.0, 1.0, 2.0]]
    """

    def param_shape(self, D: int) -> tuple:
        """``(D - 1,)``."""
        if D < 2:
            raise ValueError("points of the hyperboloid need at least 2 coordinates")
        return (int(D) - 1,)

    def check_points(self, nx, X, name):
        """Refuse points off the hyperboloid."""
        _check_hyperboloid_points(nx, X, name, self.curvature)

    def _project(self, nx, X, theta):
        c = (-self.curvature) ** 0.5
        time = X[..., None, :, 0]
        space = nx.matmul(theta, nx.matrix_transpose(X[..., 1:]))
        Z = nx.stop_gradient(X)
        bound = 1.0 / (c * (Z[..., None, :, 0] + nx.sum(Z[..., 1:] ** 2)[..., None, :] ** 0.5))
        down = _log_above(nx, c * (time - space), bound)
        if self.kind == "busemann":
            return down / c
        return 0.5 * (_log_above(nx, c * (time + space), bound) - down) / c


class Poincare(_Hyperbolic):
    """Hyperbolic space, Poincare ball ``|x|^2 < -1 / curvature``; theta (L, d) are ideal points (unit vectors).

    Any sampler of directions can be used, e.g. the quasi-Monte Carlo ones.

    Parameters
    ----------
    kind : {"busemann", "geodesic"}
        The Busemann function (default), or the coordinate of the closest point of the geodesic.
    curvature : float
        Curvature of the space, negative (default -1); a constant, without gradient.

    References
    ----------
    C. Bonet, L. Chapel, L. Drumetz, N. Courty. Hyperbolic sliced-Wasserstein via geodesic and horospherical
    projections. TAG-ML workshop at ICML 2023, PMLR 221, arXiv:2211.10066.

    C. Bonet, L. Drumetz, N. Courty. Sliced-Wasserstein distances and flows on Cartan-Hadamard manifolds.
    JMLR 26(32):1-76, 2025, arXiv:2403.06560.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X = 0.2 * np.random.default_rng(0).uniform(-1, 1, size=(30, 2))  # in the unit ball
    >>> Y = X + [0.6, 0.0]
    >>> round(float(st.sliced_wasserstein(X, Y, projection=st.projections.Poincare(), rng=0)), 3)
    1.068
    """

    def param_shape(self, d: int) -> tuple:
        """``(d,)``."""
        return (int(d),)

    def default_sampler(self):
        """:class:`~sliced_transport.SphereIID`."""
        return SphereIID()

    def check_points(self, nx, X, name):
        """Refuse points outside the ball."""
        _check_ball_points(nx, X, name, self.curvature)

    def _project(self, nx, X, theta):
        c = (-self.curvature) ** 0.5
        t = c * nx.matmul(theta, nx.matrix_transpose(X))
        r2 = c * c * nx.sum(X * X)[..., None, :]
        bound = (1.0 - nx.stop_gradient(r2) ** 0.5) ** 2
        down = _log_above(nx, 1.0 - 2.0 * t + r2, bound)
        if self.kind == "busemann":
            return (down - nx.log(1.0 - r2)) / c
        return 0.5 * (_log_above(nx, 1.0 + 2.0 * t + r2, bound) - down) / c


class _SPD(_LineProjection):
    def param_shape(self, D: int) -> tuple:
        """``(D,)``: ``vec(A)`` of a symmetric direction A at the identity."""
        _matrix_dim(D)
        return (int(D),)

    def draw(self, L, D, *, rng, like):
        """``A = Q diag(v) Q^T``, Q Haar distributed and v uniform on the sphere."""
        nx, d = get_backend(like), _matrix_dim(D)
        g = nx.rng_normal(rng, (L, d + D), like)
        return _haar_conjugate(nx, g[:, d:].reshape(L, d, d), _unit(nx, g[:, :d])).reshape(L, D)

    def as_points(self, X, Y):
        """The projection and the points; clouds of matrices that were not flattened are refused."""
        for Z in (X, Y):
            self.param_shape(Z.shape[-1])
        return self, X, Y

    check_points = staticmethod(_check_spd)


class SPDLogEuclidean(_SPD):
    r"""Positive definite matrices, Log-Euclidean metric: :math:`\langle A, \log S\rangle_F` with ``|A|_F = 1``.

    The points are rows ``vec(S)`` of length d^2.

    References
    ----------
    C. Bonet, B. Malézieux, A. Rakotomamonjy, L. Drumetz, T. Moreau, M. Kowalski, N. Courty. Sliced-Wasserstein on
    symmetric positive definite matrices for M/EEG signals. ICML 2023, arXiv:2303.05798.

    C. Bonet, L. Drumetz, N. Courty. Sliced-Wasserstein distances and flows on Cartan-Hadamard manifolds.
    JMLR 26(32):1-76, 2025, arXiv:2403.06560.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> S = np.stack([np.diag(np.exp(v)) for v in ([3.0, 0.0], [0.0, 5.0], [5.0, 5.0])])
    >>> theta = np.array([[0.6, 0.0, 0.0, 0.8]])  # the matrix diag(0.6, 0.8)
    >>> st.projections.SPDLogEuclidean()(S.reshape(3, 4), theta).round(3).tolist()
    [[1.8, 4.0, 7.0]]
    """

    def flattened(self, nx, *clouds):
        """The linear projection and the logarithms of the points, computed once for all the projections."""
        return Linear(), *(_matrix_function(nx, _as_matrices(X), "log").reshape(tuple(X.shape)) for X in clouds)

    def _project(self, nx, X, theta):
        linear, log = self.flattened(nx, X)
        return linear(log, theta)


def _log_cholesky(nx, X):
    """``vec(strict lower part of L + log diag L)`` of the Cholesky factors L of the rows vec(S)."""
    def coordinates(X):
        S = _as_matrices(X)
        d = S.shape[-1]
        C = nx.cholesky(_sym(nx, S))
        eye = _cast_like(nx, np.eye(d), C)
        lower = _cast_like(nx, np.tril(np.ones((d, d)), -1), C)
        return (C * lower + nx.log(C * eye + (1.0 - eye)) * eye).reshape(tuple(X.shape))

    return _wide(nx, coordinates, X)


class SPDLogCholesky(_SPD):
    """Positive definite matrices, Log-Cholesky: ``<A, strict lower part of L + log diag L>``, ``S = L L^T``.

    theta is ``vec(A)`` with A lower triangular of unit Frobenius norm (the
    direction in the tangent coordinates of the metric). The points are rows ``vec(S)`` of length d^2.

    References
    ----------
    C. Bonet, L. Drumetz, N. Courty. Sliced-Wasserstein distances and flows on Cartan-Hadamard manifolds.
    JMLR 26(32):1-76, 2025, arXiv:2403.06560.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> L = np.array([[1.0, 0.0], [5.0, np.exp(3.0)]])
    >>> S = L @ L.T
    >>> theta = np.array([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])  # two entries of L
    >>> st.projections.SPDLogCholesky()(S.reshape(1, 4), theta).round(3).tolist()
    [[5.0], [3.0]]
    """

    def draw(self, L, D, *, rng, like):
        """A uniform on the unit sphere of lower triangular matrices."""
        nx, d = get_backend(like), _matrix_dim(D)
        mask = _cast_like(nx, np.tril(np.ones((d, d))).reshape(-1), like)
        return _unit(nx, nx.rng_normal(rng, (L, D), like) * mask)

    def flattened(self, nx, *clouds):
        """The linear projection and the coordinates of the points, computed once for all the projections."""
        return Linear(), *(_log_cholesky(nx, X) for X in clouds)

    def _project(self, nx, X, theta):
        linear, coordinates = self.flattened(nx, X)
        return linear(coordinates, theta)


class SPDAffineInvariant(_SPD):
    r"""Positive definite matrices, affine-invariant metric: the Busemann function.

    The points are rows ``vec(S)`` of length d^2.

    With ``A = P diag(a) P^T`` (a ascending) and the Cholesky factor C of
    ``P^T S P``, :math:`B_A(S) = -2 \sum_i a_i \log C_{ii}`. One Cholesky factorization per projection
    and point: costly, prefer :class:`SPDLogEuclidean` in large problems.
    The direction A is not differentiated.

    References
    ----------
    C. Bonet, B. Malézieux, A. Rakotomamonjy, L. Drumetz, T. Moreau, M. Kowalski, N. Courty. Sliced-Wasserstein on
    symmetric positive definite matrices for M/EEG signals. ICML 2023, arXiv:2303.05798.

    C. Bonet, L. Drumetz, N. Courty. Sliced-Wasserstein distances and flows on Cartan-Hadamard manifolds.
    JMLR 26(32):1-76, 2025, arXiv:2403.06560.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> A = np.random.default_rng(0).normal(size=(2, 15, 3, 3))
    >>> X, Y = (A @ A.transpose(0, 1, 3, 2) + np.eye(3)).reshape(2, 15, 9)  # rows vec(S)
    >>> P = st.projections.SPDAffineInvariant()
    >>> round(float(st.sliced_wasserstein(X, Y, projection=P, rng=0)), 3)
    0.254
    """

    def _project(self, nx, X, theta):
        return _wide(nx, functools.partial(self._busemann, nx), X, theta)

    @staticmethod
    def _busemann(nx, X, theta):
        S = _as_matrices(X)
        d = S.shape[-1]
        a, P = nx.eigh(_sym(nx, nx.stop_gradient(theta).reshape(-1, d, d)))
        P = P[:, None]
        M = nx.matmul(nx.matrix_transpose(P), _sym(nx, S)[..., None, :, :, :], P)
        C = nx.cholesky(_sym(nx, M))
        eye = _cast_like(nx, np.eye(d), C)
        logdiag = nx.sum(nx.log(C * eye + (1.0 - eye)) * eye)
        return -2.0 * nx.sum(a[:, None, :] * logdiag)


class Mahalanobis(_LineProjection):
    """Vectors with the metric ``x^T A y``, A (d, d) positive definite: ``x^T A v`` with ``v^T A v = 1``.

    References
    ----------
    C. Bonet, L. Drumetz, N. Courty. Sliced-Wasserstein distances and flows on Cartan-Hadamard manifolds.
    JMLR 26(32):1-76, 2025, arXiv:2403.06560.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> P = st.projections.Mahalanobis(np.diag([4.0, 1.0]))
    >>> theta = np.array([[0.5, 0.0], [0.0, 1.0]])  # vectors of norm 1 for this metric
    >>> P(np.array([[3.0, 1.0]]), theta).round(3).tolist()  # 4 * 3 * 0.5 and 1 * 1 * 1
    [[6.0], [1.0]]
    """

    def __init__(self, A) -> None:
        self.A = A if hasattr(A, "shape") else np.asarray(A)

    def check_points(self, nx, X, name):
        """Refuse a matrix A that is not symmetric positive definite."""
        self.param_shape(X.shape[-1])
        _check_metric(self.A)

    def param_shape(self, d: int) -> tuple:
        """``(d,)``."""
        if tuple(self.A.shape) != (d, d):
            raise ValueError(f"A has shape {tuple(self.A.shape)}, the points have dimension {d}")
        return (int(d),)

    def draw(self, L, d, *, rng, like):
        """Uniform on the unit sphere of the metric."""
        nx = get_backend(like)
        g = _unit(nx, nx.rng_normal(rng, (L, d), like))
        return nx.matmul(g, _matrix_function(nx, _cast_like(nx, self.A, g), "rsqrt"))

    def _project(self, nx, X, theta):
        return nx.matmul(theta, _cast_like(nx, self.A, theta), nx.matrix_transpose(X))
