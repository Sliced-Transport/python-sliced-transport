# SPDX-License-Identifier: MIT
"""Projections of the sphere S^{d-1} onto great circles (spherical sliced Wasserstein) and, below, onto lines.

For a frame U = [U1, U2] in V_{d,2}, P^U(x) = U^T x / ||U^T x|| lies on S^1,
with coordinate in [0, 1)

    t = (pi + atan2(-<x, U2>, -<x, U1>)) / (2 pi),

the convention of POT's ``projection_sphere_to_circle`` / ``get_coordinate_circle``
(Bonet et al. 2023). atan2 is invariant to positive scaling, so the
normalization by ||U^T x|| is skipped. Points with U^T x = 0 (where P^U is
undefined) get the coordinate 0.5.
"""

from __future__ import annotations

import math

import numpy as np

from ..backends import get_backend
from ..samplers import SphereIID, StiefelIID
from ..solvers._common import _check_sphere_points, _unit_rows
from .base import _LineProjection, check_shapes


class SphereToCircle:
    """x in ``S^{d-1}`` -> coordinate in [0, 1) on the great circle spanned by theta (L, d, 2).

    References
    ----------
    C. Bonet, P. Berg, N. Courty, F. Septier, L. Drumetz, M.-T. Pham. Spherical sliced-Wasserstein. ICLR
    2023.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    >>> theta = np.eye(3)[None, :, :2]  # the great circle of the first two axes
    >>> st.SphereToCircle()(X, theta).round(3).tolist()  # angles divided by 2 pi
    [[0.25, 0.5, 0.75]]
    """

    topology = "circle"

    def param_shape(self, d: int) -> tuple:
        """``(d, 2)``: an orthonormal 2-frame spanning the great circle."""
        return (int(d), 2)

    def default_sampler(self):
        """:class:`~sliced_transport.StiefelIID` with k = 2."""
        return StiefelIID(2)

    check_points = staticmethod(_check_sphere_points)

    def __call__(self, X, theta):
        """Circle coordinates in [0, 1) of shape (..., L, n) for X (..., n, d)."""
        check_shapes(self, X, theta)
        nx = get_backend(X, theta)
        Xt = nx.matrix_transpose(X)
        s1 = nx.matmul(theta[..., 0], Xt)
        s2 = nx.matmul(theta[..., 1], Xt)
        axis = (s1 == 0.0) & (s2 == 0.0)
        s1, s2 = nx.where(axis, -1.0, s1), nx.where(axis, 0.0, s2)
        t = (nx.atan2(-s2, -s1) + math.pi) / (2.0 * math.pi)
        return nx.where(t >= 1.0, t - 1.0, t)

    def __repr__(self):
        return "SphereToCircle()"


class Stereographic(_LineProjection):
    """x in ``S^{d-1}`` -> a line, by a stereographic projection made nearly isometric (S3W).

    The sphere without a pole ``s`` is mapped to the ball of radius 1: a point goes to the direction of its component
    orthogonal to the pole, at a distance equal to its angle to the opposite pole ``-s`` divided by pi. The result is
    then projected on a direction ``v`` orthogonal to the pole.

    Parameters
    ----------
    pole : array (d,), optional
        Fixed pole; ``[0, ..., 0, 1]`` in the paper. By default every projection has its own random pole, so that no
        direction of the sphere is special. This is a variant of the rotationally invariant extension of the paper, with
        one rotation per projection: the p-th powers are averaged over the poles, and the root is taken at the end.

    Notes
    -----
    theta is ``(L, d, 2)`` with the frames ``(v, s)`` for random poles, and ``(L, d)`` with ``v`` for a fixed pole
    (its component along the pole is removed and the rest is scaled to norm 1, so ``v`` must not be parallel to it).
    A point at the pole, up to rounding, has no direction and gets that of ``v``.
    Lengths are divided by pi, so the values are pi times smaller than with the scale of the paper.

    References
    ----------
    H. Tran, Y. Bai, A. Kothapalli, A. Shahbazi, X. Liu, R. Diaz Martin, S. Kolouri. Stereographic spherical sliced
    Wasserstein distances. ICML 2024, arXiv:2402.02345.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> P = st.projections.Stereographic(pole=[0.0, 0.0, 1.0])
    >>> X = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.6, 0.0, -0.8]])
    >>> P(X, np.array([[1.0, 0.0, 0.0]])).round(3).tolist()  # from the angle to [0, 0, -1], over pi
    [[0.5, -0.5, 0.205]]
    """

    check_points = staticmethod(_check_sphere_points)

    def __init__(self, pole=None) -> None:
        self.pole = pole if pole is None or hasattr(pole, "shape") else np.asarray(pole, dtype=float)
        if pole is not None and len(self.pole.shape) != 1:
            raise ValueError(f"pole must have shape (d,), got {tuple(self.pole.shape)}")

    def param_shape(self, d: int) -> tuple:
        """``(d, 2)``, or ``(d,)`` with a fixed pole."""
        if self.pole is None:
            return (int(d), 2)
        if tuple(self.pole.shape) != (d,):
            raise ValueError(f"the pole has shape {tuple(self.pole.shape)}, the points have dimension {d}")
        return (int(d),)

    def default_sampler(self):
        """Uniform frames, or uniform directions with a fixed pole."""
        return StiefelIID(2) if self.pole is None else SphereIID()

    def _project(self, nx, X, theta):
        Xt = nx.matrix_transpose(X)
        if self.pole is None:
            v, s = theta[..., 0], theta[..., 1]
        else:
            s = nx.asarray(self.pole, like=X)
            s = nx.astype(s, nx.dtype(X))
            s = _unit_rows(nx, s)[None, :]
            v = _unit_rows(nx, theta - nx.matmul(theta, nx.matrix_transpose(s)) * s)
        height, along = nx.matmul(s, Xt), nx.matmul(v, Xt)
        eps = 4.0 * nx.finfo_eps(X)
        if self.pole is None:
            side2, tiny = nx.sum(X * X)[..., None, :] - height * height, eps
        else:
            part = X - nx.matrix_transpose(height) * s
            side2, tiny = nx.sum(part * part)[..., None, :], eps ** 2
            along = nx.matmul(v, nx.matrix_transpose(part))
        near_axis = side2 <= tiny
        side = nx.where(near_axis, 1.0, side2) ** 0.5
        angle = nx.atan2(side, -height) / math.pi
        on_axis = nx.where(height > 0.0, 1.0 + 0.0 * along, along / math.pi)
        ratio = along / side
        ratio = nx.where(ratio > 1.0, 1.0, nx.where(ratio < -1.0, -1.0, ratio))
        return nx.where(near_axis, on_axis, angle * ratio)

    def __repr__(self):
        return "Stereographic()" if self.pole is None else "Stereographic(pole=...)"
