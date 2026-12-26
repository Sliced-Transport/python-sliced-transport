# SPDX-License-Identifier: MIT
"""Linear projection on directions theta: <theta_l, x_i>."""

from __future__ import annotations

from ..backends import get_backend
from ..samplers import SphereIID
from .base import check_shapes


class Linear:
    """x -> <theta, x> on the line, for directions theta (L, d) or k-frames theta (L, d, k).

    Directions give coordinates (..., L, n) = theta @ X^T for X (..., n, d). A batch of frames
    theta (L, d, k) (e.g. from :class:`~sliced_transport.StiefelIID`) is read as the L * k directions
    ``theta[l, :, j]``, in the order ``l * k + j``, giving L * k projections:
    coordinates, per-projection costs and projection weights then have L * k entries.

    References
    ----------
    J. Rabin, G. Peyré, J. Delon, M. Bernot. Wasserstein barycenter and its application to texture mixing.
    SSVM 2011.

    N. Bonneel, J. Rabin, G. Peyré, H. Pfister. Sliced and Radon Wasserstein barycenters of measures. JMIV
    51, 2015.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    >>> theta = np.array([[1.0, 0.0], [0.6, 0.8]])  # two directions
    >>> st.Linear()(X, theta).round(3).tolist()  # one row per direction
    [[1.0, 3.0, 5.0], [2.2, 5.0, 7.8]]
    """

    topology = "line"

    def param_shape(self, d: int) -> tuple:
        """``(d,)``: one direction (frames ``(d, k)`` are accepted too, see the class docstring)."""
        return (int(d),)

    def default_sampler(self):
        """:class:`~sliced_transport.SphereIID`."""
        return SphereIID()

    @staticmethod
    def directions(theta):
        """Directions (L, d) from theta (L, d), or (L * k, d) from frames (L, d, k)."""
        if len(theta.shape) != 3:
            return theta
        L, d, k = theta.shape
        return get_backend(theta).matrix_transpose(theta).reshape(L * k, d)

    def __call__(self, X, theta):
        """Coordinates of shape (..., L, n), or (..., L * k, n) for frames."""
        check_shapes(self, X, theta[..., 0] if len(theta.shape) == 3 else theta)
        nx = get_backend(X, theta)
        X, theta = (z if nx.is_floating(z) else nx.to_float(z) for z in (X, theta))
        return nx.matmul(self.directions(theta), nx.matrix_transpose(X))

    def __repr__(self):
        return "Linear()"
