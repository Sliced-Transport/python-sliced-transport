# SPDX-License-Identifier: MIT
"""I.i.d. uniform samplers on the sphere S^{d-1} and the Stiefel manifold V_{d,k}."""

from __future__ import annotations

from .._options import positive_int
from ..adaptive import as_auto
from ..backends import get_backend
from ..solvers._common import _unit_rows


def _check_sizes(n_projections, d):
    if as_auto(n_projections) is not None:
        raise TypeError("an automatic n_projections is not supported here: pass an int "
                        "(estimate_n_projections(X, Y).n_projections suggests one)")
    if n_projections is None or isinstance(n_projections, type):
        raise TypeError(f"n_projections must be an integer, got {n_projections!r}")
    if int(n_projections) != n_projections:
        raise ValueError(f"n_projections must be an integer, got {n_projections}")
    if int(n_projections) < 1 or int(d) < 1:
        raise ValueError(f"n_projections and d must be >= 1, got {n_projections}, {d}")
    return int(n_projections), int(d)


class SphereIID:
    """Uniform directions on S^{d-1} (normalized Gaussians); theta has shape (L, d).

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> theta = st.SphereIID().sample(100, 3, rng=0, like=np.zeros(1))
    >>> theta.shape, np.allclose(np.linalg.norm(theta, axis=1), 1)
    ((100, 3), True)
    """

    iid = True
    uniform = True

    def param_shape(self, d: int) -> tuple:
        return (int(d),)

    def sample(self, n_projections, d, *, rng=None, like):
        L, d = _check_sizes(n_projections, d)
        nx = get_backend(like)
        return _unit_rows(nx, nx.rng_normal(rng, (L, d), like))

    def __repr__(self):
        return "SphereIID()"


def _two_frame(nx, g):
    """The Q factor (diag(R) > 0) of (L, d, 2) matrices by Gram-Schmidt: much faster than a batched QR on a GPU."""
    u, v = _unit_rows(nx, g[..., 0]), _unit_rows(nx, g[..., 1])
    for _ in range(2):
        v = _unit_rows(nx, v - nx.sum(u * v)[..., None] * u)
    return nx.concat([u[..., None], v[..., None]])


class StiefelIID:
    """Uniform (Haar) orthonormal k-frames in R^d; theta has shape (L, d, k).

    QR of a Gaussian (L, d, k) matrix with the signs of diag(R) normalized to
    be positive.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> U = st.StiefelIID(k=3).sample(10, 5, rng=0, like=np.zeros(1))
    >>> U.shape, np.allclose(U.swapaxes(1, 2) @ U, np.eye(3))
    ((10, 5, 3), True)
    """

    iid = True

    def __init__(self, k: int = 2):
        self.k = positive_int(k, "k")

    def param_shape(self, d: int) -> tuple:
        return (int(d), self.k)

    def sample(self, n_projections, d, *, rng=None, like):
        L, d = _check_sizes(n_projections, d)
        if self.k > d:
            raise ValueError(f"cannot draw {self.k} orthonormal vectors in dimension {d}")
        nx = get_backend(like)
        g = nx.rng_normal(rng, (L, d, self.k), like)
        return _two_frame(nx, g) if self.k == 2 else nx.qr(g)

    def __repr__(self):
        return f"StiefelIID(k={self.k})"
