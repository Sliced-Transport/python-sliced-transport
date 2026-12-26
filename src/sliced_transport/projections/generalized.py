# SPDX-License-Identifier: MIT
"""Nonlinear projections of vectors and the hybrid projection of points with several components."""

from __future__ import annotations

import math

import numpy as np

from .._matrix import _unit
from ..backends import get_backend
from ..costs import _root
from ..samplers import SphereIID
from ..solvers._common import _check_factors, _factors
from .base import _LineProjection


class Circular(_LineProjection):
    r"""Circular projection :math:`\|x - r\theta\|_2` of vectors, for unit directions theta (L, d) and a radius r > 0.

    The level sets are spheres centered at :math:`r\theta` instead of hyperplanes. With it, ``sliced_wasserstein``
    is the generalized sliced Wasserstein distance with the circular defining function. As r grows,
    ``r - |x - r theta|`` tends to the linear projection. The gradient at ``x = r theta`` is set to 0.

    Parameters
    ----------
    r : float
        Radius; choose it on the scale of the data.

    References
    ----------
    S. Kolouri, K. Nadjahi, U. Simsekli, R. Badeau, G. K. Rohde. Generalized sliced Wasserstein distances.
    NeurIPS 2019, arXiv:1902.00434.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X = np.array([[1.0, 2.0], [4.0, 4.0]])
    >>> P = st.projections.Circular(r=1.0)
    >>> P(X, np.array([[1.0, 0.0]])).round(3).tolist()  # the distances to the point (1, 0)
    [[2.0, 5.0]]
    """

    def __init__(self, r: float = 1.0):
        if not 0 < r < math.inf:
            raise ValueError(f"r must be > 0 and finite, got {r}")
        self.r = float(r)

    def param_shape(self, d: int) -> tuple:
        """``(d,)``."""
        return (int(d),)

    def default_sampler(self):
        """:class:`~sliced_transport.SphereIID`."""
        return SphereIID()

    def _project(self, nx, X, theta):
        r = self.r
        cross = nx.matmul(theta, nx.matrix_transpose(X))
        sq = nx.sum(X * X)[..., None, :] - 2.0 * r * cross + r * r * nx.sum(theta * theta)[:, None]
        return _root(sq, 2)

    def __repr__(self):
        return f"Circular(r={self.r:g})"


class HierarchicalHybrid(_LineProjection):
    r"""Points made of several components: :math:`\sum_k \psi_k P_k(x_k; \theta_k)` with a unit vector :math:`\psi`.

    Each component is first projected by the projection of its own domain; the K coordinates are then merged into
    one by a linear projection. With it, ``sliced_wasserstein`` is the hierarchical hybrid sliced Wasserstein
    distance (H2SW) between joint distributions on different domains. With Busemann projections and a psi
    without negative entries, it is the projection of a product of Hadamard manifolds. The parameters are stored
    flat, as ``[psi, theta_1, ..., theta_K]``. By default, psi is uniform on the sphere and each theta_k comes from
    the default sampler of its factor. The matching ground cost is :class:`~sliced_transport.lifted.HybridDistance`.

    Parameters
    ----------
    factors : list of (projection, D)
        Projections onto the line and the dimensions of their points; a point is the concatenation of its
        components. Any projection of the library with ``topology = "line"`` can be a factor, e.g. ``Linear()``
        for positions and ``Circular()`` for unit normals.

    References
    ----------
    K. Nguyen, N. Ho. Hierarchical hybrid sliced Wasserstein: a scalable metric for heterogeneous joint
    distributions. NeurIPS 2024, arXiv:2404.15378.

    C. Bonet, L. Drumetz, N. Courty. Sliced-Wasserstein distances and flows on Cartan-Hadamard manifolds.
    JMLR 26(32):1-76, 2025, arXiv:2403.06560 (Proposition 16).

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> positions, normals = np.random.default_rng(0).normal(size=(2, 40, 3))
    >>> X = np.hstack([positions, normals / np.linalg.norm(normals, axis=1, keepdims=True)])
    >>> P = st.projections.HierarchicalHybrid([(st.Linear(), 3), (st.projections.Circular(), 3)])
    >>> round(float(st.sliced_wasserstein(X[:25], X[25:], projection=P, rng=0)), 3)
    0.313
    """

    def __init__(self, factors) -> None:
        self.factors = _factors(factors, "projection")
        if any(getattr(p, "topology", None) == "circle" for p, _ in self.factors):
            raise ValueError("a component on the sphere needs a projection onto the line, such as Circular() or "
                             "Stereographic(): SphereToCircle projects onto a circle")
        if not self.factors or any(getattr(p, "topology", None) != "line" for p, _ in self.factors):
            raise ValueError("factors must be a nonempty list of (projection onto the line, dimension)")

    def _sizes(self):
        return [int(np.prod(p.param_shape(D))) for p, D in self.factors]

    def param_shape(self, D: int) -> tuple:
        """``(k + sum of the factors' parameter sizes,)``."""
        if D != sum(dim for _, dim in self.factors):
            raise ValueError(f"points must have dimension {sum(dim for _, dim in self.factors)}, got {D}")
        return (len(self.factors) + sum(self._sizes()),)

    def check_points(self, nx, X, name):
        """The checks of the components."""
        _check_factors(self.factors, nx, X, name)

    def draw(self, L, D, *, rng, like):
        """psi uniform on the sphere, the factors' parameters from their default samplers."""
        nx = get_backend(like)
        next_rng = nx.rng_stream(rng)
        parts = [_unit(nx, nx.rng_normal(next_rng(), (L, len(self.factors)), like))]
        for p, dim in self.factors:
            parts.append(p.default_sampler().sample(L, dim, rng=next_rng(), like=like).reshape(L, -1))
        return nx.concat(parts)

    def _project(self, nx, X, theta):
        out, col, row = 0.0, len(self.factors), 0
        for i, ((p, D), size) in enumerate(zip(self.factors, self._sizes())):
            th = theta[:, col:col + size].reshape((-1,) + tuple(p.param_shape(D)))
            out = out + theta[:, i:i + 1] * p(X[..., row:row + D], th)
            col, row = col + size, row + D
        return out

    def __repr__(self):
        return f"HierarchicalHybrid({self.factors!r})"
