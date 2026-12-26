# SPDX-License-Identifier: MIT
"""Projection protocol.

A projection maps points X (..., n, d) and L parameters theta
(L, *param_shape(d)) to 1D coordinates of shape (..., L, n) (projections before
points: each row is the input of one 1D problem). Leading axes of X are batch
axes (several point clouds share the same theta); a projection applies to
each point independently. ``topology`` names the 1D space ("line" or
"circle"), as the solvers' ``topology``, and selects the default 1D solver;
``default_sampler()`` draws theta.

Projections are written with backend ops and array operators, so they are
differentiable in X and theta (gradients w.r.t. theta enable learned or
max-sliced directions).
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from ..backends import get_backend
from ..samplers.base import ProjectionSampler

Array = Any


@runtime_checkable
class Projection(Protocol):
    """Map points to 1D coordinates on a line or a circle, one row per projection.

    ``topology`` ("line" or "circle") is the 1D space of the coordinates; it
    selects :class:`~sliced_transport.LineSolver` or
    :class:`~sliced_transport.CircleSolver` by default.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> class Cubes(st.Linear):  # your own: the inner product of theta and x^3
    ...     def __call__(self, X, theta):
    ...         return super().__call__(X ** 3, theta)
    >>> Cubes()(np.array([[1.0, 2.0]]), np.array([[0.0, 1.0]])).tolist()
    [[8.0]]
    """

    topology: str

    def param_shape(self, d: int) -> tuple:
        """Shape of one projection parameter for data in dimension d."""
        ...

    def default_sampler(self):
        """Sampler of theta used when neither ``theta`` nor ``sampler`` is given."""
        ...

    def __call__(self, X: Array, theta: Array, /) -> Array:
        """Coordinates of shape (..., L, n) of the points X (..., n, d) for theta (L, ...)."""
        ...


def check_shapes(proj, X, theta):
    """Validate X (..., n, d) and theta (L, *param_shape(d)); returns d."""
    if len(X.shape) < 2:
        raise ValueError(f"X must have shape (..., n, d), got {tuple(X.shape)}")
    d = X.shape[-1]
    want = tuple(proj.param_shape(d))
    if tuple(theta.shape[1:]) != want or len(theta.shape) != 1 + len(want):
        one = ". For one projection, pass theta[None]" if tuple(theta.shape) == want else ""
        raise ValueError(f"theta must have shape (L, {', '.join(map(str, want))}), with L projections, for points of "
                         f"dimension {d}, got {tuple(theta.shape)}{one}")
    return d


class _LineProjection:
    """Base of the projections onto the line that draw their own parameters; subclasses define ``_project``."""

    topology = "line"

    def default_sampler(self):
        """:class:`~sliced_transport.samplers.ProjectionSampler`: the law of the projection's ``draw``."""
        return ProjectionSampler(self)

    def __call__(self, X, theta):
        """Coordinates (..., L, n) of the points X (..., n, D)."""
        check_shapes(self, X, theta)
        nx = get_backend(X, theta)
        return self._project(nx, *(z if nx.is_floating(z) else nx.to_float(z) for z in (X, theta)))

    def __repr__(self):
        return f"{type(self).__name__}()"
