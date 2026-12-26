# SPDX-License-Identifier: MIT
"""Protocols of the sliced pipeline, for user extensions.

A sliced cost is assembled from interchangeable pieces; any object with the
methods below can be passed in place of the built-in ones:

- :class:`Sampler` (``sampler=``): draws theta;
- :class:`Projection` (``projection=``): maps points to 1D coordinates;
- :class:`Solver` (``solver=``): solves the L 1D problems;
- :class:`Reducer` (``reduce=``): combines the per-projection costs;
- :class:`LiftedCost` (``ground_cost=``): ground cost of the projection plans in the
  original space;
- :class:`GapFunctional` (``cost=``): a value of each 1D problem other than a
  transport cost, computed from its monotone coupling (line only);
- :class:`QuantileRule` (``quantile=`` of the sliced functions): estimate of the quantile function of a point cloud;
- :class:`QuantileEstimator` (``estimator=`` of
  :class:`~sliced_transport.SlicedStream`): summary of the quantiles of a
  stream, with its state :class:`QuantileSketch`;
- :class:`SliceConstraint` (``constraint=`` of
  :func:`~sliced_transport.optimize_slices`): feasible set of an optimized
  slicing matrix.

A piece may also define optional methods and attributes, such as
``as_points(X, Y)`` of a projection, which returns ``(projection, X, Y)`` with
its data (e.g. images) as points (n, d), or ``indexed(nx, X, Y, i, j)`` of a
ground cost, the costs of the pairs ``(X[i], Y[j])``. The page "Write your own
piece" of the user guide lists all of them.

Write them with the backend ops of :func:`sliced_transport.backends.get_backend`
so they run on numpy, torch and jax. The protocols are ``runtime_checkable``
(``isinstance`` checks that the methods exist, not their signatures).
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from .lifted import LiftedCost
from .projections.base import Projection
from .reducers import Reducer
from .samplers.base import Sampler

Array = Any

__all__ = ["GapFunctional", "LiftedCost", "Projection", "QuantileEstimator", "QuantileRule", "QuantileSketch",
           "Reducer",            "Sampler", "SliceConstraint", "Solver"]


@runtime_checkable
class Solver(Protocol):
    """Batched 1D optimal transport, as :class:`~sliced_transport.LineSolver` / :class:`~sliced_transport.CircleSolver`.

    ``topology`` ("line" or "circle") is the 1D space it solves on
    and must match the projection's: the sliced functions reject a mismatch.
    A solver that reads the values of the arrays, for example with NumPy, sets
    ``needs_values = True``: ``chunk_size`` then works in JAX outside ``jax.jit``.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> solver = st.LineSolver(cost=1)
    >>> isinstance(solver, st.Solver), solver.topology
    (True, 'line')
    >>> float(solver.solve(np.array([0.0, 1.0]), np.array([2.0, 5.0])).cost)  # (2 + 4) / 2
    3.0
    """

    topology: str

    def solve(self, u: Array, v: Array, a: Array | None = None, b: Array | None = None, *,
              return_plan: bool = False):
        """Solve the problems between u (..., n) and v (..., m) with weights (..., n), (..., m) or None.

        Returns an object with ``cost`` (...,) and, with ``return_plan``, a
        ``plan`` with COO fields ``i``, ``j``, ``w`` of shape (..., K)
        (:class:`~sliced_transport.Plan1D`), as
        :class:`~sliced_transport.Solve1DResult`. The plan is needed by lifted
        costs and sliced plans.
        """
        ...


@runtime_checkable
class GapFunctional(Protocol):
    """Value of a 1D problem on the line as a functional of its monotone coupling, as :class:`~sliced_transport.Orlicz`.

    Passed as ``cost`` to :func:`~sliced_transport.solve_line`,
    :class:`~sliced_transport.LineSolver` and the sliced functions. A convex
    cost h gives ``sum_k w_k h(g_k)`` over the entries (mass ``w_k``, gap
    ``g_k = u - v``) of the coupling; a gap functional replaces that sum.
    """

    def reduce_gaps(self, nx, parts: list) -> Array:
        """Value (...,) of each 1D problem of the batch.

        ``parts`` is a list of ``(mass, gap)`` pairs that together list the
        entries of the coupling: ``gap`` (..., k) holds the differences of the
        matched quantiles and ``mass`` their masses, of shape (..., k), (k,)
        (shared by the batch) or None for uniform masses ``1 / k``. Entries of
        zero mass are padding. Write the result with the ops of the backend
        ``nx`` over the last axis; gradients flow through ``gap`` to the points
        and through ``mass`` to the weights.
        """
        ...


@runtime_checkable
class SliceConstraint(Protocol):
    """Feasible set of a slicing matrix, as ``Sphere`` and ``SpectralBall`` of :mod:`sliced_transport.optimal`."""

    def project(self, A):
        """Euclidean projection of the numpy array ``A`` (L, d) onto the set, as a numpy array (L, d)."""
        ...


@runtime_checkable
class QuantileSketch(Protocol):
    """Summary of ``n_streams`` parallel streams of numbers (see :mod:`~sliced_transport.quantile_estimators`)."""

    def update(self, u: Array) -> None:
        """Add a batch of coordinates (n_streams, n)."""
        ...

    def merge(self, other) -> None:
        """Add the points summarized by another summary of the same kind."""
        ...

    def distribution(self):
        """Atoms (n_streams, K) and weights (n_streams, K) summing to 1, or None for uniform weights."""
        ...


@runtime_checkable
class QuantileRule(Protocol):
    """Quantile estimator of point clouds, for ``quantile=`` in the sliced functions."""

    def distribution(self, u: Array, a: Array | None = None):
        """Atoms (..., K) and weights (..., K) of the same mass (None: uniform) from points and weights (..., n).

        If the atoms are the points in the same order, set the attribute ``keeps_points = True``: plans then use their
        weights. Otherwise the weights of the points in a plan come from the estimated distribution function.
        If it reads the values of the arrays, set ``needs_values = True``, as for :class:`Solver`.
        """
        ...


@runtime_checkable
class QuantileEstimator(Protocol):
    """Configuration of a quantile estimator; ``start`` returns an empty :class:`QuantileSketch`."""

    def start(self, n_streams: int, rng=None) -> QuantileSketch:
        """Empty summary; ``rng`` is a numpy Generator or a seed."""
        ...
