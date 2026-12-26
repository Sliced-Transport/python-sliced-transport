# SPDX-License-Identifier: MIT
r"""Sliced optimal transport from streams: the points arrive in batches and are not stored.

:class:`SlicedStream` projects each batch and updates one quantile summary per projection
(:mod:`~sliced_transport.quantile_estimators`). :func:`stream_sliced_cost` then solves the 1D problems between the
summaries of two streams, or between a stream and an ordinary point cloud. With the default estimator
(:class:`~sliced_transport.quantile_estimators.KLL`) this is Stream-SW (K. Nguyen, "Streaming Sliced Optimal
Transport", ICML 2026, arXiv:2505.06835).
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from ._options import all_or_nothing, positive_int, takes_options_of
from .backends import get_backend
from .backends._numpy import host_generator
from .costs import _root
from .lifted import as_lifted
from .metric import (
    _as_sampler,
    _center,
    _check_exponent,
    _draw,
    _lifted_values,
    _project,
    _quantile_solver,
    _reduced,
    _resolve_solver,
    _solve,
    _use_split,
    _weigh_split,
)
from .plan import SlicedPlan
from .projections import Linear
from .quantile_estimators import KLL
from .reducers import as_reducer
from .solvers import quantile
from .solvers._common import _as_float, _cast_like, _check_line, _check_object, _check_rows, _unit_weights
from .solvers.line import _support_weights

Array = Any

__all__ = ["SlicedStream", "stream_sliced_cost", "stream_sliced_plan", "stream_sliced_wasserstein"]


class SlicedStream:
    """Summary of a stream of points of R^d: one quantile summary per projection, of bounded size.

    Two streams can be compared when they share their projections: create the second one with :meth:`twin`.

    Parameters
    ----------
    d : int
        Dimension of the points.
    estimator : quantile estimator, optional
        :class:`~sliced_transport.quantile_estimators.KLL` (default, ``KLL(200)``),
        :class:`~sliced_transport.quantile_estimators.Reservoir`,
        :class:`~sliced_transport.quantile_estimators.StoreAll`, or any object with ``start(n_streams, rng)``.
    n_projections, projection, theta, sampler, rng
        The projections, fixed when the stream is created; as in :func:`~sliced_transport.sliced_cost`. An int ``rng``
        also seeds the estimator.
    like : array, optional
        Array whose library, precision and device are used (default: those of ``theta`` if given, otherwise numpy,
        float64).

    Attributes
    ----------
    theta : array (L, ...)
        The projection parameters.
    n : int
        Number of points seen.

    Notes
    -----
    Batches are not differentiated. The state lives on the host, so ``update`` cannot run inside jax transformations.

    References
    ----------
    K. Nguyen. Streaming sliced optimal transport. ICML 2026, arXiv:2505.06835.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> rng = np.random.default_rng(0)
    >>> mu = st.SlicedStream(3, n_projections=50, rng=0)
    >>> nu = mu.twin()
    >>> for _ in range(10):
    ...     _ = mu.update(rng.normal(size=(1000, 3)))
    ...     _ = nu.update(rng.normal(size=(1000, 3)) + 1.0)
    >>> value = st.stream_sliced_wasserstein(mu, nu)       # close to 1
    """

    def __init__(self, d: int, estimator=None, *, n_projections: int = 100, projection=None, theta=None, sampler=None,
                 rng=None, like=None):
        if getattr(d, "shape", ()):
            raise TypeError("d must be the dimension of the points, an integer; add the points with update(X)")
        self.d = positive_int(d, "d")
        self.estimator = KLL() if estimator is None else _check_object(estimator, "estimator", "st.KLL()")
        if not hasattr(self.estimator, "start"):
            raise TypeError("the estimator of a stream must have start(n_streams, rng), like st.KLL(); "
                            f"got {estimator!r}")
        self.projection = Linear() if projection is None else _check_object(projection, "projection", "st.Linear()")
        self._sampler = None
        if theta is None:
            self._sampler = _as_sampler(sampler, self.projection)
            like = _as_float(get_backend(like), np.zeros((1, self.d)) if like is None else like)
            theta = _draw(self._sampler, n_projections, self.d, rng, like)
        else:
            nx = get_backend(theta, like)
            theta = _as_float(nx, theta, like=like)
            if like is not None and nx.is_floating(like):
                theta = nx.astype(theta, nx.dtype(like))
            if theta.shape[0] == 0:
                raise ValueError("theta has no projection: L must be at least 1")
            if len(theta.shape) < 2 or tuple(theta.shape[1:2]) != tuple(self.projection.param_shape(self.d)[:1]):
                raise ValueError(f"theta must have shape (L, ...) with rows of shape "
                                 f"{self.projection.param_shape(self.d)}, got {tuple(theta.shape)}")
        if type(self.projection) is Linear and len(theta.shape) != 2:
            raise ValueError(f"a stream needs one direction per projection, (L, d), got shape {tuple(theta.shape)}; "
                             "pass the columns of the frames as separate directions")
        nx = get_backend(theta)
        self.theta = nx.concat([nx.stop_gradient(theta)])
        self._rng = host_generator(nx, rng)
        self._start()

    def _start(self):
        self.n, self._mean, self._rest = 0, None, 0.0
        self.summary = self.estimator.start(self.theta.shape[0], self._rng)

    def twin(self) -> SlicedStream:
        """Empty stream with the same projections and estimator.

        The seed of the twin is drawn from this stream's random numbers, so making twins changes the random rounding of
        its later updates (not its projections).
        """
        out = copy.copy(self)
        out._rng = np.random.default_rng(self._rng.integers(2**63))
        out._start()
        return out

    @all_or_nothing
    def update(self, X: Array) -> SlicedStream:
        """Add a batch of points (n, d), or one point (d,); returns the stream."""
        nx = _stream_backend(self.theta, X)
        X = _cast_like(nx, X, self.theta)
        X = nx.stop_gradient(X[None, :] if tuple(X.shape) == (self.d,) else X)
        _check_rows(nx, X, self.d, "the batch")
        if X.shape[0]:
            if hasattr(self.projection, "check_points"):
                self.projection.check_points(nx, X, "the batch")
            self.summary.update(_project(self.projection, X, self.theta))
            self._add_mean(sum(_center(nx, X, None)[1]), X.shape[0])
        return self

    def _add_mean(self, mean, n):
        self.n += int(n)
        if self._mean is None:
            self._mean = mean
        else:
            self._mean, self._rest = _add(self._mean, self._rest, (mean - self._mean) * (n / self.n))

    @property
    def mean(self):
        """Exact mean (1, d) of the points seen, or None before the first one."""
        return None if self._mean is None else get_backend(self._mean).concat([self._mean])

    @all_or_nothing
    def merge(self, other: SlicedStream) -> SlicedStream:
        """Add to this stream the points of another one with the same projections, e.g. of a worker; returns it."""
        _same_slices(self, other)
        if other.n:
            self.summary.merge(other.summary)
            self._add_mean(other.mean, other.n)
        return self

    def distribution(self):
        """Atoms (L, K) and weights (L, K), or None if uniform, of the estimated projected measures."""
        atoms, w = self.summary.distribution()
        return get_backend(atoms).concat([atoms]), w

    def quantile(self, t: Array) -> Array:
        """Estimated quantiles (L, k) of the projections at the levels t (k,)."""
        atoms, w = self.distribution()
        nx = get_backend(atoms)
        t = nx.asarray(t, like=atoms)
        if len(t.shape) != 1:
            raise ValueError(f"t must be an array of levels (k,), got shape {tuple(t.shape)}")
        return quantile(atoms, nx.broadcast_to(t, (atoms.shape[0], t.shape[0])), w)

    @property
    def size(self) -> int:
        """Number of atoms kept per projection."""
        return 0 if self.n == 0 else int(self.distribution()[0].shape[1])

    def __repr__(self):
        return f"SlicedStream(d={self.d}, n={self.n}, L={self.theta.shape[0]}, estimator={self.estimator!r})"


def _add(total, rest, step):
    """``total + step`` with the rounding error carried in ``rest`` (Kahan), and the new rest."""
    step = step + rest
    new = total + step
    return new, step - (new - total)


def _stream_backend(theta, *arrays):
    """Backend of a stream with projections ``theta``; the point clouds must not need another one."""
    nx = get_backend(theta, *arrays)
    if nx is not get_backend(theta):
        raise TypeError(f"the stream holds {get_backend(theta).name} arrays, the points are {nx.name} arrays: "
                        "create the stream with like=X")
    return nx


def _same_settings(p, q):
    """Whether two projections (or two of their settings) are equal: same type and same attributes, arrays included."""
    if p is q:
        return True
    if isinstance(p, (list, tuple)):
        return type(p) is type(q) and len(p) == len(q) and all(map(_same_settings, p, q))
    if isinstance(p, dict):
        return type(p) is type(q) and p.keys() == q.keys() and all(_same_settings(v, q[k]) for k, v in p.items())
    if hasattr(p, "shape") and hasattr(q, "shape") and hasattr(p, "dtype"):
        return np.array_equal(get_backend(p).to_numpy(p), get_backend(q).to_numpy(q))
    if type(p) is not type(q):
        return False
    if hasattr(p, "__dict__") and not hasattr(p, "__code__") and type(p).__eq__ is object.__eq__:
        return _same_settings(vars(p), vars(q))
    return bool(p == q)


def _same_slices(s, t):
    if s.theta is t.theta and s.projection is t.projection:
        return
    nx = get_backend(s.theta)
    a, b = nx.to_numpy(s.theta), get_backend(t.theta).to_numpy(t.theta)
    low = min(a.dtype, b.dtype)
    same = a.shape == b.shape and np.array_equal(a.astype(low), b.astype(low))
    if not same or not _same_settings(s.projection, t.projection):
        raise ValueError("the projections are different: create the second stream with twin(), or the second sketch "
                         "with theta=sketch.theta")


def _streams(mu, nu, alternative):
    """The streams among mu and nu: at least one, with the same projections."""
    streams = [z for z in (mu, nu) if isinstance(z, SlicedStream)]
    if not streams:
        raise ValueError(f"mu or nu must be a SlicedStream; for two point clouds, use {alternative}, and for "
                         "CDFStream, cdf_sliced_wasserstein")
    if len(streams) == 2:
        _same_slices(*streams)
    return streams


def _side(nx, z, w, stream, name):
    """Coordinates (L, K), weights (L, K) or None, and mean (1, d) of a stream or a point cloud."""
    if isinstance(z, SlicedStream):
        if w is not None:
            raise ValueError(f"{name} is a weight vector of a point cloud, not of a stream")
        return (*z.distribution(), z.mean)
    theta = stream.theta
    z = _cast_like(nx, z, theta)
    _check_rows(nx, z, stream.d, "the point cloud")
    u = _project(stream.projection, z, theta)
    if w is None:
        return u, None, sum(_center(nx, z, None)[1])
    w = _unit_weights(nx, w, z[:, 0], name)
    return u, nx.broadcast_to(w, tuple(u.shape)), nx.matmul(w[None, :], z)


def stream_sliced_cost(mu, nu, a: Array | None = None, b: Array | None = None, *, cost=2.0, solver=None,
                       reduce="mean", split_mean="auto", quantile=None) -> Array:
    """Sliced cost between two streams, or between a stream and a point cloud.

    Parameters
    ----------
    mu, nu : SlicedStream or array (n, d)
        At least one stream; two streams must share their projections (:meth:`SlicedStream.twin`).
    a, b : arrays (n,), optional
        Weights of a point cloud (normalized to 1; uniform if None).
    cost, solver, reduce
        As in :func:`~sliced_transport.sliced_cost`.
    split_mean : bool, "auto" or "estimated"
        For p = 2 and linear projections, use the exact means of the streams, which are tracked in O(d) memory,
        instead of the means of the summaries. Same rule as in :func:`~sliced_transport.sliced_cost`.
    quantile : quantile estimator of point clouds, optional
        Applied to the summaries and the point cloud, as in :func:`~sliced_transport.sliced_cost`.

    Returns
    -------
    array ()
        Differentiable in the point cloud and its weights, not in the streams.

    References
    ----------
    K. Nguyen. Streaming sliced optimal transport. ICML 2026, arXiv:2505.06835.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X = np.random.default_rng(0).normal(size=(1000, 3))
    >>> mu = st.SlicedStream(3, rng=0).update(X)
    >>> round(float(st.stream_sliced_cost(mu, X + 1)), 2)               # a stream and a point cloud
    1.0
    """
    streams = _streams(mu, nu, "sliced_wasserstein (or sliced_cost, without the root)")
    s = streams[0]
    nx = _stream_backend(s.theta, *(z for z in (mu, nu) if not isinstance(z, SlicedStream)))
    U, wu, mean_u = _side(nx, mu, a, s, "a")
    V, wv, mean_v = _side(nx, nu, b, s, "b")
    reducer, solver = as_reducer(reduce), _quantile_solver(s.projection, cost, solver, quantile)
    given = [z.theta for z in streams if z._sampler is None]
    split = _use_split(split_mean, projection=s.projection, theta=given[0] if given else None, sampler=s._sampler,
                       cost=cost, solver=solver, reducer=reducer)
    if split:
        U, V = (z - (nx.mean(z) if w is None else nx.sum(w * z))[:, None] for z, w in ((U, wu), (V, wv)))
    costs = _solve(_resolve_solver(s.projection, cost, solver), U, V, wu, wv).cost
    if split:
        z = mean_u - mean_v
        shift = nx.sum(z * z) / s.d
        costs = costs + shift
        costs = _weigh_split(nx, costs, z, s.theta, shift) if isinstance(split_mean, str) else costs
    return _reduced(reducer, costs)


def _support(nx, stream, z, w, S, names):
    """Points (n, d) of one side of a plan, their projections (L, n) and weights (L, n) or None."""
    if not isinstance(z, SlicedStream):
        if S is not None:
            raise ValueError(f"{names} is the support of a stream; a point cloud is its own support")
        u, w, _ = _side(nx, z, w, stream, "the weights")
        return _cast_like(nx, z, stream.theta), u, w
    if w is not None:
        raise ValueError("a weight vector belongs to a point cloud, not to a stream")
    if S is None:
        raise ValueError(f"give {names}, the points where the plan of the stream is evaluated")
    u, _, _ = _side(nx, S, None, stream, names)
    return _cast_like(nx, S, stream.theta), u, _support_weights(nx, u, None, *z.distribution())


def stream_sliced_plan(mu, nu, X: Array | None = None, Y: Array | None = None, a: Array | None = None,
                       b: Array | None = None, *, cost=2.0, reduce="mean", ground_cost=None) -> SlicedPlan:
    """Sliced plan between two streams, or between a stream and a point cloud, evaluated at given points.

    A stream does not store its points, so its plan is evaluated at a support: any points of its distribution, such as
    the last batch. On each projection, the estimated distribution function of the stream gives a weight to every
    point of the support, and the points of the two sides are coupled by their levels.

    Parameters
    ----------
    mu, nu : SlicedStream or array (n, d)
        As in :func:`stream_sliced_cost`.
    X, Y : arrays (n, d) and (m, d)
        Supports of mu and nu. Required for a stream, None for a point cloud.
    a, b : arrays, optional
        Weights of a point cloud.
    cost, reduce, ground_cost
        As in :func:`~sliced_transport.sliced_plan`. Without ``ground_cost``, the projections are weighted by the costs
        between the streams.

    Returns
    -------
    SlicedPlan
        Between X (or mu) and Y (or nu). Its marginals are the weights given by the estimated distribution functions,
        averaged over the projections. They are not uniform on a support. The marginal of a point cloud is exact.

    References
    ----------
    K. Nguyen. Streaming sliced optimal transport. ICML 2026, arXiv:2505.06835.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> rng = np.random.default_rng(0)
    >>> mu = st.SlicedStream(3, n_projections=50, rng=0)
    >>> nu = mu.twin()
    >>> for _ in range(20):
    ...     _ = mu.update(rng.normal(size=(1000, 3)))
    ...     _ = nu.update(rng.normal(size=(1000, 3)) + 1.0)
    >>> X, Y = rng.normal(size=(200, 3)), rng.normal(size=(300, 3)) + 1.0
    >>> st.stream_sliced_plan(mu, nu, X, Y).to_dense().shape
    (200, 300)
    """
    s = _streams(mu, nu, "sliced_plan")[0]
    _check_line(s.projection, "stream_sliced_plan needs")
    nx = _stream_backend(s.theta, *(z for z in (mu, nu, X, Y) if z is not None and not isinstance(z, SlicedStream)))
    reducer, solver = as_reducer(reduce), _resolve_solver(s.projection, cost, None)
    X, U, wu = _support(nx, s, mu, a, X, "X")
    Y, V, wv = _support(nx, s, nu, b, Y, "Y")
    plan = solver.solve(U, V, wu, wv, return_plan=True).plan
    if ground_cost is None:
        (x, wx), (y, wy) = (z.distribution() if isinstance(z, SlicedStream) else (u, w)
                              for z, u, w in ((mu, U, wu), (nu, V, wv)))
        costs = nx.stop_gradient(solver.solve(x, y, wx, wy).cost)
    else:
        costs = _lifted_values(nx, as_lifted(ground_cost, cost), solver, nx.stop_gradient(X), nx.stop_gradient(Y),
                               None, None, plan)
    weights = reducer.weights(costs)
    w = nx.stop_gradient(plan.w * weights[..., None])
    return SlicedPlan(plan.i.reshape(-1), plan.j.reshape(-1), w.reshape(-1), plan.n, plan.m, theta=nx.concat([s.theta]),
                      slice_weights=weights, costs=costs)


@takes_options_of(stream_sliced_cost, "cost")
def stream_sliced_wasserstein(mu, nu, a: Array | None = None, b: Array | None = None, *, p: float = 2, **kw) -> Array:
    """Streaming sliced p-Wasserstein distance (Stream-SW): :func:`stream_sliced_cost` with ``cost=p``, p-th root.

    Returns
    -------
    array ()
        The distance, with the root ``1/p``.

    References
    ----------
    K. Nguyen. Streaming sliced optimal transport. ICML 2026, arXiv:2505.06835.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X = np.random.default_rng(0).normal(size=(1000, 2))
    >>> mu = st.SlicedStream(2, rng=0).update(X)
    >>> nu = mu.twin().update(X + 2)                                     # the same projections
    >>> round(float(st.stream_sliced_wasserstein(mu, nu)), 2)
    2.0
    """
    if "cost" in kw:
        raise TypeError("stream_sliced_wasserstein takes no cost; use p, or stream_sliced_cost")
    _check_exponent(p, kw.get("solver"))
    out = stream_sliced_cost(mu, nu, a, b, cost=p, **kw)
    return _root(out, p)
