# SPDX-License-Identifier: MIT
r"""Estimators of the quantile function, for data that arrive in batches and for point clouds.

**Data in batches.**

One-dimensional optimal transport only needs the quantile functions of the two measures. When the points of a
measure cannot be stored, the quantile function is estimated from a summary of bounded size, kept for every projection.
An estimator is a small configuration object with the method ``start(n_streams, rng)``, which returns an empty
summary (:class:`~sliced_transport.protocols.QuantileSketch`) of ``n_streams`` parallel streams, one per projection:

- ``update(u)`` adds a batch u (n_streams, n) of coordinates;
- ``merge(other)`` adds the points summarized by another summary;
- ``distribution()`` returns atoms (n_streams, K) and weights (n_streams, K) or None (uniform): the discrete
  measures whose quantile functions are the estimates.

The result of ``distribution`` is an ordinary weighted measure, so every 1D cost, plan and reducer of the library
applies to it. To add an estimator, write these methods with the backend ops; nothing else changes.

- :class:`KLL`: the sketch used by streaming sliced Wasserstein;
- :class:`Reservoir`: a uniform random sample of k points;
- :class:`StoreAll`: keeps everything (exact, unbounded memory).

**Point clouds.** By default the quantile function of a cloud is the empirical one, and the 1D problems are solved
exactly.
Another estimate is chosen with ``quantile=`` in the sliced functions, or with
:class:`~sliced_transport.LineSolver`. Such an estimator
(:class:`~sliced_transport.protocols.QuantileRule`) has one method, ``distribution(u, a)``. It turns the coordinates
u (..., n) and weights a (..., n) or None into atoms (..., K) and weights (..., K) or None.

- :class:`TrimmedQuantile`: without the lowest and highest levels;
- :class:`GridQuantile`: the empirical quantiles on a grid of levels;
- :class:`LinearQuantile`: linear interpolation between the points;
- :class:`KernelQuantile`: average of the empirical quantiles around each level;
- :class:`SplineQuantile`: monotone rational quadratic spline through the points;
- :class:`KMeansQuantile`: the best few weighted points.
"""

from __future__ import annotations

import math

import numpy as np

from ._options import positive_int
from .backends import get_backend
from .backends._numpy import _generator
from .solvers._common import _as_float, _cast_like, _cumulative_weights, _prepare_weights
from .solvers.kmeans import line_clusters
from .solvers.line import _equal_points, _share_among_equal, quantile

__all__ = ["GridQuantile", "KLL", "KMeansQuantile", "KernelQuantile", "LinearQuantile", "Reservoir",
           "SplineQuantile", "StoreAll", "TrimmedQuantile"]


class _Sketch:
    """Common part: checks of the batches and the number of points seen (``n``)."""

    def __init__(self, n_streams, rng):
        self.n_streams, self.n = int(n_streams), 0
        self.rng = _generator(rng)

    def __copy__(self):
        """A copy with its own lists; the arrays in them are never changed in place."""
        out = object.__new__(type(self))
        out.__dict__ = {k: [list(z) if isinstance(z, list) else z for z in v] if isinstance(v, list) else v
                        for k, v in vars(self).items()}
        return out

    def _batch(self, u):
        nx = get_backend(u)
        if len(u.shape) != 2 or u.shape[0] != self.n_streams:
            raise ValueError(f"expected coordinates ({self.n_streams}, n), got {tuple(u.shape)}")
        if not nx.is_concrete(u):
            raise ValueError("quantile estimators keep a state: they cannot run inside jax transformations")
        return nx, nx.stop_gradient(u)

    def _same(self, other):
        if type(other) is not type(self) or other.n_streams != self.n_streams:
            raise ValueError("only summaries of the same kind and number of streams can be merged")

    def _nonempty(self):
        if self.n == 0:
            raise ValueError("no points were added yet")


class StoreAll:
    """Keep all the points: exact quantiles, memory O(n). Useful as a reference.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.random.default_rng(0).normal(size=(2, 100, 3))
    >>> mu = st.SlicedStream(3, st.StoreAll(), rng=0).update(X[:60]).update(X[60:])
    >>> value = st.stream_sliced_wasserstein(mu, Y)
    >>> bool(np.isclose(value, st.sliced_wasserstein(X, Y, rng=0)))      # the same without a stream
    True
    """

    def start(self, n_streams, rng=None):
        """Empty summary of ``n_streams`` parallel streams."""
        return _StoreAllSketch(n_streams, rng)

    def __repr__(self):
        return "StoreAll()"


class _StoreAllSketch(_Sketch):
    def __init__(self, n_streams, rng):
        super().__init__(n_streams, rng)
        self.parts = []

    def update(self, u):
        nx, u = self._batch(u)
        if u.shape[1]:
            self.parts.append(nx.concat([u]))
            while len(self.parts) > 1 and self.parts[-2].shape[1] <= self.parts[-1].shape[1]:
                self.parts[-2:] = [nx.concat(self.parts[-2:])]
            self.n += u.shape[1]

    def merge(self, other):
        self._same(other)
        self.parts += other.parts
        self.n += other.n

    def distribution(self):
        self._nonempty()
        if len(self.parts) > 1:
            self.parts = [get_backend(self.parts[0]).concat(self.parts)]
        return self.parts[0], None


class Reservoir:
    """Uniform random sample of k points without replacement (reservoir sampling), the same points in every projection.

    Parameters
    ----------
    k : int
        Number of points kept.

    References
    ----------
    J. S. Vitter. Random sampling with a reservoir. ACM Transactions on Mathematical Software 11(1), 1985.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> mu = st.SlicedStream(2, st.Reservoir(k=50), rng=0)
    >>> for X in np.random.default_rng(0).normal(size=(10, 200, 2)):
    ...     _ = mu.update(X)
    >>> mu.n, mu.size                                                    # points seen, points kept
    (2000, 50)
    """

    def __init__(self, k: int = 600):
        self.k = positive_int(k, "k")

    def start(self, n_streams, rng=None):
        """Empty summary of ``n_streams`` parallel streams."""
        return _ReservoirSketch(n_streams, rng, self.k)

    def __repr__(self):
        return f"Reservoir(k={self.k})"


class _ReservoirSketch(_Sketch):
    def __init__(self, n_streams, rng, k):
        super().__init__(n_streams, rng)
        self.k, self.points = k, None

    def _pick(self, nx, x, idx):
        return nx.take(x, nx.asarray(np.asarray(idx)[None, :], like=x))

    def update(self, u):
        nx, u = self._batch(u)
        m = u.shape[1]
        free = min(self.k - min(self.n, self.k), m)
        if free:
            self.points = nx.concat([z for z in (self.points, u[:, :free]) if z is not None])
        if m > free:
            seen = self.n + free + np.arange(1, m - free + 1)
            slot = self.rng.integers(0, seen)
            hit = np.flatnonzero(slot < self.k)
            source = np.arange(self.k)
            source[slot[hit]] = self.k + hit
            if len(hit):
                self.points = self._pick(nx, nx.concat([self.points, u[:, free:]]), source)
        self.n += m

    def merge(self, other):
        self._same(other)
        if other.k != self.k:
            raise ValueError("cannot merge reservoirs of different sizes")
        if other.n == 0:
            return
        if self.n == 0:
            self.points, self.n = other.points, other.n
            return
        nx, total = get_backend(self.points), self.n + other.n
        size = min(self.k, total)
        if max(self.n, other.n) < 10 ** 9:
            mine = int(self.rng.hypergeometric(self.n, other.n, size))
        else:
            mine = 0
            for i, r in enumerate(self.rng.random(size)):
                mine += int(r * (total - i) < self.n - mine)
        a = self.rng.permutation(self.points.shape[1])[:mine]
        b = self.rng.permutation(other.points.shape[1])[:size - mine]
        both = nx.concat([self.points, other.points])
        self.points, self.n = self._pick(nx, both, np.r_[a, self.points.shape[1] + b]), total

    def distribution(self):
        self._nonempty()
        return self.points, None


class KLL:
    """KLL quantile sketch, the estimator of streaming sliced Wasserstein.

    A hierarchy of compactors: when the sketch is full, a level is sorted and every other point, starting at a random
    offset, moves to the next level with twice the weight. The memory is O(k + log(n / k)) points per projection, about
    ``3 k``, and the error on the cumulative distribution function is O(1 / k) with high probability. The projections
    are processed together, with independent offsets. Points are unweighted.

    Parameters
    ----------
    k : int
        Capacity of the top level: larger is more accurate.
    c : float
        Ratio of the capacities of two consecutive levels, in (0.5, 1).

    References
    ----------
    Z. Karnin, K. Lang, E. Liberty. Optimal quantile approximation in streams. FOCS 2016, arXiv:1603.05346.

    K. Nguyen. Streaming sliced optimal transport. ICML 2026, arXiv:2505.06835.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> mu = st.SlicedStream(1, st.KLL(k=200), theta=np.ones((1, 1)), rng=0)
    >>> for X in np.arange(20000.0).reshape(10, 2000, 1):
    ...     _ = mu.update(X)
    >>> mu.size < 1000, abs(mu.quantile(np.array([0.5])).item() - 10000) < 500       # the median
    (True, True)
    """

    def __init__(self, k: int = 200, c: float = 2.0 / 3.0):
        if not 0.5 < c < 1:
            raise ValueError(f"c must be in (0.5, 1), got {c}")
        self.k, self.c = positive_int(k, "k"), float(c)

    def start(self, n_streams, rng=None):
        """Empty summary of ``n_streams`` parallel streams."""
        return _KLLSketch(n_streams, rng, self.k, self.c)

    def __repr__(self):
        return f"KLL(k={self.k}, c={self.c:.3g})"


class _KLLSketch(_Sketch):
    """All projections receive the same number of points, so their levels have the same sizes: arrays (n_streams,
    size). They are NumPy arrays, because an update sorts many small arrays, which is slow on a GPU."""

    def __init__(self, n_streams, rng, k, c):
        super().__init__(n_streams, rng)
        self.k, self.c = k, c
        self.like = None
        self.levels: list = []
        self.sizes: list = []
        self.offsets: list = []
        self._grow()

    def _grow(self):
        self.levels.append([])
        self.sizes.append(0)
        self.offsets.append(None)
        H = len(self.levels)
        self.capacity = [int(math.ceil(self.c ** (H - h - 1) * self.k)) + 1 for h in range(H)]

    def update(self, u):
        nx, u = self._batch(u)
        self.like, u = nx.zeros((0,), like=u), nx.to_numpy(u)
        start, m = 0, u.shape[1]
        while start < m:
            room = sum(self.capacity) - sum(self.sizes)
            take = min(room, m - start)
            self.levels[0].append(u[:, start:start + take].copy())
            self.sizes[0] += take
            start += take
            self._compress()
        self.n += m

    def _compress(self):
        nx = get_backend(np.empty(0))
        while sum(self.sizes) >= sum(self.capacity):
            h = next(h for h, size in enumerate(self.sizes) if size >= self.capacity[h])
            if h + 1 == len(self.levels):
                self._grow()
            x = nx.sort_values(self.levels[h][0] if len(self.levels[h]) == 1 else nx.concat(self.levels[h]))
            half = self.sizes[h] // 2
            if self.offsets[h] is None:
                offset = self.rng.integers(0, 2, self.n_streams)
                self.offsets[h] = offset
            else:
                offset, self.offsets[h] = 1 - self.offsets[h], None
            kept = np.where(offset[:, None] == 1, x[:, 1:2 * half:2], x[:, 0:2 * half:2])
            rest = self.sizes[h] - 2 * half
            self.levels[h], self.sizes[h] = ([x[:, 2 * half:]] if rest else []), rest
            self.levels[h + 1].append(kept)
            self.sizes[h + 1] += half

    def merge(self, other):
        self._same(other)
        if (other.k, other.c) != (self.k, self.c):
            raise ValueError("cannot merge KLL sketches with different k or c")
        while len(self.levels) < len(other.levels):
            self._grow()
        for h, level in enumerate(other.levels):
            self.levels[h] += level
            self.sizes[h] += other.sizes[h]
        self.n += other.n
        self.like = other.like if self.like is None else self.like
        if self.n:
            self._compress()

    def distribution(self):
        self._nonempty()
        nx = get_backend(self.like)
        w = np.concatenate([np.full(size, 2.0**h) for h, size in enumerate(self.sizes)]) / self.n
        atoms = _cast_like(nx, np.concatenate([x for level in self.levels for x in level], axis=1), self.like)
        return atoms, nx.broadcast_to(_cast_like(nx, w, atoms), tuple(atoms.shape))


def _clip(nx, x, lo, hi):
    """``x`` in [lo, hi], with gradient 0 from the ends on: the libraries differ there."""
    low, high = nx.full((), lo, like=x), nx.full((), hi, like=x)
    return nx.where(x <= low, low, nx.where(x >= high, high, x))


def _measure(u, a):
    """Checked coordinates and weights, and the total mass (None for uniform weights)."""
    nx = get_backend(u, a)
    u = _as_float(nx, u)
    a = _prepare_weights(nx, a, u, "the weights")
    return nx, u, a, None if a is None else nx.sum(a)[..., None]


def _sorted_measure(nx, u, a, mass, last=True):
    """Sorted points, normalized cumulative weights in the accumulation dtype, and the order of the points.

    Points of zero weight go last and take the position of the last point with mass, so they have no effect. With
    ``last=False`` they keep their place, which the derivative in their weight needs.
    """
    if a is None:
        x, order = nx.sort(u)
        return x, _cumulative_weights(nx, None, order, x, u.shape[-1]), order
    used, inf = a > 0, nx.full((), math.inf, like=u)
    z = nx.where(used, u, inf if last else u)
    first = nx.argsort(nx.broadcast_to(a, tuple(z.shape)))
    x, order = nx.sort(nx.take(z, first))
    order = nx.take(first, order)
    if last:
        x = nx.where(nx.take(used, order), x, nx.amax(nx.where(used, u, -inf))[..., None])
    return x, _cumulative_weights(nx, a / mass, order, x, u.shape[-1]), order


def _knots(nx, u, a, mass):
    """Sorted points and the middle of the interval of levels of each one. Equal points share their weights evenly."""
    x, cum, order = _sorted_measure(nx, u, a, mass)
    n = u.shape[-1]
    if a is None:
        return x, cum - 0.5 / n
    w = nx.astype(nx.take(a / mass, order), nx.dtype(cum))
    even = _share_among_equal(nx, _equal_points(nx, nx.stop_gradient(x)), nx.where(w > 0, 0 * w + 1, 0 * w), w)
    cum, w = cum + nx.cumsum(even - w), even
    knots = nx.where(w > 0, cum - 0.5 * w, 0 * cum)
    return x, nx.where(w > 0, knots, nx.amax(knots)[..., None])


class _LevelRule:
    """Common part of the estimators that are evaluated on ``n_levels`` levels (k - 1/2) / n_levels."""

    def __init__(self, n_levels: int = 512):
        self.n_levels = positive_int(n_levels, "n_levels")

    def _levels(self, nx, like):
        return nx.astype(nx.uniform_levels(2 * self.n_levels, nx.acc_dtype(like), like)[::2], nx.dtype(like))

    def distribution(self, u, a=None):
        """Atoms (..., n_levels) and weights (..., n_levels), or None for uniform weights."""
        nx, u, a, mass = _measure(u, a)
        atoms = self._quantiles(nx, u, a, mass, self._levels(nx, u))
        if mass is None:
            return atoms, None
        return atoms, nx.broadcast_to(mass / self.n_levels, tuple(mass.shape[:-1]) + (self.n_levels,))

    def __repr__(self):
        return f"{type(self).__name__}(n_levels={self.n_levels})"


class TrimmedQuantile:
    """Quantile function restricted to the levels [delta, 1 - delta], for the trimmed Wasserstein distance.

    The points outside these levels get the weight 0, on each projection and in each cloud, and the other weights are
    rescaled. The atoms stay the original points, so plans and lifted costs are available.

    Parameters
    ----------
    delta : float
        Share of the mass removed on each side, in [0, 0.5). To ignore outliers, take it larger than their share.

    References
    ----------
    A. Munk, C. Czado. Nonparametric validation of similar distributions and assessment of goodness of fit. JRSS-B 60,
    1998.

    T. Manole, S. Balakrishnan, L. Wasserman. Minimax confidence intervals for the sliced Wasserstein distance. EJS 16,
    2022, arXiv:1909.07862.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X = np.random.default_rng(0).normal(size=(200, 2))
    >>> Y = np.concatenate([X, [[500.0, 500.0]]])                        # one bad row
    >>> trimmed = st.sliced_wasserstein(X, Y, quantile=st.TrimmedQuantile(0.05), rng=0)
    >>> float(st.sliced_wasserstein(X, Y, rng=0)) > 30, float(trimmed) < 0.1
    (True, True)
    """

    keeps_points = True

    def __init__(self, delta: float = 0.05):
        if not 0 <= delta < 0.5:
            raise ValueError(f"delta must be in [0, 0.5), got {delta}")
        self.delta = float(delta)

    def distribution(self, u, a=None):
        """The points and their new weights (..., n)."""
        nx, u, a, mass = _measure(u, a)
        _, cum, order = _sorted_measure(nx, u, a, mass, last=False)
        cum = _clip(nx, cum, self.delta, 1 - self.delta)
        first = cum[..., :1] - self.delta
        w = nx.concat([first, cum[..., 1:] - cum[..., :-1]]) / (1 - 2 * self.delta)
        w = nx.take(nx.astype(w, nx.dtype(u)), nx.argsort(order))
        return u, w if mass is None else w * mass

    def __repr__(self):
        return f"TrimmedQuantile(delta={self.delta:g})"


class GridQuantile(_LevelRule):
    """Empirical quantiles at ``n_levels`` equally spaced levels (k - 1/2) / n_levels.

    Parameters
    ----------
    n_levels : int
        Number of levels. With uniform weights the result is the exact one when it is a multiple of both sizes.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> rng = np.random.default_rng(0)
    >>> X, Y = rng.normal(size=(20, 2)), rng.normal(size=(50, 2))   # 100 is a multiple of 20 and 50
    >>> value = st.sliced_wasserstein(X, Y, quantile=st.GridQuantile(100), rng=0)
    >>> bool(np.isclose(value, st.sliced_wasserstein(X, Y, rng=0)))
    True
    """

    def _quantiles(self, nx, u, a, mass, t):
        return quantile(u, t, None if a is None else a / mass)


class LinearQuantile(_LevelRule):
    """Linear interpolation of the sorted points, each placed at the middle of its interval of levels.

    The function is constant before the first point and after the last one. Every row has its own place, also when rows
    are equal: a point repeated in two rows is not the same as one row with the sum of their weights.

    Parameters
    ----------
    n_levels : int
        Number of levels (k - 1/2) / n_levels where the function is evaluated.

    References
    ----------
    R. Carpintero Perez, S. da Veiga, J. Garnier, B. Staber. Gaussian process regression with sliced Wasserstein
    Weisfeiler-Lehman graph kernels. AISTATS 2024, arXiv:2402.03838.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> rule = st.LinearQuantile(n_levels=4)            # st.sliced_wasserstein(X, Y, quantile=rule)
    >>> atoms, _ = rule.distribution(np.array([0.0, 1.0]))   # at the levels 1/8, 3/8, 5/8 and 7/8
    >>> atoms.round(3).tolist()
    [0.0, 0.25, 0.75, 1.0]
    """

    own_places = True

    def _quantiles(self, nx, u, a, mass, t):
        n = u.shape[-1]
        if n == 1:
            return nx.broadcast_to(u, tuple(u.shape[:-1]) + (self.n_levels,))
        x, knots = _knots(nx, u, a, mass)
        x, t = (nx.astype(z, nx.dtype(knots)) for z in (x, t))
        t = nx.maximum(t, knots[..., :1])
        t = nx.where(t < knots[..., -1:], t, knots[..., -1:])
        i = nx.searchsorted(nx.stop_gradient(knots), nx.stop_gradient(t))
        i = nx.clip_max(nx.where(i < 1, i * 0 + 1, i), n - 1)
        left, right = nx.take(knots, i - 1), nx.take(knots, i)
        width = right - left
        width = nx.where(width > 0, width, 0 * width + 1)
        return nx.astype(self._interpolate(nx, x, knots, i, (t - left) / width), nx.dtype(u))

    def _interpolate(self, nx, x, knots, i, s):
        x0, x1 = nx.take(x, i - 1), nx.take(x, i)
        return x0 + s * (x1 - x0)


class SplineQuantile(LinearQuantile):
    """Monotone rational quadratic spline through the sorted points, each at the middle of its interval of levels.

    The slope at a point is the average of the slopes of its two intervals, each weighted by the width of the other
    one. At the first and the last point it is the slope of the only interval. The function is constant before the
    first point and after the last one. As in :class:`LinearQuantile`, every row has its own
    place, also when rows are equal.

    Parameters
    ----------
    n_levels : int
        Number of levels (k - 1/2) / n_levels where the function is evaluated.

    References
    ----------
    J. A. Gregory, R. Delbourgo. Piecewise rational quadratic interpolation to monotonic data. IMA Journal of Numerical
    Analysis 2, 1982.

    B. Dai, U. Seljak. Sliced iterative normalizing flows. ICML 2021, arXiv:2007.00674.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X = np.random.default_rng(0).normal(size=(50, 2))
    >>> rule = st.SplineQuantile(n_levels=200)
    >>> value = st.sliced_wasserstein(X, X + 1, quantile=rule, theta=np.eye(2))
    >>> round(float(value), 3)                                          # both coordinates move by 1
    1.0
    """

    def _interpolate(self, nx, x, knots, i, s):
        width = knots[..., 1:] - knots[..., :-1]
        some = width > 0
        slope = nx.where(some, (x[..., 1:] - x[..., :-1]) / nx.where(some, width, 0 * width + 1), 0 * x[..., 1:])
        before = nx.concat([slope[..., :1], slope[..., :-1]])
        slope = nx.where(some, slope, before)
        inner = width[..., 1:] + width[..., :-1]
        inner = nx.where(inner > 0, inner, 0 * inner + 1)
        middle = (slope[..., :-1] * width[..., 1:] + slope[..., 1:] * width[..., :-1]) / inner
        d = nx.concat([slope[..., :1], middle, slope[..., -1:]])
        x0, x1, m = nx.take(x, i - 1), nx.take(x, i), nx.take(slope, i - 1)
        d0, d1, r = nx.take(d, i - 1), nx.take(d, i), s * (1 - s)
        bottom = m + (d0 + d1 - 2 * m) * r
        bottom = nx.where(m > 0, bottom, 0 * bottom + 1)
        return x0 + (x1 - x0) * (m * s * s + d0 * r) / bottom


class KernelQuantile(_LevelRule):
    """Kernel average of the empirical quantiles around each level, with the Epanechnikov kernel.

    The kernel is reflected at the levels 0 and 1, so the weights of the points are nonnegative and sum to 1.
    Use the same bandwidth for the clouds that are compared. With weighted clouds the memory is
    (projections) x (points) x ``n_levels``; ``chunk_size`` bounds the number of projections.

    Parameters
    ----------
    bandwidth : float
        Half-width of the average, in levels, in (0, 1].
    n_levels : int
        Number of levels (k - 1/2) / n_levels where the function is evaluated.

    References
    ----------
    S. J. Sheather, J. S. Marron. Kernel quantile estimators. JASA 85, 1990.

    M. C. Jones. Estimating densities, quantiles, quantile densities and density quantiles. Annals of the Institute of
    Statistical Mathematics 44, 1992.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.random.default_rng(0).normal(size=(2, 200, 2))    # two samples of the same normal
    >>> smooth = st.sliced_wasserstein(X, Y, quantile=st.KernelQuantile(bandwidth=0.1), rng=0)
    >>> round(float(st.sliced_wasserstein(X, Y, rng=0)), 3), round(float(smooth), 3)
    (0.126, 0.087)
    """

    def __init__(self, bandwidth: float = 0.05, n_levels: int = 512):
        super().__init__(n_levels)
        if not 0 < bandwidth <= 1:
            raise ValueError(f"bandwidth must be in (0, 1], got {bandwidth}")
        self.bandwidth = float(bandwidth)

    def _mass_above(self, nx, z):
        """Integral of the kernel up to z / bandwidth."""
        s = _clip(nx, z / self.bandwidth, -1.0, 1.0)
        return (2 + 3 * s - s * s * s) / 4

    def _quantiles(self, nx, u, a, mass, t):
        x, cum, _ = _sorted_measure(nx, u, a, mass, last=False)
        cum = nx.astype(nx.concat([0 * cum[..., :1], cum]), nx.dtype(u))[..., None, :]
        t = t[:, None]
        H = self._mass_above(nx, t - cum) - self._mass_above(nx, t + cum) - self._mass_above(nx, t + cum - 2)
        W = H[..., :-1] - H[..., 1:]
        return nx.matmul(x, nx.matrix_transpose(W)) if a is None and len(x.shape) > 1 else nx.sum(W * x[..., None, :])

    def __repr__(self):
        return f"KernelQuantile(bandwidth={self.bandwidth:g}, n_levels={self.n_levels})"


class KMeansQuantile:
    """The few weighted points closest to the projected measure in the 2-Wasserstein distance.

    Each projection of a cloud is replaced by at most ``n_atoms`` points, with weights chosen freely. They are the
    centers of an exact weighted k-means on the line, so each projection keeps its mean. Use it to store or compare many
    large clouds: the comparison no longer depends on their sizes.

    Parameters
    ----------
    n_atoms : int
        Largest number of points kept per projection. A projection with at most ``n_atoms`` points is kept exactly.

    Notes
    -----
    The clusters are computed on the CPU, in O(n_atoms n log n) operations per projection, so the estimator cannot run
    inside ``jax.jit``. Gradients are those of the centers, for fixed clusters.

    References
    ----------
    E. Akbari, J. Liu, K. Hamm, S. Kolouri. Sliced Wasserstein sketches with error certificates. arXiv:2610.20788, 2026.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> rule = st.KMeansQuantile(n_atoms=2)             # st.sliced_wasserstein(X, Y, quantile=rule)
    >>> atoms, weights = rule.distribution(np.array([0.0, 1.0, 2.0, 10.0, 12.0]))
    >>> atoms.round(3).tolist(), weights.round(3).tolist()
    ([1.0, 11.0], [0.6, 0.4])
    """

    needs_values = True

    def __init__(self, n_atoms: int = 16):
        self.n_atoms = positive_int(n_atoms, "n_atoms")

    def cells(self, u, a=None):
        """Centers, weights (summing to 1) and energies of the clusters, all (..., n_atoms), and the mass or None.

        The energy of a cluster is the weighted sum of squared distances to its center. The energies of a projection sum
        to its squared 2-Wasserstein distance to the kept points.
        """
        nx, u, a, mass = _measure(u, a)
        n = u.shape[-1]
        x, _, order = _sorted_measure(nx, u, a, mass)
        w = 0 * x + 1.0 / n if a is None else nx.take(a / mass, order)
        shape = np.broadcast_shapes(tuple(x.shape), tuple(w.shape))[:-1]
        x, w = (nx.broadcast_to(z, shape + (n,)).reshape(-1, n) for z in (x, w))
        fixed = [nx.stop_gradient(z) for z in (x, w)]
        if not all(map(nx.is_concrete, fixed)):
            raise ValueError("KMeansQuantile computes its clusters on the CPU: it cannot run inside jax.jit")
        ends = line_clusters(*map(nx.to_numpy, fixed), self.n_atoms)
        label = np.zeros((ends.shape[0], n + 1), dtype=np.int64)
        np.add.at(label, (np.arange(ends.shape[0])[:, None], ends[:, 1:-1]), 1)
        label = nx.asarray(np.cumsum(label, axis=1)[:, :n], like=order)

        def total(z):
            z = nx.astype(z, nx.acc_dtype(z))
            z = nx.scatter_add_2d((x.shape[0], 1, self.n_atoms), 0 * label, label, z)[..., 0, :]
            return nx.astype(z, nx.dtype(x))

        q = total(w)
        q = q / nx.sum(q)[..., None]
        used = q > 0
        safe = nx.where(used, q, 0 * q + 1)
        b = nx.stop_gradient(total(w * x) / safe)
        b = b + total(w * (x - nx.take(b, label))) / safe
        energy = total(w * (x - nx.take(b, label)) ** 2)
        b = nx.where(used, b, 0 * b + x[:, -1:])
        return *(z.reshape(shape + (self.n_atoms,)) for z in (b, q, energy)), mass

    def distribution(self, u, a=None):
        """Atoms (..., n_atoms) and weights (..., n_atoms)."""
        b, q, _, mass = self.cells(u, a)
        return b, q if mass is None else q * mass

    def __repr__(self):
        return f"KMeansQuantile(n_atoms={self.n_atoms})"
