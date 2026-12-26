# SPDX-License-Identifier: MIT
r"""Sliced Wasserstein distances estimated from distribution functions at random places, without sorting.

On the line, with F and G the distribution functions of the two measures,

.. math:: W_1 = \int |F(u) - G(u)|\, du, \qquad
          W_2^2 = 2 \int\!\!\int_{u \le v} \big[(F(u) - G(v))_+ + (G(u) - F(v))_+\big]\, du\, dv.

Each projection evaluates the integrand at one random u, or at one random pair, in an interval that contains the points.
For p = 2, the pairs are drawn with a density proportional to :math:`(v - u)^{k - 1}`: a smaller k favors close pairs.

A distribution function is an average over the points. The averages of several batches or machines therefore
combine exactly (:class:`CDFStream`), and a Gaussian mixture has a formula.
"""

from __future__ import annotations

import copy
import math
import warnings
from typing import Any

import numpy as np

from ._options import user_line
from .backends import get_backend
from .gmm import GaussianMixture, _cast_mixture
from .kernels import _directions
from .metric import _as_sampler, _check_chunk_size, _in_chunks, _project, _root
from .projections import Linear
from .solvers._common import (
    _as_float,
    _cast_like,
    _check_line,
    _check_points,
    _check_rows,
    _iota,
    _readable,
    _unit_weights,
    _wide_int,
)
from .streaming import _add, _same_slices, _stream_backend

Array = Any

__all__ = ["CDFStream", "cdf_sliced_wasserstein"]

_TAIL = 6.0


def _check_order(p, concentration):
    if p not in (1, 2):
        raise ValueError(f"the estimator from distribution functions exists for p = 1 and p = 2, got p={p!r}")
    if not 0 < concentration <= 1:
        raise ValueError(f"concentration must be in (0, 1], got {concentration}")


def _place_rng(draw, rng, theta):
    """The rng of the places, after the one of the projections.

    An integer may also be the seed of a given ``theta``: the places must not be made from the same random numbers.
    """
    second = draw()
    if theta is None or not isinstance(rng, (int, np.integer)):
        return second
    return int(np.random.SeedSequence([int(rng) % 2**64, 1]).generate_state(1)[0])


def _places(nx, p, concentration, L, rng, like):
    """Places in [0, 1], (L, 1) for p = 1 and (L, 2) for p = 2, and the factor (L,) of the integrand.

    From normal numbers, which every library draws in the same way: half the sum of two squares is exponential, and the
    angle of two of them is uniform. The gap v - u has the law Beta(k, 2), a product of powers of uniform numbers.
    """
    z = nx.rng_normal(rng, (L, 6), like)
    uniform = nx.atan2(z[:, 0], z[:, 1]) / (2 * math.pi) + 0.5
    if p == 1:
        return uniform[:, None], 0 * uniform + 1
    k = concentration
    first, second = (z[:, 2] ** 2 + z[:, 3] ** 2) / 2, (z[:, 4] ** 2 + z[:, 5] ** 2) / 2
    log_gap = -(first / k + second / (k + 1))
    gap = nx.exp(log_gap)
    u = (1 - gap) * uniform
    return nx.concat([u[:, None], (u + gap)[:, None]]), 2 / (k * (k + 1)) * nx.exp((1 - k) * log_gap)


def _values(nx, p, F, G, width, factor):
    """Terms (L,) of the estimate of W_p^p, from the distribution functions (L, 1) or (L, 2) at the places."""
    if p == 1:
        return width * factor * abs(F - G)[:, 0]
    up, down = F[:, 0] - G[:, 1], G[:, 0] - F[:, 1]
    return width * width * factor * (nx.maximum(up, 0 * up) + nx.maximum(down, 0 * down))


def _cdf(nx, u, w, t, smoothing):
    """Distribution functions (L, k) of the projected points u (L, n) at t (L, k); a sigmoid of width smoothing (L,)."""
    out = []
    for j in range(t.shape[1]):
        below = t[:, j:j + 1] - u
        if smoothing is None:
            below = nx.astype(below >= 0, nx.dtype(u))
        else:
            below = below / smoothing[:, None]
            below = 1 / (1 + nx.exp(-nx.clip_max(nx.maximum(below, 0 * below - 30), 30)))
        out.append((nx.mean(below) if w is None else nx.sum(w * below))[:, None])
    return nx.concat(out)


def _mixture_line(nx, mixture, theta):
    """Means and standard deviations (L, K) of the components on the directions theta (L, d)."""
    m = nx.matmul(theta, nx.matrix_transpose(mixture.means))
    v = nx.sum(nx.matmul(theta, mixture.covariances) * theta)
    return m, nx.matrix_transpose(v) ** 0.5


def _mixture_cdf(nx, m, s, w, t):
    """Distribution functions (L, k) at t (L, k) of the projected mixtures with means m and deviations s (L, K)."""
    return nx.concat([nx.sum(w * nx.ndtr((t[:, j:j + 1] - m) / s))[:, None] for j in range(t.shape[1])])


def _prepare_side(nx, Z, w, name, like):
    if isinstance(Z, GaussianMixture):
        if w is not None:
            raise ValueError(f"{name} weighs the points of a cloud; the weights of a mixture are in the mixture")
        return (Z if like is None else _cast_mixture(Z, like)), None
    Z = _as_float(nx, Z) if like is None else _cast_like(nx, Z, like)
    if len(Z.shape) != 2 or 0 in tuple(Z.shape):
        raise ValueError(f"expected points (n, d), at least one, got shape {tuple(Z.shape)}")
    _check_points(nx, Z, "X" if name == "a" else "Y")
    return Z, _unit_weights(nx, w, Z[:, 0], name)


def _arrays(Z):
    return (Z.weights, Z.means, Z.covariances) if isinstance(Z, GaussianMixture) else (Z,)


def cdf_sliced_wasserstein(X, Y, a: Array | None = None, b: Array | None = None, *, p: float | None = None,
                           projection=None, n_projections: int | None = None, theta=None, sampler=None, rng=None,
                           concentration: float | None = None, smoothing: float | None = None,
                           chunk_size: int | None = None) -> Array:
    """Sliced p-Wasserstein distance (p = 1 or 2) estimated from distribution functions, without sorting.

    Use it when the distribution functions are available and the quantiles are not: data spread over several machines
    (:class:`CDFStream`) or Gaussian mixtures. For ordinary clouds, :func:`~sliced_transport.sliced_wasserstein` is more
    accurate with the same number of projections. This one needs many more: in our tests its error was 4% to 14%
    with 1,000 projections, and it falls like ``1 / sqrt(n_projections)``.

    Parameters
    ----------
    X, Y : arrays (n, d), (m, d), or GaussianMixture, or CDFStream
        Two streams must share their projections (:meth:`CDFStream.twin`). The options below are fixed when
        a stream is created: passing them with a stream is an error.
    a, b : arrays (n,), (m,), optional
        Weights of the points (normalized to 1; uniform if None).
    p : {1, 2}
        Order of the distance (default: 2, or the order of the stream).
    projection : projection on the line, optional
        Default: the linear projection, the only one for mixtures and streams.
    n_projections, theta, sampler, rng
        As in :func:`~sliced_transport.sliced_wasserstein`, with 1000 projections by default. ``rng`` also
        draws the places.
    concentration : float
        Number k in (0, 1] of the density of the pairs for p = 2 (default: 0.5). A small k favors close pairs.
    smoothing : float, optional
        Replaces the steps of the distribution functions by sigmoids of this width, as a share of the range of the
        projected points, for example 0.01. Needed for gradients in the points. The estimate is then biased. Mixtures
        need no smoothing.
    chunk_size : int, optional
        Number of projections computed at a time, to use less memory.

    Returns
    -------
    array ()
        Its p-th power is an unbiased estimate of ``SW_p^p`` without smoothing, up to the tails of the mixtures.
        Differentiable in mixtures, in the weights, and with ``smoothing`` in the points. The places and the width of
        the smoothing are held fixed.

    References
    ----------
    C. Vauthier, Q. Mérigot, A. Korba. Highly data parallelizable estimation of the sliced-Wasserstein distance using
    cumulative distribution functions. arXiv:2606.30310, 2026.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> rng = np.random.default_rng(0)
    >>> X, Y = rng.normal(size=(500, 3)), rng.normal(size=(500, 3)) + 1
    >>> value = st.cdf_sliced_wasserstein(X, Y, n_projections=5000, rng=0)       # close to 1
    """
    streams = [Z for Z in (X, Y) if isinstance(Z, CDFStream)]
    if streams:
        if p is not None and p != streams[0].p:
            raise ValueError(f"the stream was created for p={streams[0].p}: pass p={p!r} to CDFStream instead")
        options = dict(projection=projection, n_projections=n_projections, theta=theta, sampler=sampler,
                       rng=rng, concentration=concentration, smoothing=smoothing, chunk_size=chunk_size)
        given = [name for name, value in options.items() if value is not None]
        if given:
            raise ValueError(f"{', '.join(given)} cannot be chosen here: the options are those of the stream")
        return streams[0]._distance(X, Y, a, b)
    p = 2 if p is None else p
    n_projections = 1000 if n_projections is None else n_projections
    concentration = 0.5 if concentration is None else concentration
    _check_order(p, concentration)
    chunk_size = _check_chunk_size(chunk_size)
    if smoothing is not None and not smoothing > 0:
        raise ValueError(f"smoothing must be positive or None, got {smoothing!r}")
    projection = Linear() if projection is None else projection
    _check_line(projection, "distribution functions need")
    mixtures = any(isinstance(Z, GaussianMixture) for Z in (X, Y))
    if mixtures and type(projection) is not Linear:
        raise ValueError(f"mixtures need the linear projection, got {projection!r}")
    nx = get_backend(*_arrays(X), *_arrays(Y), a, b, theta)
    X, a = _prepare_side(nx, X, a, "a", None)
    like = X.means if isinstance(X, GaussianMixture) else X
    Y, b = _prepare_side(nx, Y, b, "b", like)
    d = like.shape[1]
    if (Y.means if isinstance(Y, GaussianMixture) else Y).shape[1] != d:
        raise ValueError("X and Y have different dimensions")
    for Z, name in ((X, "X"), (Y, "Y")):
        if hasattr(projection, "check_points") and not isinstance(Z, GaussianMixture):
            projection.check_points(nx, Z, name)
    draw, given = nx.rng_stream(rng), theta
    theta = _directions(nx, projection, theta, _as_sampler(sampler, projection), n_projections, d, draw(), like)
    L = theta.shape[0]
    places, factor = _places(nx, p, concentration, L, _place_rng(draw, rng, given), like)

    def terms(part):
        sides, lows, highs = [], [], []
        for Z, w in ((X, a), (Y, b)):
            if isinstance(Z, GaussianMixture):
                m, s = _mixture_line(nx, Z, theta[part])
                w = Z.weights
                sides.append((m, s, w))
                low, high = m - _TAIL * s, m + _TAIL * s
            else:
                low = high = u = _project(projection, Z, theta[part])
                sides.append((u, None, w))
            low, high = nx.stop_gradient(low), nx.stop_gradient(high)
            if w is not None:
                low, high = nx.where(w > 0, low, 0 * low + math.inf), nx.where(w > 0, high, 0 * high - math.inf)
            lows.append(-nx.amax(-low))
            highs.append(nx.amax(high))
        low = -nx.maximum(-lows[0], -lows[1])
        width = nx.maximum(*highs) - low
        scale = None if smoothing is None else smoothing * (width + (width <= 0))
        if scale is not None:
            low, width = low - 10 * scale, width + 20 * scale
        t = low[:, None] + width[:, None] * places[part]
        F, G = (_cdf(nx, u, w, t, scale) if s is None else
                _mixture_cdf(nx, u, s, w, t) for u, s, w in sides)
        return _values(nx, p, F, G, width, factor[part])

    part = _iota(nx, L, nx.astype(nx.full((1,), 1, like=like), _wide_int(nx)[0]))
    total = nx.sum(_in_chunks(nx, terms, part, chunk_size))
    return nx.astype(_root(total / L, p), nx.dtype(total))


class CDFStream:
    """Distribution functions of the projections of a stream at random places: one or two numbers per projection.

    The summary has a fixed size, and the summaries of several batches or machines combine exactly, in any order. The
    points must stay in a ball that is known in advance. Create the second stream with :meth:`twin`.

    Parameters
    ----------
    d : int
        Dimension of the points.
    radius : float
        Radius of a ball that contains all the points. A radius that is too large makes the estimate less accurate.
    center : array (d,), optional
        Center of the ball (default: 0).
    p : {1, 2}
        Order of the distance, fixed when the stream is created.
    n_projections, theta, sampler, rng
        As in :func:`~sliced_transport.sliced_wasserstein`, with linear projections and directions of norm 1.
    concentration : float
        As in :func:`cdf_sliced_wasserstein`.
    like : array, optional
        Array whose library, precision and device are used (default: those of ``theta`` or ``center`` if given,
        otherwise numpy, float64).

    Attributes
    ----------
    theta : array (L, d)
        The directions.
    mass : number
        Total weight of the points seen (their number without weights).

    References
    ----------
    C. Vauthier, Q. Mérigot, A. Korba. Highly data parallelizable estimation of the sliced-Wasserstein distance using
    cumulative distribution functions. arXiv:2606.30310, 2026.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> rng = np.random.default_rng(0)
    >>> mu = st.CDFStream(3, radius=8.0, n_projections=5000, rng=0)
    >>> nu = mu.twin()
    >>> for _ in range(5):
    ...     _ = mu.update(rng.normal(size=(100, 3)))
    ...     _ = nu.update(rng.normal(size=(100, 3)) + 1)
    >>> value = st.cdf_sliced_wasserstein(mu, nu)                 # close to 1
    """

    projection = Linear()

    def __init__(self, d: int, radius: float, center=None, *, p: float = 2, n_projections: int = 1000, theta=None,
                 sampler=None, rng=None, concentration: float = 0.5, like=None):
        _check_order(p, concentration)
        if not 0 < radius < math.inf:
            raise ValueError(f"radius must be positive, got {radius!r}")
        self.d, self.p, self.radius = int(d), p, float(radius)
        nx = get_backend(theta, center, like)
        if center is not None and tuple(np.shape(center)) != (self.d,):
            raise ValueError(f"center must have shape ({self.d},), got {tuple(np.shape(center))}")
        if like is None:
            like = next((z for z in (theta, center) if z is not None), None)
        like = nx.zeros((1, self.d), like=nx.asarray([0.0], like=like)) if like is None else _as_float(nx, like)
        draw, given = nx.rng_stream(rng), theta
        theta = _directions(nx, self.projection, theta, _as_sampler(sampler, self.projection), n_projections, self.d,
                            draw(), like)
        self.theta = nx.concat([nx.stop_gradient(theta)])
        places, self._factor = _places(nx, p, concentration, theta.shape[0], _place_rng(draw, rng, given), theta)
        middle = 0 * theta[:, :1] if center is None else nx.matmul(theta, _cast_like(nx, center, theta)[:, None])
        self._t = middle + self.radius * (2 * places - 1)
        self._middle = middle
        self._start()

    def _start(self):
        self.mass, self._mass_rest, self._sums, self._rest = 0.0, 0.0, 0 * self._t, 0.0

    def twin(self) -> CDFStream:
        """Empty stream with the same projections and places."""
        out = copy.copy(self)
        out._start()
        return out

    def _check_ball(self, nx, reach, what):
        """Warn if the distances ``reach`` (L, n) to the center, on the projections, exceed the radius."""
        far = _readable(nx, nx.amax(reach))
        if far is not None and far.max() > self.radius * (1 + 1e-6):
            warnings.warn(f"{what} outside the ball of radius {self.radius:g} of the stream: the part of the "
                          "distance outside it is not counted", stacklevel=user_line())

    def _evaluate(self, X, a):
        """Distribution functions (L, k) of a cloud at the places, and its total weight."""
        nx = _stream_backend(self.theta, X, a)
        X = _cast_like(nx, X, self.theta)
        X = X[None, :] if tuple(X.shape) == (self.d,) else X
        _check_rows(nx, X, self.d, "the batch")
        if not X.shape[0]:
            raise ValueError("the batch has no points")
        mass = X.shape[0] if a is None else nx.sum(_cast_like(nx, a, self.theta))
        u = _project(self.projection, X, self.theta)
        self._check_ball(nx, abs(u - self._middle), "some points are")
        return _cdf(nx, u, _unit_weights(nx, a, X[:, 0], "a"), self._t, None), mass

    def update(self, X: Array, a: Array | None = None) -> CDFStream:
        """Add a batch of points (n, d), or one point (d,), with optional weights (n,); returns the stream."""
        F, mass = self._evaluate(X, a)
        sums, rest = _add(self._sums, self._rest, mass * F)
        total, total_rest = _add(self.mass, self._mass_rest, mass)
        vars(self).update(_sums=sums, _rest=rest, mass=total, _mass_rest=total_rest)
        return self

    def merge(self, other: CDFStream) -> CDFStream:
        """Add to this stream the points of another one with the same projections and places; returns this stream."""
        self._check_same(other)
        sums, rest = _add(self._sums, self._rest + other._rest, other._sums)
        total, total_rest = _add(self.mass, self._mass_rest + other._mass_rest, other.mass)
        vars(self).update(_sums=sums, _rest=rest, mass=total, _mass_rest=total_rest)
        return self

    def _check_same(self, other):
        if not isinstance(other, CDFStream):
            raise TypeError("expected a CDFStream")
        _same_slices(self, other)
        nx = get_backend(self._t)
        if self._t is not other._t and (self.p != other.p or
                                        (nx.to_numpy(self._t) != nx.to_numpy(other._t)).any()):
            raise ValueError("the streams have different places: create the second one with twin()")

    def _distance(self, X, Y, a, b):
        sides = []
        for Z, w, name in ((X, a, "a"), (Y, b, "b")):
            if isinstance(Z, CDFStream):
                self._check_same(Z)
                if w is not None:
                    raise ValueError(f"{name} is a weight vector of a point cloud, not of a stream")
                if not isinstance(Z.mass, float) or Z.mass > 0:
                    sides.append(Z._sums / Z.mass)
                else:
                    raise ValueError("no points were added yet")
            elif isinstance(Z, GaussianMixture):
                nx = _stream_backend(self.theta, *_arrays(Z))
                Z = _cast_mixture(Z, self.theta)
                m, s = _mixture_line(nx, Z, self.theta)
                self._check_ball(nx, abs(m - self._middle) + 3 * s, "a part of the mixture is")
                sides.append(_mixture_cdf(nx, m, s, Z.weights, self._t))
            else:
                sides.append(self._evaluate(Z, w)[0])
        nx = get_backend(self.theta)
        return _root(nx.mean(_values(nx, self.p, *sides, 2 * self.radius, self._factor)), self.p)

    def __repr__(self):
        return f"CDFStream(d={self.d}, radius={self.radius:g}, p={self.p}, L={self.theta.shape[0]}, mass={self.mass})"
