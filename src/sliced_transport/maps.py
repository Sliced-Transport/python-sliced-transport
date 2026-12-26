# SPDX-License-Identifier: MIT
r"""Iterative distribution transfer: a transport map built by matching distributions along random axes.

Every step draws an orthonormal frame and applies, along each of its axes, the increasing map from the projected
source to the projected target. The steps are stored, so the map can be applied to new points and inverted.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._options import all_or_nothing
from .backends import get_backend
from .samplers import StiefelIID
from .solvers._common import _as_float, _cast_like, _check_host, _check_rows, _none_if_equal, _prepare_measure
from .solvers.line import quantile

Array = Any

__all__ = ["SliceMatchingMap"]

_BLOCK = 8192


def _size(nx, Z):
    """Median norm of the points Z: the rounding errors of their projections are proportional to it."""
    Z = nx.astype(Z, nx.acc_dtype(Z))
    return float(nx.sort_values(nx.sum(Z * Z) ** 0.5)[Z.shape[0] // 2])


def _average_ties(nx, x, y, size):
    """y (k, Q) with one value, the mean, wherever consecutive entries of the sorted rows x agree up to rounding.

    A point that is repeated in the source then has one image, the mean of its share of the target. ``size`` is the
    :func:`_size` of the points with projections x.
    """
    xs, ys = (np.asarray(nx.to_numpy(z), np.float64) for z in (x, y))
    tolerance = np.maximum(4 * nx.finfo_eps(x) * (np.abs(xs) + 2 * size), 1e-300)
    new = np.ones(xs.shape, bool)
    new[:, 1:] = np.diff(xs, axis=1) > tolerance[:, 1:]
    start = np.maximum.accumulate(np.where(new, np.arange(xs.shape[1]), 0), axis=1)
    part = (xs - np.take_along_axis(xs, start, 1)) // tolerance
    new[:, 1:] |= np.diff(part, axis=1) != 0
    group = np.cumsum(new) - 1
    mean = np.bincount(group, ys.ravel()) / np.bincount(group)
    return _cast_like(nx, mean[group].reshape(ys.shape), y)


def _increasing_map(nx, u, x, y):
    """Piecewise linear map through the points (x, y) of sorted rows (k, Q), at u (k, n); slope 1 outside.

    Where entries of x are tied, y must be constant (see :func:`_average_ties`).
    """
    Q = x.shape[-1]
    right = nx.searchsorted(x, u)
    right = nx.where(right < 1, 0 * right + 1, nx.where(right > Q - 1, 0 * right + Q - 1, right))
    x0, x1, y0, y1 = nx.take(x, right - 1), nx.take(x, right), nx.take(y, right - 1), nx.take(y, right)
    gap = x1 - x0
    flat = gap <= 0
    t = (u - x0) / nx.where(flat, 1.0 + 0 * gap, gap)
    inside = nx.where(flat, y0, y0 + t * (y1 - y0))
    low, high = x[:, :1], x[:, -1:]
    return nx.where(u <= low, u - low + y[:, :1], nx.where(u >= high, u - high + y[:, -1:], inside))


class SliceMatchingMap:
    """Iterative distribution transfer (IDT): a transport map with ``fit`` and ``transform``.

    Every step rotates the axes at random and matches the one-dimensional distributions along each of them.

    Parameters
    ----------
    n_steps : int
        Number of random frames.
    n_directions : int, optional
        Number of axes per frame (default: the dimension d, a full rotation).
    n_quantiles : int
        Largest number of points that store each one-dimensional map. Without weights, the number used is the largest
        multiple of the size of the source below it, or ``n_quantiles`` for a larger source.
    step : float
        In (0, 1]: part of the way moved at each step. Smaller steps need more of them.
    rng
        Seed of the frames.

    Notes
    -----
    The map carries the source close to the target, but it is not the optimal transport map in general. Points
    beyond the first or last stored quantile move like that quantile. Points repeated in the source move together.

    :meth:`inverse_transform` undoes :meth:`transform` only approximately. Where the map sends an interval to almost
    one point, as with a small target, the original position is lost and the error can be large.

    References
    ----------
    F. Pitié, A. C. Kokaram, R. Dahyot. Automated colour grading using colour distribution transfer. Computer
    Vision and Image Understanding 107, 2007.

    S. Li, C. Moosmüller, Y. Wang. Measure transfer via stochastic slicing and matching. 2023, arXiv:2307.05705.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> rng = np.random.default_rng(0)
    >>> X, Y = rng.normal(size=(500, 2)), rng.normal(size=(400, 2)) * [2.0, 0.5] + 3
    >>> T = st.SliceMatchingMap(n_steps=20, rng=0).fit(X, Y)
    >>> new = T.transform(rng.normal(size=(5, 2)))
    >>> new.shape
    (5, 2)
    """

    def __init__(self, n_steps: int = 50, *, n_directions: int | None = None, n_quantiles: int = 256,
                 step: float = 1.0, rng=None):
        if int(n_steps) < 1 or int(n_quantiles) < 2:
            raise ValueError(f"need n_steps >= 1 and n_quantiles >= 2, got {n_steps} and {n_quantiles}")
        if not 0 < step <= 1:
            raise ValueError(f"step must be in (0, 1], got {step}")
        self.n_steps, self.n_directions, self.n_quantiles = int(n_steps), n_directions, int(n_quantiles)
        self.step, self.rng = float(step), rng

    @all_or_nothing
    def fit(self, X: Array, Y: Array, a: Array | None = None, b: Array | None = None) -> SliceMatchingMap:
        """Learn the map from the source X (n, d) to the target Y (m, d), with optional weights.

        It needs the values of the arrays, so it does not run inside ``jax.jit``.
        """
        nx = get_backend(X, Y, a, b)
        X = nx.stop_gradient(_as_float(nx, X))
        Y = nx.stop_gradient(_cast_like(nx, Y, X))
        if len(X.shape) != 2 or len(Y.shape) != 2 or X.shape[1] != Y.shape[1] or 0 in (X.shape[0], Y.shape[0]):
            raise ValueError(f"X and Y must have shapes (n, d) and (m, d), got {tuple(X.shape)}, {tuple(Y.shape)}. "
                             "For the pixels of images, pass x.reshape(-1, 1) for intensities or "
                             "x.reshape(-1, 3) for colors")
        _check_host(nx, "SliceMatchingMap.fit", X, Y, a, b)
        a, b = (_none_if_equal(nx, _prepare_measure(nx, Z, w, name)) for Z, w, name in ((X, a, "X"), (Y, b, "Y")))
        d, next_rng = X.shape[1], nx.rng_stream(self.rng)
        k = d if self.n_directions is None else int(self.n_directions)
        Q = self.n_quantiles
        if a is None:
            Q = max(Q // X.shape[0], 1) * min(Q, X.shape[0])
        levels = nx.uniform_levels(2 * Q, nx.dtype(X), X)[::2]
        self.d, self.maps, self._target_size = d, [], _size(nx, Y)
        for _ in range(self.n_steps):
            axes = nx.matrix_transpose(StiefelIID(k).sample(1, d, rng=next_rng(), like=X)[0])
            u, v = nx.matmul(axes, nx.matrix_transpose(X)), nx.matmul(axes, nx.matrix_transpose(Y))
            t = nx.broadcast_to(levels, (k, Q))
            x, y = (quantile(z, t, None if w is None else nx.broadcast_to(w, z.shape))
                    for z, w in ((u, a), (v, b)))
            y = x + self.step * (_average_ties(nx, x, y, _size(nx, X)) - x)
            self.maps.append((axes, x, y))
            X = self._run(X, self.maps[-1:])
        return self

    @staticmethod
    def _apply(nx, Z, axes, x, y):
        u = nx.matmul(axes, nx.matrix_transpose(Z))
        return Z + nx.matmul(nx.matrix_transpose(_increasing_map(nx, u, x, y) - u), axes)

    def _run(self, Z, steps):
        if not hasattr(self, "maps"):
            raise ValueError("call fit(X, Y) first")
        nx = get_backend(Z, self.maps[0][0])
        Z = _as_float(nx, Z)
        _check_rows(nx, Z, self.d, "the points")
        steps = [tuple(_cast_like(nx, z, Z) for z in step) for step in steps]

        def move(Z):
            for step in steps:
                Z = self._apply(nx, Z, *step)
            return Z

        if Z.shape[0] <= _BLOCK or not nx.on_host(Z):
            return move(Z)
        return nx.concat_rows([move(Z[i:i + _BLOCK]) for i in range(0, Z.shape[0], _BLOCK)])

    def transform(self, Z: Array) -> Array:
        """Move points (n, d) of the source space. Differentiable in Z."""
        return self._run(Z, self.maps if hasattr(self, "maps") else ())

    def inverse_transform(self, Z: Array) -> Array:
        """Move points (n, d) of the target space back."""
        nx = get_backend(Z, *(self.maps[0] if hasattr(self, "maps") else ()))
        return self._run(Z, [(axes, y, _average_ties(nx, y, x, self._target_size))
                             for axes, x, y in reversed(getattr(self, "maps", ()))])

    def fit_transform(self, X: Array, Y: Array, a: Array | None = None, b: Array | None = None) -> Array:
        """``fit(X, Y, a, b).transform(X)``."""
        return self.fit(X, Y, a, b).transform(X)

    def __repr__(self):
        return (f"SliceMatchingMap(n_steps={self.n_steps}, n_directions={self.n_directions}, "
                f"n_quantiles={self.n_quantiles}, step={self.step})")
