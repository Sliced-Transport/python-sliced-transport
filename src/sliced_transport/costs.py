# SPDX-License-Identifier: MIT
"""Ground costs on 1D structures: c(x, y) = h(x - y) with h convex.

Any convex ``h`` makes the monotone (sorted) coupling optimal on the line, so
the 1D solvers accept an arbitrary convex callable. ``h`` receives an array of
differences and must use operations of that array's library (plain Python
operators such as ``abs`` and ``**`` work for numpy, torch and jax alike).
Convexity is the caller's responsibility: it is checked only on the CPU, outside
transformations such as ``jax.jit``.

Gap functionals. On the line the monotone coupling is optimal for every
convex cost, so a 1D quantity may be any functional of that coupling. An
object with a method ``reduce_gaps(nx, parts)`` is accepted wherever a cost is
(``solve_line``, ``LineSolver``, the ``cost`` argument of the sliced
functions): the solver calls it with the backend ``nx`` and the parts
``[(mass, gap), ...]`` of the coupling (matched quantile differences
``gap`` (..., k) and their masses (..., k), (k,) or None for uniform) and uses
the returned array (...,) as the value of each 1D problem. :class:`Orlicz`
(the Orlicz-Wasserstein norm) is the built-in example; see
:class:`sliced_transport.protocols.GapFunctional`. The circle solver takes
convex costs only, since its optimal cut depends on the cost.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable

import numpy as np

from .backends import get_backend

__all__ = [
    "Convex", "ExpN", "HuberN", "Orlicz", "Power", "PowerN", "as_convex_cost", "as_cost",
]


def _safe_power(value, q):
    """``value ** q`` of a nonnegative value, with gradient 0 (not NaN) where the value is 0."""
    if q == 1.0:
        return value
    pos = value > 0.0
    nx = get_backend(value)
    out = nx.where(pos, nx.where(pos, value, 0.0 * value + 1.0) ** q, 0.0 * value)
    return nx.astype(out, nx.dtype(value))


def _root(value, p):
    return _safe_power(value, 1.0 / float(p))


class Power:
    """``h(z) = |z|^p``, ``p >= 1``.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> u, v = np.array([0.0, 1.0]), np.array([2.0, 4.0])
    >>> float(st.solve_line(u, v, cost=st.Power(3)).cost)                    # (2^3 + 3^3) / 2
    17.5
    """

    def __init__(self, p: float = 2.0):
        if p is None or isinstance(p, (str, list, tuple)) or callable(p):
            hint = "; give a cost function as cost=" if callable(p) else ""
            raise TypeError(f"p must be a number, got {p!r}{hint}")
        if not (p >= 1 and math.isfinite(p)):
            raise ValueError(f"p must be finite and >= 1 for a convex cost, got {p}")
        self.p = float(p)

    def __call__(self, z):
        if self.p == 2.0:
            return z * z
        size = get_backend(z).abs(z)
        if self.p == 1.0:
            return size
        return size * (z * z) if self.p == 3.0 else size ** self.p

    def __repr__(self):
        return f"Power(p={self.p:g})"


class Convex:
    """User-defined convex h, e.g. ``Convex(lambda z: torch.log(torch.cosh(z)))``.

    On the CPU, convexity is checked on a grid that covers the differences. On a GPU it is checked after
    ``check_values(True)`` only, and inside ``jax.jit`` and similar transformations never.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> u, v = np.array([0.0, 1.0]), np.array([2.0, 4.0])
    >>> h = st.Convex(lambda z: np.abs(z) + z**2)
    >>> float(st.solve_line(u, v, cost=h).cost)                              # (6 + 12) / 2
    9.0
    """

    def __init__(self, h: Callable, name: str | None = None):
        self.h = h
        self.name = name or getattr(h, "__name__", "h")

    def __call__(self, z):
        nx = get_backend(z)
        if math.prod(z.shape) and nx.can_check(z) and nx.can_check(nx.stop_gradient(z)):
            self._check(nx, z)
        return self.h(z)

    def check_even(self, nx, like):
        """Refuse h when ``h(-z)`` differs from ``h(z)``: on the circle, the cost depends on the arc length only."""
        z = nx.asarray(np.linspace(0, 0.5, 33), like=like)
        try:
            h, g = (np.asarray(nx.to_numpy(nx.stop_gradient(self.h(s * z)))) for s in (1, -1))
        except (TypeError, ValueError, IndexError, RuntimeError):
            return
        rtol = 1e-6 if h.dtype == np.float64 else 1e-4
        if h.shape == g.shape == (33,) and not np.allclose(h, g, rtol=rtol, atol=1e-2 * rtol**1.5, equal_nan=True):
            raise ValueError(f"on the circle the cost h must satisfy h(-z) = h(z), but {self.name} does not")

    def _check(self, nx, z):
        """Refuse h when its value at the middle of two grid points is above the average of their values."""
        largest = float(abs(nx.stop_gradient(z)).max())
        if not (largest > 0 and math.isfinite(largest)):
            return
        try:
            grid = nx.asarray(np.linspace(-largest, largest, 65), like=z)
            h = np.asarray(nx.to_numpy(nx.stop_gradient(self.h(grid))))
        except (TypeError, ValueError, IndexError, RuntimeError):
            return
        if h.shape != (65,) or not np.isfinite(h).all():
            if np.isnan(h).any() and np.isnan(np.asarray(nx.to_numpy(nx.stop_gradient(self.h(z))))).any():
                raise ValueError(f"the cost h returns NaN: {self.name} is called on the differences x - y, which can "
                                 "be negative, so write it with abs(z)")
            return
        excess = h[1:-1] - (h[2:] + h[:-2]) / 2
        rounding = 16 * float(np.finfo(h.dtype).eps) if h.dtype.kind == "f" else 0.0
        if excess.max() > (1e-6 if h.dtype == np.float64 else 1e-4) * np.abs(h).max() + rounding:
            raise ValueError(f"the cost h must be convex, but {self.name} is not: matching the points in order would "
                             "not be optimal")

    def __repr__(self):
        return f"Convex({self.name})"


def as_cost(cost) -> Callable:
    """Normalize ``cost``: a number p means ``Power(p)``; a callable is used as h.

    Parameters
    ----------
    cost : float, Power, Convex, gap functional or callable
        A number p >= 1 gives ``Power(p)``, i.e. ``h(z) = |z|^p``; a gap
        functional (an object with ``reduce_gaps``, e.g. :class:`Orlicz`) is
        returned as is; another callable is wrapped in :class:`Convex`.

    Returns
    -------
    Power, Convex or gap functional
    """
    if isinstance(cost, type):
        raise TypeError(f"cost must be a number, a function h(z) or an object such as st.Orlicz(), got {cost!r}")
    if isinstance(cost, (Power, Convex)) or hasattr(cost, "reduce_gaps"):
        return cost
    if isinstance(cost, numbers.Real):
        return Power(cost)
    if callable(cost):
        return Convex(cost)
    raise TypeError(f"cost must be a number, a convex function h(z) or an object such as st.Orlicz(), got {cost!r}")


def as_convex_cost(cost, where: str) -> Callable:
    """:func:`as_cost` for solvers that need a convex h: gap functionals are rejected."""
    h = as_cost(cost)
    if hasattr(h, "reduce_gaps"):
        raise TypeError(f"{where} needs a convex cost h(z); {h!r} is a functional of the monotone coupling "
                        "and is only defined on the line")
    return h


class PowerN:
    """N-function ``phi(t) = t^p``, ``p >= 1``: the Orlicz norm is the p-Wasserstein distance."""

    def __init__(self, p: float = 2.0):
        self.p = Power(p).p
        self.inverse_at_one = 1.0

    def __call__(self, t):
        return t if self.p == 1.0 else t ** self.p

    def derivative(self, t):
        return t * 0.0 + 1.0 if self.p == 1.0 else self.p * t ** (self.p - 1.0)

    def __repr__(self):
        return f"PowerN(p={self.p:g})"


class ExpN:
    """N-function ``phi(t) = exp(t^p) - 1``, ``p >= 1`` (``p = 2``: sub-Gaussian, ``p = 1``: sub-exponential)."""

    def __init__(self, p: float = 2.0):
        self.p = Power(p).p
        self.inverse_at_one = math.log(2.0) ** (1.0 / self.p)

    def __call__(self, t):
        return self._exp(t) - 1.0

    def derivative(self, t):
        e = self._exp(t)
        return e if self.p == 1.0 else e * self.p * t ** (self.p - 1.0)

    def _exp(self, t):
        return get_backend(t).exp(t if self.p == 1.0 else t ** self.p)

    def __repr__(self):
        return f"ExpN(p={self.p:g})"


class HuberN:
    r"""Huber function ``phi(t) = h(t) / h(1)``: quadratic up to ``delta``, linear beyond.

    Here ``h(t) = t^2 / 2`` for ``t <= delta`` and ``h(t) = delta (t - delta / 2)`` for ``t > delta``. The scaling
    gives ``phi(1) = 1``, so the Orlicz norm goes from ``W_1`` (``delta`` close to 0) to ``W_2`` (large ``delta``).
    In between, a few outliers count less than in ``W_2``. The threshold applies to ``t = |x - y| / W_phi``, the
    displacement divided by the norm itself, so ``delta`` has no unit and the distance keeps the unit of the data.

    Parameters
    ----------
    delta : float
        Threshold between the two regimes, > 0 (default 1).
    """

    def __init__(self, delta: float = 1.0):
        if not (delta > 0 and math.isfinite(delta)):
            raise ValueError(f"delta must be positive and finite, got {delta}")
        self.delta = float(delta)
        m = min(self.delta, 1.0)
        self._scale = 1.0 / (m * (1.0 - 0.5 * m))
        self.inverse_at_one = 1.0

    def _low(self, t):
        return get_backend(t).where(t <= self.delta, t, t * 0.0 + self.delta)

    def __call__(self, t):
        low = self._low(t)
        return self._scale * low * (t - 0.5 * low)

    def derivative(self, t):
        return self._scale * self._low(t)

    def __repr__(self):
        return f"HuberN(delta={self.delta:g})"


def _inverse_at_one(phi) -> float:
    """``phi^{-1}(1)`` of an increasing phi with phi(0) = 0, by bisection on numpy floats."""
    def f(x):
        return float(np.asarray(phi(np.asarray([x], dtype=np.float64))).reshape(-1)[0])

    try:
        lo, hi = 0.0, 1.0
        while f(hi) < 1.0:
            lo, hi = hi, 2.0 * hi
            if hi > 1e300:
                raise ValueError("phi never reaches 1")
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(mid) < 1.0 else (lo, mid)
    except Exception as err:
        raise ValueError("could not evaluate phi on a numpy array to find phi^{-1}(1); pass inverse_at_one "
                         f"explicitly ({type(err).__name__}: {err})") from err
    return hi


class Orlicz:
    r"""Cost for ``cost=``: the value of a projection is its Orlicz-Wasserstein distance.

    This is ``W_p`` with a convex function ``phi`` in place of ``t^p``.

    For an N-function ``phi`` (convex, increasing, ``phi(0) = 0``) the
    Orlicz-Wasserstein distance between probability measures is the
    Luxemburg norm of the optimal displacement,

    .. math:: \mathrm{W}_\phi(\mu, \nu) = \inf\{\lambda > 0 :
              \inf_{\pi \in \Pi(\mu, \nu)} \int \phi(|x - y| / \lambda)\, d\pi \le 1\}.

    On the line the monotone coupling is optimal for every ``lambda``, so
    ``W_phi`` is the root in ``lambda`` of
    ``F(lambda) = sum_k w_k phi(g_k / lambda) = 1`` over the entries (mass
    ``w_k``, gap ``g_k``) of that coupling (masses normalized to sum to one).
    The root is found by a fixed number of bisection steps from the bracket
    ``[mean(g), max(g)] / phi^{-1}(1)``, all 1D problems of the batch at once.
    With ``phi(t) = t^p`` the value is ``W_p``.

    Parameters
    ----------
    phi : callable, optional
        N-function applied to nonnegative arrays, written with operations of
        the array's library (as a convex cost h). Default :class:`ExpN` (2),
        ``exp(t^2) - 1``. A ``derivative`` attribute (``phi'``) is used for
        the gradient if present.
    inverse_at_one : float, optional
        ``phi^{-1}(1)``. Default: ``phi.inverse_at_one`` if present, else found
        numerically by evaluating ``phi`` on numpy floats.
    power : float
        The value of each 1D problem is ``W_phi ** power`` (default 1). The
        sliced Orlicz-Wasserstein distance of order p averages
        ``W_phi ** p`` over the projections.
    n_iter : int
        Bisection steps, at least 10 (static, so the solver stays jit-safe). Each step
        halves the bracket; one Newton step follows.

    Notes
    -----
    Gradients: the bisection runs on detached values; the result is
    ``lambda_0 - (F(lambda_0) - 1) / F'(lambda_0)`` with ``F`` differentiable
    in the points and the weights and ``F'`` a constant. This is one Newton
    step. ``F'``
    uses ``phi.derivative`` when available and a central difference in
    ``lambda`` otherwise. The value is 0, with zero gradient, when the two
    measures are equal.

    References
    ----------
    B. T. Tran, K. Nguyen. Sliced Orlicz-Wasserstein. arXiv:2609.32847, 2026.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> u, v = np.array([0.0, 1.0, 3.0]), np.array([0.5, 2.0, 2.5])
    >>> w2 = st.solve_line(u, v, cost=st.Orlicz(st.costs.PowerN(2))).cost       # W_2
    >>> sub_gaussian = st.solve_line(u, v, cost=st.Orlicz()).cost               # phi = exp(t^2) - 1
    """

    def __init__(self, phi: Callable | None = None, *, inverse_at_one: float | None = None, power: float = 1.0,
                 n_iter: int = 60):
        self.phi = ExpN(2.0) if phi is None else phi
        if not callable(self.phi):
            raise TypeError(f"phi must be a callable N-function, got {type(phi)!r}")
        if inverse_at_one is None:
            inverse_at_one = getattr(self.phi, "inverse_at_one", None)
        self.inverse_at_one = float(_inverse_at_one(self.phi) if inverse_at_one is None else inverse_at_one)
        try:
            y = np.asarray(self.phi(np.linspace(0.0, self.inverse_at_one, 5)), np.float64)
        except Exception:
            y = None
        if y is not None and y.shape == (5,) and np.isfinite(y).all() and (
                abs(y[0]) > 1e-6 or abs(y[-1] - 1) > 1e-3 or (y[1:-1] > (y[2:] + y[:-2]) / 2 + 1e-6).any()):
            raise ValueError("phi must be convex with phi(0) = 0 and phi(inverse_at_one) = 1, for example "
                             f"lambda t: np.expm1(t**2); got phi(0) = {y[0]:.3g} and phi({self.inverse_at_one:.3g}) = "
                             f"{y[-1]:.3g}")
        if not self.inverse_at_one > 0:
            raise ValueError(f"inverse_at_one must be > 0, got {inverse_at_one}")
        if not power > 0 or int(n_iter) < 10:
            raise ValueError(f"power must be > 0 and n_iter >= 10, got {power}, {n_iter}")
        self.power = float(power)
        self.n_iter = int(n_iter)

    @staticmethod
    def _moment(nx, fn, parts, scale):
        """``sum_k w_k fn(g_k / scale)`` over all parts, shape (...,)."""
        out = 0.0
        for mass, gap in parts:
            values = fn(gap / scale[..., None])
            out = out + (nx.mean(values) if mass is None else nx.sum(mass * values))
        return out

    def _bisect(self, nx, parts):
        """Largest gap and root of F(lambda) = 1, bracketed by ``[mean(g), max(g)] / phi^{-1}(1)``."""
        ones = parts[0][1][..., 0] * 0.0 + 1.0
        mean = self._moment(nx, lambda t: t, parts, ones)
        top = mean
        for _, gap in parts:
            top = nx.maximum(top, nx.amax(gap))

        def body(_, bracket):
            lo, hi = bracket
            mid = 0.5 * (lo + hi)
            below = self._moment(nx, self.phi, parts, mid) < 1.0
            return nx.where(below, lo, mid), nx.where(below, mid, hi)

        tiny = ones * nx.finfo_tiny(mean)
        lo = nx.maximum(mean * ((1.0 - 1e-6) / self.inverse_at_one), tiny)
        hi = nx.maximum(top * ((1.0 + 1e-6) / self.inverse_at_one), tiny)
        return top, nx.fori_loop(self.n_iter, body, (lo, hi))[1]

    def _slope(self, nx, parts, scale):
        """``-lambda F'(lambda)`` at lambda = ``scale``, from ``phi.derivative`` or a central difference."""
        dphi = getattr(self.phi, "derivative", None)
        if dphi is not None:
            return self._moment(nx, lambda t: t * dphi(t), parts, scale)
        h = nx.finfo_eps(scale) ** (1.0 / 3.0)
        return (self._moment(nx, self.phi, parts, scale * (1.0 - h))
                - self._moment(nx, self.phi, parts, scale * (1.0 + h))) / (2.0 * h)

    def reduce_gaps(self, nx, parts):
        """``W_phi ** power`` of each 1D problem from the parts of its monotone coupling (see the class docstring)."""
        const = nx.stop_gradient
        if parts[0][0] is None:
            parts = [(None, nx.abs(gap)) for _, gap in parts]
        else:
            total = sum(nx.sum(mass)[..., None] for mass, _ in parts)
            total = nx.where(total > 0.0, total, 1.0)
            parts = [(mass / total, nx.abs(gap)) for mass, gap in parts]
        fixed = [(None, const(gap)) if mass is None else
                 (const(mass), nx.where(mass > 0.0, const(gap), 0.0 * const(gap))) for mass, gap in parts]

        top, root = self._bisect(nx, fixed)
        root = const(nx.where(top > 0.0, root, 0.0 * root + 1.0))
        slope = self._slope(nx, fixed, root)
        slope = const(nx.where(slope > 0.0, slope, slope * 0.0 + 1.0))
        if parts[0][0] is not None:
            finite = [self.phi(const(gap) / root[..., None]) < math.inf if nx.tracks_gradient(mass)
                      else const(mass) > 0.0 for mass, gap in parts]
            parts = [(mass, nx.where(const(mass) > 0.0, gap, nx.where(ok, const(gap), 0.0 * const(gap))))
                     for (mass, gap), ok in zip(parts, finite)]
        value = root + root / slope * (self._moment(nx, self.phi, parts, root) - 1.0)
        return _safe_power(value, self.power)

    def __repr__(self):
        return f"Orlicz(phi={self.phi!r}, power={self.power:g})"
