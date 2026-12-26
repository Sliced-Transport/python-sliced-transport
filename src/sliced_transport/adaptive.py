# SPDX-License-Identifier: MIT
r"""Choosing the number of projections of a Monte Carlo sliced cost from a target error.

With i.i.d. projections the sliced cost is a sample mean of the per-projection costs
:math:`c_1, ..., c_L`, so its error is governed by their standard deviation
:math:`s`: the half-width of the confidence interval of the mean is
:math:`z s / \sqrt{L}` with :math:`z` the normal quantile of the confidence
level. :class:`AutoProjections` states the tolerance, and

- ``n_projections="auto"`` (or an :class:`AutoProjections`) in
  :func:`~sliced_transport.sliced_cost`, :func:`~sliced_transport.sliced_cost_details`,
  :func:`~sliced_transport.sliced_wasserstein` and
  :func:`~sliced_transport.sliced_orlicz_wasserstein` draws projections in batches
  until the half-width is below the tolerance (all projections drawn are used);
- :func:`~sliced_transport.estimate_n_projections` returns the number
  suggested by a pilot batch, to be passed as a fixed ``n_projections``
  afterwards (e.g. inside ``jax.jit`` or a training loop).

The tolerance applies to the returned value. For a distance
:math:`v = m^{q}` (``q = 1 / p`` for the sliced p-Wasserstein distance, ``m``
the mean of the per-projection costs) the half-width is propagated by the delta
method: :math:`q\, m^{q - 1}` times the half-width of ``m``.

With ``sampler=SphereOrthogonal()`` the d directions of a block depend on each
other and the blocks are independent, so ``s`` and ``L`` are those of the means
over the blocks. At least 10 blocks are drawn. Depending on the data, the error can be
much smaller than with independent directions, or about the same.

The rule is the usual sequential one: the standard deviation is itself
estimated from the projections, so the realized coverage is close to, and for
small pilot batches below, the nominal confidence level (well below for fewer
than 10 projections). It can be lower when a
few directions have most of the cost, for example with a large p in high dimension: a
larger ``n_pilot`` or ``n_min`` helps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

__all__ = ["AutoProjections", "ProjectionEstimate"]


@dataclass(frozen=True)
class AutoProjections:
    """Tolerance for the automatic choice of the number of projections.

    Projections are added until ``half_width <= max(atol, rtol * |value|)``, where
    ``half_width`` is the half-width of the confidence interval of the
    returned value at level ``confidence``.

    Parameters
    ----------
    rtol : float
        Relative error of the returned value (default 0.05, i.e. 5%).
    atol : float
        Absolute error of the returned value (default 0: relative only).
        Needed when the value may be 0 up to noise, e.g. two samples of the
        same distribution, where a relative error is not attainable.
    confidence : float
        Confidence level in (0, 1) of the interval (default 0.95).
    n_min : int
        Size of the first batch, from which the standard deviation is first
        estimated (default 32). At least 10 blocks with orthogonal directions.
    n_max : int
        Largest number of projections (default 10000). A warning is raised
        when it is reached before the tolerance.
    power : float, optional
        The tolerance is on ``mean(costs) ** power``. Default: set by the
        function (1 for :func:`~sliced_transport.sliced_cost`, ``1 / p`` for
        the sliced Wasserstein distances).
    warn : bool
        Warn when ``n_max`` is reached before the tolerance.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.random.default_rng(1).normal(size=(2, 100, 3))
    >>> auto = st.AutoProjections(rtol=0.02)                                 # 2% instead of 5%
    >>> round(float(st.sliced_wasserstein(X, Y + 1, p=1, n_projections=auto, rng=0)), 2)
    0.98
    """

    rtol: float = 0.05
    atol: float = 0.0
    confidence: float = 0.95
    n_min: int = 32
    n_max: int = 10_000
    power: float | None = None
    warn: bool = True

    def __post_init__(self):
        if not (self.rtol >= 0 and self.atol >= 0 and (self.rtol > 0 or self.atol > 0)):
            raise ValueError(f"rtol and atol must be >= 0 and not both 0, got rtol={self.rtol}, atol={self.atol}")
        if not 0 < self.confidence < 1:
            raise ValueError(f"confidence must be in (0, 1), got {self.confidence}")
        if int(self.n_min) < 2 or int(self.n_max) < int(self.n_min):
            raise ValueError(f"need 2 <= n_min <= n_max, got n_min={self.n_min}, n_max={self.n_max}")
        if self.power is not None and not self.power > 0:
            raise ValueError(f"power must be > 0, got {self.power}")

    @property
    def z(self) -> float:
        """Two-sided normal quantile of the confidence level."""
        return NormalDist().inv_cdf(0.5 + 0.5 * self.confidence)

    def assess(self, costs) -> ProjectionEstimate:
        """Statistics of per-projection costs ``(..., L)`` (numpy) and the number of projections they call for.

        For batched costs the number is the largest over the batch, and the
        reported statistics are those of that batch item.
        """
        costs = np.asarray(costs, dtype=np.float64)
        L = costs.shape[-1]
        if L < 2:
            raise ValueError("at least two costs, one per projection, are needed to estimate their standard deviation")
        q = 1.0 if self.power is None else float(self.power)
        if not np.isfinite(costs).all():
            raise ValueError("some costs of the projections are not finite: check X, Y and the weights for NaN or inf")
        flat = costs.reshape(-1, L)
        mean = np.abs(flat.mean(-1))
        std = flat.std(-1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            tol = np.maximum(self.atol * np.where(mean > 0, mean ** (1.0 - q), 0.0), self.rtol * mean) / q
            need = np.where(std > 0, (self.z * std / tol) ** 2, 0.0)
        need = np.where(np.isnan(need), np.inf, need)
        k = int(np.argmax(need))
        m, s = float(mean[k]), float(std[k])
        half = self.z * s / math.sqrt(L)
        half_value = q * m ** (q - 1.0) * half if m > 0 else half ** q
        n = math.inf if not np.isfinite(need[k]) else max(2, math.ceil(need[k]))
        return ProjectionEstimate(n_projections=min(n, int(self.n_max)), n_required=n, n_used=L,
                                  value=m ** q, half_width=half_value, mean=m, std=s, converged=bool(n <= L))


@dataclass(frozen=True)
class ProjectionEstimate:
    """Result of :func:`~sliced_transport.estimate_n_projections`.

    Fields: ``n_projections``, the suggested number of projections (at
    least 32, at most ``n_max``, and whole blocks for orthogonal directions);
    ``n_required``, the number for the tolerance before these limits (``math.inf`` when
    the tolerance is not attainable, i.e. a relative tolerance at a value of
    0); ``n_used``, the number of projections drawn; ``value``
    and ``half_width``, the estimate and the half-width of its confidence
    interval from those projections; ``mean`` and ``std``, the mean and the
    standard deviation of the per-projection costs (with frames or orthogonal
    blocks, of their means over each of them); ``converged``, whether the
    ``n_used`` projections already meet the tolerance.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> estimate = st.AutoProjections(rtol=0.1).assess([1.0, 2.0, 3.0])   # costs of 3 projections
    >>> estimate.value, estimate.std, estimate.n_projections, estimate.converged
    (2.0, 1.0, 97, False)
    """

    n_projections: int
    n_required: float
    n_used: int
    value: float
    half_width: float
    mean: float
    std: float
    converged: bool


def as_auto(n_projections):
    """``"auto"`` or an :class:`AutoProjections` -> AutoProjections; an int -> None."""
    if isinstance(n_projections, AutoProjections):
        return n_projections
    if isinstance(n_projections, str):
        if n_projections != "auto":
            raise ValueError(f"n_projections must be an int, 'auto' or an AutoProjections, got {n_projections!r}")
        return AutoProjections()
    return None
