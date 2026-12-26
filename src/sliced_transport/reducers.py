# SPDX-License-Identifier: MIT
"""Reducers: combine the L per-projection costs into one value.

A reducer maps costs of shape (..., L) to a value of shape (...,), and exposes
``weights(costs)`` (..., L): nonnegative projection weights summing to 1 with
value = sum(weights * costs). The sliced plan averages the per-projection 1D plans
with these weights (without gradient).

- ``Mean()``: every projection counts the same (sliced Wasserstein);
- ``Max()``, ``Min()``, ``SmallestK(k)``: the largest, the smallest, the k smallest costs;
- ``Softmax(temperature)``: larger costs weigh more (energy-based sliced Wasserstein);
- ``Softmin(temperature)``: smaller costs weigh more.

The softmax reducers are not scale invariant: multiplying the costs by ``s``
is the same as dividing the temperature by ``s``. A temperature of the order
of the mean projection cost gives weights that neither collapse onto one projection nor
stay uniform.

``as_reducer`` accepts a reducer object or one of "mean", "max", "min",
"softmax", "softmin" (the softmax reducers with temperature 1).
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from ._options import positive_int
from .backends import get_backend
from .solvers._common import _check_object, _iota

__all__ = [
    "Max", "Mean", "Min", "Reducer", "SmallestK", "Softmax", "Softmin", "as_reducer",
]

Array = Any


@runtime_checkable
class Reducer(Protocol):
    """Combination of per-projection costs ``(..., L)`` into a value ``(...,)``.

    ``weights(costs)`` returns nonnegative projection weights ``(..., L)`` summing to
    one with ``__call__(costs) == sum(weights(costs) * costs)``. Write both
    with backend ops (``nx = get_backend(costs)``) over the last axis so the
    reducer works on every backend and for batched costs.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> reducer, costs = st.SmallestK(2), np.array([5.0, 1.0, 3.0])
    >>> isinstance(reducer, st.Reducer)
    True
    >>> float(reducer(costs)), float((reducer.weights(costs) * costs).sum())
    (2.0, 2.0)
    """

    def __call__(self, costs: Array, /) -> Array:
        """Reduced value of shape ``costs.shape[:-1]``."""
        ...

    def weights(self, costs: Array) -> Array:
        """Projection weights of the same shape as ``costs``."""
        ...


def _check_temperature(temperature):
    try:
        value = float(temperature)
    except (TypeError, ValueError) as error:
        raise TypeError("temperature must be one number, computed outside jax.jit") from error
    if not value > 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    return value


def _one_hot(nx, k, like):
    """One-hot of index ``k`` (...,) over the last axis of ``like`` (..., L), in ``like``'s dtype."""
    k = k[..., None]
    return nx.astype(_iota(nx, like.shape[-1], k) == k, nx.dtype(like))


class Mean:
    """Average over projections.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> distance = st.Sliced(st.Linear(), st.Mean(), p=1)
    >>> X, Y = np.zeros((1, 2)), np.array([[3.0, 4.0]])
    >>> float(distance(X, Y, theta=np.eye(2)))                               # (3 + 4) / 2
    3.5
    """

    def __call__(self, costs):
        """Mean of ``costs`` over the last axis."""
        return get_backend(costs).mean(costs)

    def weights(self, costs):
        """Uniform weights ``1 / L``."""
        nx = get_backend(costs)
        L = costs.shape[-1]
        return nx.full(tuple(costs.shape), 1.0 / L, like=nx.stop_gradient(costs))

    def __repr__(self):
        return "Mean()"


class Max:
    """Maximum over projections (first maximizer on ties).

    References
    ----------
    I. Deshpande et al. Max-sliced Wasserstein distance and its use for GANs. CVPR 2019.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> costs = np.array([1.0, 6.0, 2.0])                                    # one per projection
    >>> float(st.Max()(costs)), st.Max().weights(costs).tolist()
    (6.0, [0.0, 1.0, 0.0])
    """

    def __call__(self, costs):
        """Largest cost; the gradient flows to the maximal projection."""
        nx = get_backend(costs)
        return nx.take(costs, nx.argmax(nx.stop_gradient(costs))[..., None])[..., 0]

    def weights(self, costs):
        """One-hot at the first maximizer."""
        nx = get_backend(costs)
        c = nx.stop_gradient(costs)
        return _one_hot(nx, nx.argmax(c), c)

    def __repr__(self):
        return "Max()"


class Min:
    """Minimum over projections (first minimizer on ties).

    The cheapest projection, as in min-sliced (SWGG-style) plans, where the projection
    whose plan has the lowest cost is selected.

    References
    ----------
    G. Mahey, L. Chapel, G. Gasso, C. Bonet, N. Courty. Fast optimal transport through sliced generalized
    Wasserstein geodesics. NeurIPS 2023, arXiv:2307.01770.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.random.default_rng(1).normal(size=(2, 50, 3))
    >>> distance = st.Lifted(st.Linear(), st.Min(), "euclidean")             # Min-SWGG
    >>> bool(np.isclose(distance(X, Y, rng=0), st.min_swgg(X, Y, rng=0)))
    True
    """

    def __call__(self, costs):
        """Smallest cost; the gradient flows to the minimal projection."""
        nx = get_backend(costs)
        return nx.take(costs, nx.argmin(nx.stop_gradient(costs))[..., None])[..., 0]

    def weights(self, costs):
        """One-hot at the first minimizer."""
        nx = get_backend(costs)
        c = nx.stop_gradient(costs)
        return _one_hot(nx, nx.argmin(c), c)

    def __repr__(self):
        return "Min()"


class SmallestK:
    """Average of the k smallest projections (first ones on ties); ``k=1`` is :class:`Min`.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> costs = np.array([1.0, 6.0, 2.0])
    >>> float(st.SmallestK(2)(costs)), st.SmallestK(2).weights(costs).tolist()
    (1.5, [0.5, 0.0, 0.5])
    """

    def __init__(self, k: int):
        self.k = positive_int(k, "k")

    def _order(self, nx, costs):
        """Projections by increasing cost."""
        if self.k > costs.shape[-1]:
            raise ValueError(f"k={self.k} exceeds the number of projections {costs.shape[-1]}")
        return nx.argsort(nx.stop_gradient(costs))

    def __call__(self, costs):
        """Mean of the k smallest costs; the gradient flows to those projections."""
        nx = get_backend(costs)
        return nx.mean(nx.take(costs, self._order(nx, costs)[..., :self.k]))

    def weights(self, costs):
        """``1 / k`` at the k smallest costs, 0 elsewhere."""
        nx = get_backend(costs)
        return nx.astype(nx.argsort(self._order(nx, costs)) < self.k, nx.dtype(costs)) / self.k

    def __repr__(self):
        return f"SmallestK(k={self.k})"


class Softmax:
    """Weights ``softmax(costs / temperature)``, as in energy-based SW (EBSW): larger costs weigh more.

    Parameters
    ----------
    temperature : float
        Softmax temperature, > 0, a constant without gradient. The default 1.0 is the EBSW weighting of
        Nguyen et al. The weights depend on the scale of the costs (scaling the
        costs by ``s`` is the same as dividing the temperature by ``s``); a
        temperature of the order of the mean projection cost is a scale-free choice.
        Small temperatures approach :class:`Max`, large ones :class:`Mean`.

    Notes
    -----
    The value is ``sum(weights * costs)``. Gradients flow through the weights as well as through the costs; those of
    :class:`Softmin` flow through the costs only.

    References
    ----------
    K. Nguyen, N. Ho. Energy-based sliced Wasserstein distance. NeurIPS 2023.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> costs = np.log([1.0, 3.0])
    >>> np.round(st.Softmax().weights(costs), 3).tolist()
    [0.25, 0.75]
    >>> np.round(st.Softmax(temperature=100.0).weights(costs), 2).tolist()
    [0.5, 0.5]
    """

    def __init__(self, temperature: float = 1.0):
        self.temperature = _check_temperature(temperature)

    def __call__(self, costs):
        """``sum(softmax(costs / temperature) * costs)`` over the last axis (differentiable weights)."""
        nx = get_backend(costs)
        return nx.sum(nx.softmax(costs / self.temperature) * costs)

    def weights(self, costs):
        """``softmax(costs / temperature)`` (without gradient)."""
        nx = get_backend(costs)
        return nx.stop_gradient(nx.softmax(costs / self.temperature))

    def __repr__(self):
        return f"Softmax(temperature={self.temperature:g})"


class Softmin:
    """Weights ``softmax(-costs / temperature)``: cheaper projections weigh more.

    Parameters
    ----------
    temperature : float
        Softmax temperature, > 0, a constant without gradient. Small temperatures approach :class:`Min`,
        large ones :class:`Mean`. As for :class:`Softmax`, the weights depend on
        the scale of the costs; a temperature of the order of the mean projection
        cost is a scale-free choice.

    Notes
    -----
    The value is ``sum(weights * costs)`` and the weights carry no gradient
    (gradients flow through the costs only). This is the softmin projection
    weighting of the sliced-regularized OT reference plan.

    References
    ----------
    X. Liu, R. Díaz Martín, Y. Bai, A. Shahbazi, M. Thorpe, A. Aldroubi, S. Kolouri. Expected sliced
    transport plans. ICLR 2025, arXiv:2410.12176.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> costs = np.log([1.0, 9.0])
    >>> np.round(st.Softmin().weights(costs), 3).tolist()
    [0.9, 0.1]
    >>> np.round(st.Softmin(temperature=2.0).weights(costs), 3).tolist()
    [0.75, 0.25]
    """

    def __init__(self, temperature: float = 1.0):
        self.temperature = _check_temperature(temperature)

    def __call__(self, costs):
        """``sum(weights * costs)`` over the last axis, weights without gradient."""
        nx = get_backend(costs)
        return nx.sum(self.weights(costs) * costs)

    def weights(self, costs):
        """``softmax(-costs / temperature)`` (without gradient)."""
        nx = get_backend(costs)
        return nx.stop_gradient(nx.softmax(-costs / self.temperature))

    def __repr__(self):
        return f"Softmin(temperature={self.temperature:g})"


_NAMED = {"mean": Mean, "max": Max, "min": Min, "softmax": Softmax, "softmin": Softmin}


def as_reducer(reduce) -> Reducer:
    """Normalize ``reduce``: a name or an object with ``__call__`` and ``weights``.

    Parameters
    ----------
    reduce : {"mean", "max", "min", "softmax", "softmin"} or Reducer
        A name selects the reducer with its default parameters (temperature 1
        for "softmax" and "softmin").

    Returns
    -------
    Reducer
    """
    if isinstance(reduce, str):
        if reduce not in _NAMED:
            raise ValueError(f"reduce must be one of {sorted(_NAMED)} or a reducer object, got {reduce!r}")
        return _NAMED[reduce]()
    _check_object(reduce, "reduce", "st.Mean()")
    if callable(reduce) and hasattr(reduce, "weights"):
        return reduce
    raise TypeError(f"reduce must be a string or a reducer with __call__ and weights, got {type(reduce)!r}")
