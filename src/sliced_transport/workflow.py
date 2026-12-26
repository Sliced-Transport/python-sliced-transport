# SPDX-License-Identifier: MIT
r"""The workflow of the library in two classes: choose a projection and a reducer, then the sliced or lifted version.

- :class:`Sliced`: the projections are compared by the 1D costs of the projected points;
- :class:`Lifted`: the 1D plan of each projection is priced in the original space by a ground cost, so the result also
  has a transport plan.

The functions of :mod:`~sliced_transport.distances` are such combinations with the choices of a paper.
"""

from __future__ import annotations

import inspect
from typing import Any

from ._options import unknown_option
from .adaptive import as_auto
from .costs import Power, _root
from .metric import _check_exponent, sliced_cost, sliced_wasserstein
from .plan import lifted_sliced_ot
from .projections import Linear
from .reducers import as_reducer
from .solvers._common import _check_object

Array = Any

__all__ = ["Lifted", "Sliced"]


_OPTIONS = (set(inspect.signature(sliced_cost).parameters)
            - {"X", "Y", "a", "b", "projection", "reduce", "ground_cost", "n_projections"})


class _Workflow:
    def __init__(self, projection, reduce, p, n_projections, options):
        Power(p)
        self.projection = Linear() if projection is None else _check_object(projection, "projection", "st.Linear()")
        self.reduce = as_reducer(reduce)
        self._check_names(options, _OPTIONS | {"p", "ground_cost"})
        self.p, self.n_projections, self.options = p, n_projections, self._check_cost(p, options)

    def _check_names(self, options, accepted):
        for name in options:
            if name not in accepted:
                raise unknown_option(type(self).__name__, name, _OPTIONS | {"n_projections"})

    @staticmethod
    def _check_cost(p, options):
        """The options, with ``cost`` only when it is given and can be used."""
        if "p" in options:
            raise TypeError("p belongs to the constructor, e.g. st.Sliced(p=1)")
        if options.get("cost") is None:
            return {name: value for name, value in options.items() if name != "cost"}
        if p != 2:
            raise ValueError("give p= or cost=, not both")
        if options.get("solver") is not None:
            raise ValueError("cost= has no effect with solver=: give the cost to the solver")
        return options

    def _options_repr(self):
        options = {"n_projections": self.n_projections, **self.options}
        options = options if "cost" in options else {"p": self.p, **options}
        return ", ".join(f"{name}={value!r}" for name, value in options.items())

    def _call(self, X, Y, a, b, kw, **fixed):
        self._check_names(kw, _OPTIONS | {"n_projections", "p"})
        kw = self._check_cost(self.p, {"n_projections": self.n_projections, **self.options, **kw})
        if "cost" in kw:
            return sliced_cost(X, Y, a, b, projection=self.projection, reduce=self.reduce, **fixed, **kw)
        return sliced_wasserstein(X, Y, a, b, p=self.p, projection=self.projection, reduce=self.reduce, **fixed, **kw)


class Sliced(_Workflow):
    """Sliced distance made of a projection and a reducer.

    The value is ``reduce_l( OT_p(P_l # mu, P_l # nu) )^(1/p)`` over the projections l, where ``OT_p`` is the exact 1D
    optimal transport cost ``|u - v|^p`` of the projected measures.

    Parameters
    ----------
    projection : projection, optional
        :class:`~sliced_transport.Linear` by default; see :mod:`~sliced_transport.projections`.
    reduce : {"mean", "max", "min", "softmax", "softmin"} or reducer
        How the projections are combined.
    p : float
        Exponent, at least 1.
    n_projections : int or "auto"
        Number of projections. ``"auto"`` needs ``reduce="mean"``.
    **options
        Other arguments of :func:`~sliced_transport.sliced_cost`, such as ``sampler`` or ``chunk_size``. With ``cost``,
        a convex function h(z) of the difference or an :class:`~sliced_transport.Orlicz` norm replaces ``|z|^p``, and
        the value is ``reduce_l( OT_h(P_l # mu, P_l # nu) )``, without a root.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.random.default_rng(0).normal(size=(2, 100, 3))
    >>> distance = st.Sliced(st.Linear(), st.Mean())
    >>> value = distance(X, Y, rng=0)                     # the sliced Wasserstein distance
    """

    def __init__(self, projection=None, reduce="mean", *, p: float = 2, n_projections=100, **options):
        self._no_ground_cost(options)
        super().__init__(projection, reduce, p, n_projections, options)

    @staticmethod
    def _no_ground_cost(options):
        if options.get("ground_cost") is not None:
            raise TypeError("Sliced compares the projected points and takes no ground cost; "
                            "use Lifted(projection, reduce, ground_cost)")

    def __call__(self, X: Array, Y: Array, a: Array | None = None, b: Array | None = None, **kw) -> Array:
        """Distance between (X, a) and (Y, b); ``rng`` or ``theta`` set the projections of this call."""
        self._no_ground_cost(kw)
        return self._call(X, Y, a, b, kw)

    def __repr__(self):
        return f"Sliced({self.projection!r}, {self.reduce!r}, {self._options_repr()})"


class Lifted(_Workflow):
    """Lifted sliced distance made of a projection, a reducer and a ground cost.

    The optimal 1D plan ``P_l`` of each projection matches the original points and is priced by the ground cost c. The
    value is ``reduce_l( sum_ij P_l[i, j] c(X_i, Y_j) )^(1/p)``, an upper bound of the optimal transport distance
    unless ``solver`` or ``quantile`` changes the weights of the points. With ``return_plan=True``, the value is that
    of the returned plan. It is the same, except for :class:`~sliced_transport.UnbalancedLineSolver` with a
    reducer that averages: the price of the changed mass is lower for the average plan than on average. Its gradient
    holds the weights of the projections fixed, also for ``"softmax"``.

    Parameters
    ----------
    projection : projection or None
        None is :class:`~sliced_transport.Linear`.
    reduce : {"min", "mean", "softmin", ...} or reducer
        ``"min"`` keeps the plan of the cheapest projection, ``"mean"`` averages the plans.
    ground_cost : {"euclidean", "sphere_geodesic"} or callable c(x, y)
        Cost in the original space, already raised to the power p; see :mod:`~sliced_transport.lifted`. The names
        use the exponent ``p``.
    p, n_projections, **options
        As in :class:`Sliced`.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.random.default_rng(0).normal(size=(2, 100, 3))
    >>> distance = st.Lifted(st.Linear(), st.Min(), "euclidean")
    >>> value, plan = distance(X, Y, rng=0, return_plan=True)     # Min-SWGG
    """

    def __init__(self, projection, reduce, ground_cost, *, p: float = 2, n_projections=100, **options):
        super().__init__(projection, reduce, p, n_projections, options)
        if ground_cost is None:
            raise ValueError("the lifted version needs a ground cost, e.g. 'euclidean'; without one, use Sliced")
        if "cost" not in self.options:
            _check_exponent(p, options.get("solver"), ground_cost)
        self.ground_cost = ground_cost

    def __call__(self, X: Array, Y: Array, a: Array | None = None, b: Array | None = None, *,
                 return_plan: bool = False, **kw):
        """Distance between (X, a) and (Y, b), or ``(distance, SlicedPlan)`` with ``return_plan=True``."""
        if not return_plan:
            return self._call(X, Y, a, b, kw, ground_cost=self.ground_cost)
        self._check_names(kw, _OPTIONS | {"n_projections", "p"})
        kw = self._check_cost(self.p, {"n_projections": self.n_projections, **self.options, **kw})
        if kw.get("theta") is None and as_auto(kw["n_projections"]) is not None:
            raise ValueError("return_plan=True needs a fixed number of projections "
                             "(estimate_n_projections(X, Y).n_projections suggests one)")
        if kw.pop("split_mean", "auto") not in (False, "auto"):
            raise ValueError("split_mean applies to the sliced version only: a lifted cost has no mean split")
        custom = "cost" in kw
        if not custom:
            _check_exponent(self.p, kw.get("solver"), self.ground_cost)
            kw["cost"] = self.p
        value, plan = lifted_sliced_ot(X, Y, a, b, ground_cost=self.ground_cost, projection=self.projection,
                                       reduce=self.reduce, **kw)
        return value if custom else _root(value, self.p), plan

    def __repr__(self):
        return f"Lifted({self.projection!r}, {self.reduce!r}, {self.ground_cost!r}, {self._options_repr()})"
