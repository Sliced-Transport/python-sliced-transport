# SPDX-License-Identifier: MIT
r"""Ready-to-use distances, named as in their papers.

Every function takes two point clouds ``(X, Y, a, b)`` (``spherical_sliced_wasserstein_uniform`` takes one) and returns
the distance (the p-th root is taken). Each one is
the workflow of the library, a projection, a reducer and the sliced or the lifted version, with the choices made:

=====================================  =====================================================================
Function                               Workflow
=====================================  =====================================================================
``sliced_wasserstein`` (SW)            ``Sliced(Linear(), Mean())``
``energy_based_sliced_wasserstein``    ``Sliced(Linear(), Softmax())``
``spherical_sliced_wasserstein``       ``Sliced(SphereToCircle(), Mean())``
``linear_spherical_sliced_ot``         ``Sliced(SphereToCircle(), Mean(), solver=LinearCircleSolver(p))``
``stereographic_sliced_wasserstein``   ``Sliced(Stereographic(), Mean())``
``convolution_sliced_wasserstein``     ``Sliced(Convolution(...), Mean())``
``sliced_orlicz_wasserstein``          ``Sliced(Linear(), Mean())`` with an Orlicz 1D cost
``min_swgg`` (Min-SWGG)                ``Lifted(Linear(), Min(), "euclidean")``
``expected_sliced_transport`` (EST)    ``Lifted(Linear(), Mean() or Softmin(), "euclidean")``
``max_sliced_wasserstein`` (Max-SW)    linear, with an optimized direction
``max_k_sliced_wasserstein``           linear, with k optimized orthogonal directions
``optimal_sliced_wasserstein`` (OSW)   linear, with an optimized slicing matrix
=====================================  =====================================================================
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from ._options import takes_options_of, user_line
from .backends import get_backend
from .costs import Orlicz, Power, _root
from .metric import _sample, _with_power, sliced_cost, sliced_wasserstein
from .optimal import max_k_sliced_wasserstein, max_sliced_wasserstein, optimal_sliced_wasserstein
from .projections import Convolution, Linear, SphereToCircle, Stereographic
from .reducers import Mean, Min, Softmax, Softmin
from .search import optimize_lifted_slice
from .solvers import LinearCircleSolver, semidiscrete_w2_uniform_circle
from .solvers._common import _as_float, _cast_like, _check_points, _unit_weights
from .workflow import Lifted, Sliced

Array = Any

__all__ = [
    "convolution_sliced_wasserstein",
    "energy_based_sliced_wasserstein",
    "expected_sliced_transport",
    "linear_spherical_sliced_ot",
    "max_k_sliced_wasserstein",
    "max_sliced_wasserstein",
    "min_swgg",
    "optimal_sliced_wasserstein",
    "sliced_orlicz_wasserstein",
    "sliced_wasserstein",
    "spherical_sliced_wasserstein",
    "spherical_sliced_wasserstein_uniform",
    "stereographic_sliced_wasserstein",
]


def _no_choices(name, kw, other):
    if "cost" in kw:
        raise TypeError(f"{name} takes p, not cost")
    fixed = [k for k in ("projection", "reduce", "solver", "ground_cost") if k in kw]
    if fixed:
        raise TypeError(f"{name} fixes {', '.join(fixed)}; to choose them, use {other}")


@takes_options_of(sliced_wasserstein, "projection", "split_mean")
def convolution_sliced_wasserstein(X: Array, Y: Array, a: Array | None = None, b: Array | None = None, *,
                                   layers="stride", activation=None, p: float = 2, **kw) -> Array:
    """Convolution sliced p-Wasserstein distance between two sets of images.

    Each projection maps an image to a number by a stack of convolutions with random
    kernels (:class:`~sliced_transport.projections.Convolution`), whose design
    is chosen from the image size unless ``layers`` is a list.

    Parameters
    ----------
    X, Y : arrays (n, c, h, w) and (m, c, h, w), or (n, h, w) and (m, h, w)
        Images, channels first.
    a, b : arrays (n,), (m,), optional
        Weights.
    layers, activation
        As in :class:`~sliced_transport.projections.Convolution`.
    p : float
        Order of the distance.
    **kw
        Other keyword arguments of :func:`~sliced_transport.sliced_wasserstein`
        (``n_projections``, ``rng``, ``reduce``, ``chunk_size``, ...).

    Returns
    -------
    array ()
        The distance, with the root ``1/p``. Differentiable.

    References
    ----------
    K. Nguyen, N. Ho. Revisiting Sliced Wasserstein on Images: From
    Vectorization to Convolution. NeurIPS 2022, arXiv:2204.01188.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> images = np.random.default_rng(1).random((20, 3, 16, 16))     # (n, channels, height, width)
    >>> X, Y = images[:12], images[12:] + 1
    >>> round(float(st.convolution_sliced_wasserstein(X, Y, rng=0)), 3)
    1.118
    """
    if "projection" in kw:
        raise TypeError("convolution_sliced_wasserstein builds its projection from layers and activation")
    if len(np.shape(X)) not in (3, 4) or len(np.shape(Y)) not in (3, 4):
        raise ValueError(f"X and Y must have shape (n, channels, height, width) or (n, height, width), got "
                         f"{tuple(np.shape(X))} and {tuple(np.shape(Y))}")
    if len(np.shape(X)) == 4 and np.shape(X)[-1] in (1, 3) and min(np.shape(X)[1:3]) > 4:
        warnings.warn(f"images are read as (n, channels, height, width), and shape {tuple(np.shape(X))} looks like "
                      "channels last: use X.transpose(0, 3, 1, 2), or permute in PyTorch", stacklevel=user_line())
    return sliced_wasserstein(X, Y, a, b, p=p, projection=Convolution(None, layers, activation=activation), **kw)


@takes_options_of(sliced_cost, "cost", "solver", "ground_cost", "split_mean")
def sliced_orlicz_wasserstein(X: Array, Y: Array, a: Array | None = None, b: Array | None = None, *, phi=None,
                              p: float = 2, inverse_at_one: float | None = None, n_iter: int = 60, **kw) -> Array:
    """Sliced Orlicz-Wasserstein distance ``(reduce(W_phi^p over projections))^(1/p)``.

    Each projection contributes the Orlicz-Wasserstein norm ``W_phi`` of the two
    projected measures (:class:`~sliced_transport.Orlicz`): the Luxemburg norm
    of the 1D optimal displacement for the N-function ``phi``. With
    ``phi(t) = t^q`` this is the sliced Wasserstein distance with ``W_q`` in
    each projection; ``phi(t) = exp(t^2) - 1`` (the default) weighs large
    displacements exponentially.

    Parameters
    ----------
    X, Y, a, b
        As in :func:`~sliced_transport.sliced_cost`.
    phi : callable, optional
        N-function (convex, increasing, ``phi(0) = 0``), e.g.
        :class:`~sliced_transport.costs.ExpN`,
        :class:`~sliced_transport.costs.HuberN` or
        :class:`~sliced_transport.costs.PowerN`. Default ``ExpN(2)``.
    p : float
        Order of the average over the projections (>= 1).
    inverse_at_one, n_iter
        Passed to :class:`~sliced_transport.Orlicz`.
    **kw
        Other keyword arguments of :func:`~sliced_transport.sliced_cost` (``n_projections``,
        ``theta``, ``sampler``, ``rng``, ``reduce``, ``chunk_size``, a
        projection onto the line). ``cost``, ``solver`` and ``ground_cost`` are
        not accepted.

    Returns
    -------
    array (...,)
        The distance, with the root ``1/p``.

    Notes
    -----
    For the per-projection norms use
    ``sliced_cost_details(X, Y, cost=Orlicz(phi)).costs``. Differentiable in
    the points, the weights and ``theta``; every backend, jit-safe.

    References
    ----------
    B. T. Tran, K. Nguyen. Sliced Orlicz-Wasserstein. arXiv:2609.32847, 2026.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.random.default_rng(1).normal(size=(2, 100, 3))
    >>> round(float(st.sliced_orlicz_wasserstein(X, Y + 1, rng=0)), 3)      # phi = exp(t^2) - 1
    1.353
    >>> round(float(st.sliced_orlicz_wasserstein(X, Y + 1, phi=st.costs.HuberN(0.5), rng=0)), 3)
    1.095
    """
    if "solver" in kw:
        raise TypeError("sliced_orlicz_wasserstein has its own 1D solver; for another one, use sliced_cost(solver=...)")
    bad = [k for k in ("cost", "ground_cost") if k in kw]
    if bad:
        raise TypeError(f"sliced_orlicz_wasserstein does not take {bad}; use sliced_cost(cost=Orlicz(...)) instead")
    power = 1.0 / Power(p).p
    out = sliced_cost(X, Y, a, b, cost=Orlicz(phi, inverse_at_one=inverse_at_one, power=p, n_iter=n_iter),
                      **_with_power(kw, power))
    return _root(out, p)


@takes_options_of(sliced_wasserstein, "projection", "reduce", "ground_cost", "cost", "solver", "split_mean")
def energy_based_sliced_wasserstein(X: Array, Y: Array, a: Array | None = None, b: Array | None = None, *,
                                    p: float = 2, temperature: float = 1.0, n_projections=100, rng=None, **kw) -> Array:
    """Energy-based sliced Wasserstein distance (EBSW): the projections with a larger cost weigh more.

    ``Sliced(Linear(), Softmax(temperature), p=p)``: projection weights ``softmax(costs / temperature)``
    sampled uniformly (the importance sampling estimator). The gradient includes that of the weights.

    Parameters
    ----------
    X, Y, a, b, p, n_projections, rng, **kw
        As in :func:`~sliced_transport.sliced_wasserstein`, with an integer ``n_projections``.
    temperature : float
        1 is the exponential energy of the paper; large values approach SW, small ones the largest projection.
        It is in the unit of the costs: ``float(sliced_cost(X, Y))`` is a good value for data in large or small units.

    Returns
    -------
    array (...,)
        The distance, with the root ``1/p``. Differentiable.

    References
    ----------
    K. Nguyen, N. Ho. Energy-based sliced Wasserstein distance. NeurIPS 2023, arXiv:2304.13586.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.zeros((1, 2)), np.array([[0.0, 2.0]])
    >>> round(float(st.energy_based_sliced_wasserstein(X, Y, rng=0)), 3)
    1.86
    >>> round(float(st.energy_based_sliced_wasserstein(X, Y, temperature=0.01, rng=0)), 3)
    1.999
    """
    _no_choices("energy_based_sliced_wasserstein", kw, "st.Sliced")
    return Sliced(Linear(), Softmax(temperature), p=p, n_projections=n_projections)(X, Y, a, b, rng=rng, **kw)


@takes_options_of(sliced_wasserstein, "projection", "reduce", "ground_cost", "cost", "solver", "quantile", "split_mean")
def spherical_sliced_wasserstein(X: Array, Y: Array, a: Array | None = None, b: Array | None = None, *, p: float = 2,
                                 n_projections=100, rng=None, **kw) -> Array:
    """Spherical sliced Wasserstein distance (SSW) between measures on the unit sphere.

    ``Sliced(SphereToCircle(), Mean(), p=p)``: the points are projected onto random great circles, of length 1 as in
    POT. The rows of X and Y must be unit vectors; this is checked on the CPU.

    Parameters
    ----------
    X, Y, a, b, p, n_projections, rng, **kw
        As in :func:`~sliced_transport.sliced_wasserstein`.

    Returns
    -------
    array (...,)
        The distance, with the root ``1/p``. Differentiable.

    References
    ----------
    C. Bonet, P. Berg, N. Courty, F. Septier, L. Drumetz, M.-T. Pham. Spherical sliced-Wasserstein. ICLR 2023,
    arXiv:2206.08780.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.random.default_rng(1).normal(size=(2, 100, 3)) + [[[0, 0, 3]], [[0, 3, 0]]]
    >>> X, Y = (Z / np.linalg.norm(Z, axis=1, keepdims=True) for Z in (X, Y))     # rows of norm 1
    >>> round(float(st.spherical_sliced_wasserstein(X, Y, rng=0)), 3)
    0.255
    """
    _no_choices("spherical_sliced_wasserstein", kw, "st.Sliced")
    return Sliced(SphereToCircle(), Mean(), p=p, n_projections=n_projections)(X, Y, a, b, rng=rng, **kw)


def spherical_sliced_wasserstein_uniform(X: Array, a: Array | None = None, *, n_projections: int = 100, rng=None,
                                         theta=None, sampler=None) -> Array:
    """Spherical sliced 2-Wasserstein distance between a measure on the unit sphere and the uniform measure.

    Every projection has a closed form (:func:`~sliced_transport.semidiscrete_w2_uniform_circle`), so the uniform
    measure is not sampled. The rows of X must be unit vectors; this is checked on the CPU.

    Parameters
    ----------
    X : array (..., n, d)
    a : array (n,) or (..., n), optional
        Weights, normalized to sum to 1.
    n_projections : int
        Number of great circles.
    rng, theta, sampler
        Randomness, frames ``(L, d, 2)`` or a sampler of frames.

    Returns
    -------
    array (...,)
        The distance, with the root ``1/2``. Differentiable.

    References
    ----------
    C. Bonet, P. Berg, N. Courty, F. Septier, L. Drumetz, M.-T. Pham. Spherical sliced-Wasserstein. ICLR 2023,
    arXiv:2206.08780.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> pole = np.array([[0.0, 0.0, 1.0]])
    >>> round(float(st.spherical_sliced_wasserstein_uniform(pole, rng=0)), 3)       # sqrt(1 / 12)
    0.289
    >>> round(float(st.spherical_sliced_wasserstein_uniform(np.eye(3), rng=0)), 3)  # three points
    0.157
    """
    projection = SphereToCircle()
    nx = get_backend(X, a, theta)
    X = _as_float(nx, X if hasattr(X, "shape") else np.asarray(X, dtype=float))
    if len(X.shape) < 2 or X.shape[-1] == 0 or X.shape[-2] == 0:
        raise ValueError(f"X must have shape (..., n, d) and not be empty, got {tuple(X.shape)}")
    _check_points(nx, X, "X")
    projection.check_points(nx, X, "X")
    theta = _sample(X, projection, sampler, n_projections, rng) if theta is None else _cast_like(nx, theta, X)
    a = _unit_weights(nx, a, X[..., 0], "a", batches=True)
    costs = semidiscrete_w2_uniform_circle(projection(X, theta), None if a is None else a[..., None, :])
    return _root(Mean()(costs), 2)


@takes_options_of(sliced_wasserstein, "projection", "reduce", "ground_cost", "cost", "solver", "quantile", "split_mean")
def linear_spherical_sliced_ot(X: Array, Y: Array, a: Array | None = None, b: Array | None = None, *, p: float = 2,
                               n_projections=100, rng=None, **kw) -> Array:
    """Linear spherical sliced optimal transport (LSSOT) between measures on the unit sphere.

    ``Sliced(SphereToCircle(), Mean(), p=p, solver=LinearCircleSolver(p))``: as
    :func:`spherical_sliced_wasserstein`, with the linear circular OT cost of each projection, which needs no search.
    The circles have length 1. The rows of X and Y must be unit vectors; this is checked on the CPU.

    Parameters
    ----------
    X, Y, a, b, p, n_projections, rng, **kw
        As in :func:`~sliced_transport.sliced_wasserstein`.

    Returns
    -------
    array (...,)
        The distance, with the root ``1/p``. Differentiable.

    References
    ----------
    X. Liu, Y. Bai, R. Díaz Martín, K. Shi, A. Shahbazi, B. A. Landman, C. Chang, S. Kolouri. Linear spherical sliced
    optimal transport: A fast metric for comparing spherical data. ICLR 2025, arXiv:2411.06055.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X = np.array([[0.0, 0.0, 1.0], [0.0, 0.6, 0.8]])                          # rows of norm 1
    >>> Y = np.array([[1.0, 0.0, 0.0], [0.8, 0.6, 0.0], [0.0, 1.0, 0.0]])
    >>> round(float(st.linear_spherical_sliced_ot(X, Y, n_projections=200, rng=0)), 3)
    0.234
    """
    _no_choices("linear_spherical_sliced_ot", kw, "st.Sliced")
    distance = Sliced(SphereToCircle(), Mean(), p=p, n_projections=n_projections, solver=LinearCircleSolver(p))
    return distance(X, Y, a, b, rng=rng, **kw)


@takes_options_of(sliced_wasserstein, "projection", "reduce", "ground_cost", "cost", "solver", "split_mean")
def stereographic_sliced_wasserstein(X: Array, Y: Array, a: Array | None = None, b: Array | None = None, *,
                                     pole: Array | None = None, p: float = 2, n_projections=100, rng=None,
                                     **kw) -> Array:
    """Stereographic spherical sliced Wasserstein distance (S3W) between measures on the unit sphere.

    ``Sliced(Stereographic(pole), Mean(), p=p)``: the 1D problems are on the line. The sphere is mapped to the ball of
    radius 1. The rows of X and Y must be unit vectors; this is checked on the CPU.

    Parameters
    ----------
    X, Y, a, b, p, n_projections, rng, **kw
        As in :func:`~sliced_transport.sliced_wasserstein`.
    pole : array (d,), optional
        Fixed pole of the stereographic projection. By default every projection has a random pole, and the p-th powers
        are averaged over the poles: a variant of the rotationally invariant extension of the paper.

    Returns
    -------
    array (...,)
        The distance, with the root ``1/p``. Differentiable.

    References
    ----------
    H. Tran, Y. Bai, A. Kothapalli, A. Shahbazi, X. Liu, R. Diaz Martin, S. Kolouri. Stereographic spherical sliced
    Wasserstein distances. ICML 2024, arXiv:2402.02345.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.eye(3), -np.eye(3)                                         # rows of norm 1
    >>> round(float(st.stereographic_sliced_wasserstein(X, Y, rng=0)), 3)
    0.474
    >>> round(float(st.stereographic_sliced_wasserstein(X, Y, pole=[0.0, 0.6, 0.8], rng=0)), 3)
    0.391
    """
    _no_choices("stereographic_sliced_wasserstein", kw, "st.Sliced")
    return Sliced(Stereographic(pole), Mean(), p=p, n_projections=n_projections)(X, Y, a, b, rng=rng, **kw)


@takes_options_of(sliced_wasserstein, "projection", "reduce", "ground_cost", "cost", "solver", "split_mean")
def min_swgg(X: Array, Y: Array, a: Array | None = None, b: Array | None = None, *, p: float = 2, n_projections=100,
             rng=None, n_steps: int = 0, return_plan: bool = False, **kw) -> Array:
    """Min-SWGG: the cheapest matching among those of the projections, with its cost in the original space.

    ``Lifted(Linear(), Min(), "euclidean", p=p)``: every projection sorts the projected points, which matches the
    original ones, and the matching with the smallest cost ``sum_ij P_ij |x_i - y_j|^p`` is kept. The value is an
    upper bound of the Wasserstein distance, and decreases with more projections. By default the projections are only
    drawn at random. With ``n_steps``, the best direction is then improved by descent
    (:func:`~sliced_transport.optimize_lifted_slice`).

    With ``n_steps``, it needs the values of the arrays, so it does not run inside ``jax.jit``.

    Parameters
    ----------
    X, Y, a, b, p, n_projections, rng, **kw
        As in :func:`~sliced_transport.sliced_wasserstein`, with an integer ``n_projections``.
    n_steps : int
        Number of descent steps on the direction (default 0). Each one costs as much as 21 projections.
    return_plan : bool
        Return ``(distance, plan)``, where plan is the matching as a :class:`~sliced_transport.SlicedPlan`
        (``plan.i``, ``plan.j``, ``plan.w``, ``plan.to_dense()``, ``plan.barycentric(Y)``).

    Returns
    -------
    distance : array (...,)
        With the root ``1/p``. Differentiable, with the plans held fixed. Batches are not supported with
        ``return_plan=True`` or ``n_steps``.
    plan : SlicedPlan
        Only with ``return_plan=True``.

    See Also
    --------
    optimize_lifted_slice : the search, with its options and its history.
    expected_sliced_transport : averages the matchings of the projections.
    Lifted : other projections, reducers and ground costs.

    References
    ----------
    G. Mahey, L. Chapel, G. Gasso, C. Bonet, N. Courty. Fast optimal transport through sliced generalized
    Wasserstein geodesics. NeurIPS 2023, arXiv:2307.01770.

    L. Chapel, R. Tavenard, S. Vaiter. Differentiable generalized sliced Wasserstein plans. NeurIPS 2025,
    arXiv:2505.22049
    (the descent on the direction).

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.array([[0.0, 0.0], [5.0, 0.0]]), np.array([[5.0, 1.0], [0.0, 1.0]])
    >>> distance, plan = st.min_swgg(X, Y, rng=0, return_plan=True)
    >>> round(float(distance), 3), plan.to_dense().tolist()
    (1.0, [[0.0, 0.5], [0.5, 0.0]])
    """
    _no_choices("min_swgg", kw, "st.Lifted")
    if n_steps:
        if kw.get("quantile") is not None:
            raise ValueError("n_steps does not support quantile=: the search uses the points themselves")
        kw["theta"] = optimize_lifted_slice(X, Y, a, b, cost=p, n_projections=n_projections, theta=kw.get("theta"),
                                            sampler=kw.pop("sampler", None), n_steps=n_steps, rng=rng,
                                            chunk_size=kw.get("chunk_size")).theta
    distance = Lifted(Linear(), Min(), "euclidean", p=p, n_projections=n_projections)
    return distance(X, Y, a, b, rng=rng, return_plan=return_plan, **kw)


@takes_options_of(sliced_wasserstein, "projection", "reduce", "ground_cost", "cost", "solver", "split_mean")
def expected_sliced_transport(X: Array, Y: Array, a: Array | None = None, b: Array | None = None, *, p: float = 2,
                              tau: float = 0.0, n_projections=100, rng=None, return_plan: bool = False,
                              **kw) -> Array:
    """Expected sliced transport (EST): the cost of the average of the projections' plans.

    ``Lifted(Linear(), Mean(), "euclidean", p=p)`` for ``tau = 0``, and ``Softmin(1 / tau)`` otherwise: a projection
    whose plan P costs ``D_l = sum_ij P_ij |x_i - y_j|^p`` has a weight proportional to ``exp(-tau D_l)``. A large tau
    approaches :func:`min_swgg`. The value is an upper bound of the Wasserstein distance.

    Parameters
    ----------
    X, Y, a, b, p, n_projections, rng, **kw
        As in :func:`~sliced_transport.sliced_wasserstein`. ``n_projections="auto"`` works only with ``tau=0`` and
        without ``return_plan``.
    tau : float
        Preference for the cheap projections, at least 0. Its scale is that of 1 / D_l.
    return_plan : bool
        Return ``(distance, plan)``, with the averaged :class:`~sliced_transport.SlicedPlan`.

    Notes
    -----
    The projection weights carry no gradient. Points with equal projections are matched by their
    order, while the paper spreads the mass evenly among them.

    Returns
    -------
    distance : array (...,)
        With the root ``1/p``. Differentiable, with the plans held fixed. Batches are not supported with
        ``return_plan=True``.
    plan : SlicedPlan
        Only with ``return_plan=True``.

    References
    ----------
    M. Rowland, J. Hron, Y. Tang, K. Choromanski, T. Sarlos, A. Weller. Orthogonal estimation of Wasserstein
    distances. AISTATS 2019, arXiv:1903.03784 (``tau = 0``).

    X. Liu, R. Díaz Martín, Y. Bai, A. Shahbazi, M. Thorpe, A. Aldroubi, S. Kolouri. Expected sliced
    transport plans. ICLR 2025, arXiv:2410.12176.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.random.default_rng(1).normal(size=(2, 50, 3))
    >>> distance, plan = st.expected_sliced_transport(X, Y[:40], tau=1.0, rng=0, return_plan=True)
    >>> P = plan.to_dense()
    >>> P.shape, np.allclose(P.sum(1), 1 / 50), np.allclose(P.sum(0), 1 / 40)
    ((50, 40), True, True)
    """
    _no_choices("expected_sliced_transport", kw, "st.Lifted")
    if tau < 0:
        raise ValueError(f"tau must be >= 0, got {tau}")
    distance = Lifted(Linear(), Softmin(1.0 / tau) if tau else Mean(), "euclidean", p=p, n_projections=n_projections)
    return distance(X, Y, a, b, rng=rng, return_plan=return_plan, **kw)
