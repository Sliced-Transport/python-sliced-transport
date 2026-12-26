# SPDX-License-Identifier: MIT
r"""Sliced and lifted sliced optimal transport between Gaussian mixtures.

A mixture is a discrete measure on Gaussians, and the mixture-Wasserstein
distance :math:`\mathrm{MW}_2` is the optimal transport between the components with the
squared Bures-Wasserstein cost. Encoding ``N(m, S)`` as the point
``[m, vec(S)]`` makes a mixture a weighted point cloud, so this module only
combines pieces of the library: a projection of Gaussians
(:mod:`sliced_transport.projections.gaussian`), and for the lifted version the
ground cost :class:`~sliced_transport.lifted.BuresWasserstein`. A lifted plan is
a coupling of the component weights: its cost is an upper bound of
:math:`\mathrm{MW}_2^2`.

The lifted transport and the projection optimizer are those of Lifted Sliced Mixture Transport (LSMT): M.-P. Truong,
K. Nguyen, in preparation. Code: https://github.com/tmp0810/LSOT_GMM. The conditional-mean map is from J. Delon and
A. Desolneux (2020, Section 6.3); LSMT uses it with the lifted plan.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._matrix import _decode, _matrix_function, _trace, encode_gaussians
from ._options import takes_options_of
from .backends import get_backend
from .lifted import BuresWasserstein
from .metric import sliced_wasserstein
from .plan import SlicedPlan, lifted_sliced_ot
from .projections import GaussianBusemann, GaussianBusemann1D, GaussianMix, GaussianSMix
from .search import OptimizedLiftedSlice, _search_lifted
from .solvers._common import _as_float, _cast_like

Array = Any

__all__ = [
    "GaussianMixture",
    "MixtureMap",
    "OptimizedMixtureSlice",
    "bures_wasserstein_matrix",
    "encode_gaussians",
    "lifted_sliced_mixture_transport",
    "mixture_map",
    "optimize_mixture_slice",
    "sliced_mixture_wasserstein",
]


@dataclass(frozen=True, eq=False)
class GaussianMixture:
    """Gaussian mixture: ``weights`` (K,), ``means`` (K, d) and ``covariances`` (K, d, d) of one array library.

    Weights must be nonnegative and sum to one; covariances must be symmetric
    positive definite (checked on concrete arrays). The arrays are not copied:
    pass copies if you change them in place later.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> source = st.GaussianMixture([0.5, 0.5], [[0.0, 0.0], [3.0, 0.0]], [np.eye(2), np.eye(2)])
    >>> target = st.GaussianMixture([0.5, 0.5], [[0.0, 2.0], [3.0, 2.0]], [np.eye(2), np.eye(2)])
    >>> value, plan = st.gmm.lifted_sliced_mixture_transport(source, target, rng=0)
    >>> round(float(value), 3)  # every mean moves by 2, so 2^2
    4.0
    """

    weights: Array
    means: Array
    covariances: Array

    def __post_init__(self):
        eps = 0.0
        for name in ("weights", "means", "covariances"):
            if isinstance(getattr(self, name), (list, tuple)):
                object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=np.float64))
            value = getattr(self, name)
            if get_backend(value).is_floating(value):
                eps = max(eps, get_backend(value).finfo_eps(value))
            object.__setattr__(self, name, _as_float(get_backend(value), value))
        for name in ("weights", "covariances"):
            value = getattr(self, name)
            object.__setattr__(self, name, _cast_like(get_backend(self.means, value), value, self.means))
        K = self.means.shape[0] if len(self.means.shape) == 2 else -1
        d = self.means.shape[-1]
        if tuple(self.weights.shape) != (K,) or tuple(self.covariances.shape) != (K, d, d):
            raise ValueError("expected weights (K,), means (K, d) and covariances (K, d, d), got "
                             f"{tuple(self.weights.shape)}, {tuple(self.means.shape)}, {tuple(self.covariances.shape)}")
        nx = get_backend(self.weights, self.means, self.covariances)
        arrays = [nx.stop_gradient(z) for z in (self.weights, self.means, self.covariances)]
        if any(nx.static_shapes(z) for z in arrays):
            return
        w, S = nx.to_numpy(self.weights), nx.to_numpy(self.covariances)
        if not all(np.isfinite(z).all() for z in (w, S, nx.to_numpy(self.means))):
            raise ValueError("the weights, means and covariances must not contain NaN or infinite values")
        tol = max(1e-4 if eps > 1e-10 else 1e-8, 4 * eps)
        if (w < 0).any() or abs(w.sum() - 1.0) > max(tol, 1e-6):
            raise ValueError("weights must be nonnegative and sum to one")
        if np.abs(S - np.swapaxes(S, -1, -2)).max() > tol * max(1.0, float(np.abs(S).max())):
            raise ValueError("covariances must be symmetric")
        v = np.linalg.eigvalsh(S)
        if (v[:, 0] <= max(10, d) * np.finfo(v.dtype).eps * v[:, -1]).any():
            raise ValueError("covariances must be positive definite; if one is singular, add a small multiple of the "
                             "identity to all of them. In float32, a ratio of eigenvalues above about 1e6 counts as "
                             "singular: pass float64 arrays")

    @property
    def points(self) -> Array:
        """The components as points (K, d + d^2) (see :func:`encode_gaussians`)."""
        return encode_gaussians(self.means, self.covariances)


def _check_mixtures(source, target):
    for Z in (source, target):
        if not isinstance(Z, GaussianMixture):
            raise TypeError(f"expected st.GaussianMixture(weights, means, covariances), got {type(Z)!r}")
    d, k = source.means.shape[1], target.means.shape[1]
    if d != k:
        raise ValueError(f"the two mixtures must have the same dimension, got {d} and {k}")


def _cast_mixture(mixture, like):
    """The mixture in the precision of the array ``like``; not checked again."""
    out = copy.copy(mixture)
    for name in ("weights", "means", "covariances"):
        value = getattr(mixture, name)
        object.__setattr__(out, name, _cast_like(get_backend(like, value), value, like))
    return out


def bures_wasserstein_matrix(means_x, covariances_x, means_y, covariances_y) -> Array:
    """Squared Bures-Wasserstein costs (K, K') of all pairs of components.

    The cost matrix of the exact mixture-Wasserstein problem, e.g.
    ``ot.emd2(a, b, bures_wasserstein_matrix(...))`` with POT.
    """
    X, Y = encode_gaussians(means_x, covariances_x), encode_gaussians(means_y, covariances_y)
    nx = get_backend(X, Y)
    dtype = nx.dtype(X)
    X = nx.astype(X, nx.acc_dtype(X))
    Y = _cast_like(nx, Y, X)
    root = _matrix_function(nx, _decode(X)[1], "sqrt")
    return nx.astype(BuresWasserstein._from_root(nx, X[:, None, :], Y[None, :, :], root[:, None]), dtype)


_NAMES = {"mix": GaussianMix, "smix": GaussianSMix, "b": GaussianBusemann, "b1d": GaussianBusemann1D}


def _projection(projection):
    if isinstance(projection, str):
        if projection.lower() not in _NAMES:
            raise ValueError(f"projection must be one of {sorted(_NAMES)} or a projection object, got {projection!r}")
        return _NAMES[projection.lower()]()
    return projection


def lifted_sliced_mixture_transport(source: GaussianMixture, target: GaussianMixture, *, projection="b1d", reduce="min",
                                    n_projections: int = 100, theta: Array | None = None, rng=None):
    """Lifted sliced transport between Gaussian mixtures: squared cost and component coupling.

    Parameters
    ----------
    source, target : GaussianMixture
    projection : {"b1d", "b", "smix", "mix"} or projection
        Projection of the components: :class:`GaussianBusemann1D`, :class:`GaussianBusemann`,
        :class:`GaussianSMix` or :class:`GaussianMix`.
    reduce : {"min", "mean", ...} or reducer
        ``"min"`` keeps the projection whose lifted plan is cheapest, ``"mean"``
        averages the plans; ``reducers.SmallestK(k)`` averages the k cheapest.
    n_projections, theta, rng
        As in :func:`~sliced_transport.sliced_plan`.

    Returns
    -------
    value : array ()
        ``sum_ij P_ij BW^2(source_i, target_j)``, an upper bound of the squared
        mixture-Wasserstein distance. Differentiable in the means and
        covariances (for the coupling held fixed).
    plan : SlicedPlan
        The coupling P of the weights in COO form (coalesced outside jit).

    References
    ----------
    M.-P. Truong, K. Nguyen. Lifted sliced optimal transport for mixtures of Gaussians. In preparation.
    Code: https://github.com/tmp0810/LSOT_GMM.

    J. Delon, A. Desolneux. A Wasserstein-type distance in the space of Gaussian mixture models. SIAM J.
    Imaging Sciences 13(2), 2020.
    """
    _check_mixtures(source, target)
    return lifted_sliced_ot(source.points, target.points, source.weights, target.weights,
                            ground_cost=BuresWasserstein(), projection=_projection(projection), reduce=reduce,
                            n_projections=n_projections, theta=theta, rng=rng)


@takes_options_of(sliced_wasserstein)
def sliced_mixture_wasserstein(source: GaussianMixture, target: GaussianMixture, *, projection="b1d", p: float = 2,
                               **kw):
    """Sliced distance between Gaussian mixtures: ``(mean over projections of W_p^p of the projected
    components)^(1/p)``.

    ``projection="mix"`` and ``"smix"`` are the Mix-SW and SMix-W distances;
    ``"b"`` and ``"b1d"`` use the Busemann projections. Other keyword
    arguments are those of :func:`~sliced_transport.sliced_wasserstein`
    (``n_projections``, ``rng``, ``theta``, ``chunk_size``, ...).
    Differentiable in the weights, means and covariances.

    Returns
    -------
    array ()
        The distance, with the root ``1/p``.

    References
    ----------
    C. Bonet, E. Cazelles, L. Drumetz, N. Courty. Busemann functions in the Wasserstein space: existence,
    closed-forms, and applications to slicing. AISTATS 2026, arXiv:2510.04579.

    K. Nguyen, P. Mueller. Summarizing nonparametric Bayesian mixture posteriors - sliced optimal transport
    metrics for Gaussian mixtures. JCGS 35(4):1584-1595, 2026, arXiv:2411.14674.
    """
    _check_mixtures(source, target)
    return sliced_wasserstein(source.points, target.points, source.weights, target.weights, p=p,
                              projection=_projection(projection), **kw)


@dataclass(frozen=True, eq=False)
class MixtureMap:
    """Map between mixtures: per source component one affine map, averaged with the posterior probabilities.

    ``T(x) = sum_i P(i | x) (matrices[i] x + offsets[i])``, where the affine
    map of component i averages the Gaussian optimal maps to the targets with
    the plan's conditional weights. Built by :func:`mixture_map`. The shapes are (K, d, d) for
    ``matrices`` and (K, d) for ``offsets``.
    """

    source: GaussianMixture
    matrices: Array
    offsets: Array

    def _arrays(self, x, *arrays):
        """Backend, x in the precision of the map, and arrays of the map in the library of x."""
        nx = get_backend(x, self.offsets)
        if nx is not get_backend(self.offsets):
            arrays = [nx.asarray(z, like=x) for z in arrays]
        return nx, _cast_like(nx, x, arrays[0]), *arrays

    def responsibilities(self, x: Array) -> Array:
        """Posterior probabilities (N, K) of the source components at the points x (N, d)."""
        source = self.source
        nx, x, means, covariances, weights = self._arrays(x, source.means, source.covariances, source.weights)
        W = _matrix_function(nx, covariances, "rsqrt")
        half_logdet = -0.5 * _trace(nx, _matrix_function(nx, covariances, "log"))
        z = nx.matrix_transpose(nx.matmul(W, nx.matrix_transpose(x[None] - means[:, None])))
        logp = nx.matrix_transpose(-0.5 * nx.sum(z * z)) + half_logdet + nx.log(weights)
        return nx.softmax(logp)

    def __call__(self, x: Array, *, batch_size: int = 16384) -> Array:
        """Images (N, d) of the points x (N, d), processed ``batch_size`` rows at a time."""
        nx, x, offsets, matrices = self._arrays(x, self.offsets, self.matrices)
        if len(x.shape) != 2 or x.shape[1] != offsets.shape[1] or batch_size < 1:
            raise ValueError(f"expected points (N, {offsets.shape[1]}) and batch_size >= 1")
        out = []
        for s in range(0, max(x.shape[0], 1), batch_size):
            z = x[s:s + batch_size]
            r = self.responsibilities(z)
            N, (K, d) = z.shape[0], offsets.shape
            A = nx.matmul(r, matrices.reshape(K, d * d)).reshape(N, d, d)
            out.append(nx.matmul(A, z[:, :, None])[:, :, 0] + nx.matmul(r, offsets))
        return out[0] if len(out) == 1 else nx.concat_rows(out)


def mixture_map(source: GaussianMixture, target: GaussianMixture, plan: SlicedPlan) -> MixtureMap:
    """Conditional-mean map of a component coupling ``plan`` (as returned by :func:`lifted_sliced_mixture_transport`).

    Components with zero weight are mapped to 0 (they have zero posterior probability).

    References
    ----------
    M.-P. Truong, K. Nguyen. Lifted sliced optimal transport for mixtures of Gaussians. In preparation.
    Code: https://github.com/tmp0810/LSOT_GMM.

    J. Delon, A. Desolneux. A Wasserstein-type distance in the space of Gaussian mixture models. SIAM J.
    Imaging Sciences 13(2), 2020.
    """
    _check_mixtures(source, target)
    if not isinstance(plan, SlicedPlan):
        raise TypeError("plan must be the second output of lifted_sliced_mixture_transport, a SlicedPlan, "
                        f"got {type(plan)!r}")
    if (plan.n, plan.m) != (source.means.shape[0], target.means.shape[0]):
        raise ValueError("the plan does not match the numbers of components")
    target = _cast_mixture(target, source.means)
    nx = get_backend(source.means, target.means)
    K, d = source.means.shape
    i, j, wide = plan.i, plan.j, nx.acc_dtype(source.means)
    S, S_target = nx.astype(source.covariances, wide), nx.astype(target.covariances, wide)
    root, inv = (_matrix_function(nx, S, name).reshape(K, d * d) for name in ("sqrt", "rsqrt"))
    R, Ri = nx.take_rows(root, i).reshape(-1, d, d), nx.take_rows(inv, i).reshape(-1, d, d)
    T = nx.take_rows(S_target.reshape(-1, d * d), j).reshape(-1, d, d)
    A = nx.astype(nx.matmul(Ri, _matrix_function(nx, nx.matmul(R, T, R), "sqrt"), Ri), nx.dtype(source.means))
    b = nx.take_rows(target.means, j) - nx.matmul(A, nx.take_rows(source.means, i)[:, :, None])[:, :, 0]
    mass = nx.scatter_add_rows(K, i, plan.w)
    w = (plan.w / nx.take(nx.where(mass > 0, mass, 0.0 * mass + 1.0), i))[:, None]
    return MixtureMap(source, nx.scatter_add_rows(K, i, w * A.reshape(-1, d * d)).reshape(K, d, d),
                      nx.scatter_add_rows(K, i, w * b))


@dataclass(frozen=True, eq=False)
class OptimizedMixtureSlice(OptimizedLiftedSlice):
    """Result of :func:`optimize_mixture_slice`, with the fields of :class:`~sliced_transport.OptimizedLiftedSlice`."""


def optimize_mixture_slice(source: GaussianMixture, target: GaussianMixture, *, projection="b1d",
                           n_projections: int = 100, theta: Array | None = None, n_steps: int = 20,
                           n_samples: int = 8, noise: float = 0.05, lr: float = 0.05,
                           max_grad_norm: float = 10.0, rng=None) -> OptimizedMixtureSlice:
    """Improve the projection with the cheapest lifted plan by descent on its parameters, with Gaussian smoothing.

    The lifted cost of one projection is piecewise constant in the projection, so
    its gradient is estimated from ``n_samples`` random perturbations of size
    ``noise``. Starts from the best of ``n_projections`` sampled projections (or
    of ``theta``); the best projection seen is returned, so the result is never
    worse than the start. Needs concrete arrays.

    Parameters
    ----------
    source, target, projection, n_projections, theta, rng
        As in :func:`lifted_sliced_mixture_transport`.
    n_steps, n_samples : int
        Number of steps, and of perturbations per step.
    noise, lr : float
        Size of the perturbations, and step size. The gradient is in the units of the cost, so choose ``lr`` for
        your data, or divide the points by their standard deviation.
    max_grad_norm : float
        A longer gradient is shortened to this norm.

    Returns
    -------
    OptimizedMixtureSlice

    References
    ----------
    M.-P. Truong, K. Nguyen. Lifted sliced optimal transport for mixtures of Gaussians. In preparation.
    Code: https://github.com/tmp0810/LSOT_GMM.
    """
    _check_mixtures(source, target)
    if n_steps < 0 or n_samples < 1 or noise <= 0 or lr <= 0 or max_grad_norm <= 0:
        raise ValueError("need n_steps >= 0, n_samples >= 1 and positive noise, lr, max_grad_norm")
    projection = _projection(projection)

    def update(grad, step):
        return -lr * grad * min(1.0, max_grad_norm / max(float(np.linalg.norm(grad)), 1e-300))

    return OptimizedMixtureSlice(*_search_lifted(
        "optimize_mixture_slice", source.points, target.points, source.weights, target.weights, source.means.shape[1],
        theta, update, projection=projection, ground_cost=BuresWasserstein(), cost=2.0, n_projections=n_projections,
        sampler=None, rng=rng, n_steps=n_steps, n_samples=n_samples, noise=noise))
