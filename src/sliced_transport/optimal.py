# SPDX-License-Identifier: MIT
"""Optimized slicing: max sliced Wasserstein and Optimal Sliced Wasserstein (linear projections).

Instead of averaging the 1D costs over random directions, these distances
maximize over a slicing matrix ``A`` (L, d), whose rows are the directions::

    value = max_{Theta in constraint}  sum_l OT_p(P_theta_l # mu, P_theta_l # nu),      OT_p = W_p^p on the line.

The constraint set selects the distance:

===============  ============================  ==========================================
constraint       set                           distance
===============  ============================  ==========================================
``"sphere"``     unit rows (L = 1)             max sliced Wasserstein, ``max-SW_p^p``
``"orthonormal"``  orthonormal rows, L <= d    ``K max-K-SW_p^p`` (K = L); o-OSW for L = d
``"spectral"``   operator norm ``<= 1``        Optimal Sliced Wasserstein ``OSW_{2,L}^2``
===============  ============================  ==========================================

For ``p = 2`` the value is a lower bound of the squared Wasserstein distance.
See the references of the functions for the theory.

Algorithm: projected gradient ascent with backtracking from one start
(:func:`optimize_slices`). The gradient of the sum of 1D costs with respect to
``A`` is written in closed form from the 1D optimal plans, so the same code
runs on numpy, torch and jax without automatic differentiation. The
projections onto the constraint sets are (L, d) singular value decompositions
done in numpy on the host. The loop has data-dependent control flow: it needs
concrete arrays (no ``jax.jit``).

Gradients: the returned value is evaluated at the optimal ``A`` held fixed. In
small samples, where two points can have equal projections at the optimum, the
gradient is an approximation and can have the wrong sign for a point.

A new constraint is an object with ``project(A) -> A`` on numpy arrays
(:class:`sliced_transport.protocols.SliceConstraint`).

Reference: K. Nguyen, *Optimal Sliced Wasserstein via Slicing Measures*
(arXiv:2612.38371, 2026). max-SW: Deshpande et al. (2019); max-K-SW: Dai and Seljak (2021).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ._options import takes_options_of
from .backends import get_backend
from .backends._numpy import host_generator
from .costs import Power, _root
from .projections import Linear
from .samplers.sphere import _check_sizes
from .solvers import solve_line
from .solvers._common import (
    _cast_like,
    _check_object,
    _check_one_weight,
    _iota,
    _maybe_check_mass,
    _prepare_clouds,
    _prepare_weights,
)

Array = Any

__all__ = [
    "OptimizedSlices",
    "Orthonormal",
    "SpectralBall",
    "Sphere",
    "max_k_sliced_wasserstein",
    "max_sliced_wasserstein",
    "optimal_sliced_wasserstein",
    "optimize_slices",
]


class Sphere:
    """Rows of unit Euclidean norm (max sliced Wasserstein with one row)."""

    def project(self, A):
        return A / np.maximum(np.linalg.norm(A, axis=-1, keepdims=True), 1e-300)

    def __repr__(self):
        return "Sphere()"


class Orthonormal:
    """Orthonormal rows for L <= d (``Theta Theta^T = I``); a tight frame for L >= d (``Theta^T Theta = I``)."""

    def project(self, A):
        U, _, Vh = np.linalg.svd(A, full_matrices=False)
        return U @ Vh

    def __repr__(self):
        return "Orthonormal()"


class SpectralBall:
    """Matrices of operator norm at most one: singular values are clipped at 1."""

    def project(self, A):
        U, s, Vh = np.linalg.svd(A, full_matrices=False)
        return (U * np.minimum(s, 1.0)) @ Vh

    def __repr__(self):
        return "SpectralBall()"


_NAMED = {"sphere": Sphere, "orthonormal": Orthonormal, "spectral": SpectralBall}


def as_constraint(constraint):
    """Normalize ``constraint``: a name or an object with ``project(A)`` on numpy arrays."""
    if isinstance(constraint, str):
        if constraint not in _NAMED:
            raise ValueError(f"constraint must be one of {sorted(_NAMED)} or an object with project(A), "
                             f"got {constraint!r}")
        return _NAMED[constraint]()
    if hasattr(_check_object(constraint, "constraint", "st.optimal.Sphere()"), "project"):
        return constraint
    raise TypeError(f"constraint must be a string or an object with project(A), got {type(constraint)!r}")


@dataclass(frozen=True, eq=False)
class OptimizedSlices:
    """Result of :func:`optimize_slices`.

    Parameters
    ----------
    value : scalar array
        ``sum_l OT_p`` over the rows of ``theta``. Differentiable in the
        points and the weights (``theta`` is a constant).
    costs : array (L,)
        1D cost of each row, same gradients as ``value``.
    theta : array (L, d)
        The optimized slicing matrix (no gradient), usable as ``theta`` of
        the sliced functions.
    n_iter : int
        Ascent iterations run.
    converged : bool
        Whether the stopping rule was met before ``max_iter``.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> result = st.optimize_slices(np.eye(2), np.eye(2) + 3.0)  # moved by (3, 3)
    >>> round(float(result.value), 3), result.costs.shape, result.theta.shape, result.converged
    (18.0, (2,), (2, 2), True)
    """

    value: Array
    costs: Array
    theta: Array
    n_iter: int
    converged: bool


def _d_power(nx, r, p):
    """Derivative of ``|r|^p``."""
    if p == 2.0:
        return 2.0 * r
    sign = nx.where(r > 0.0, r * 0.0 + 1.0, nx.where(r < 0.0, r * 0.0 - 1.0, r * 0.0))
    return sign if p == 1.0 else p * abs(r) ** (p - 1.0) * sign


def _costs_and_grad(nx, X, Y, a, b, A, p):
    """1D costs (L,) of the rows of Theta and the gradient (L, d) of their sum, from the 1D optimal plans.

    For row l with plan entries (i_k, j_k, w_k) and gaps r_k = <theta_l, x_{i_k} - y_{j_k}>, the gradient of
    ``sum_k w_k |r_k|^p`` is ``sum_k w_k p |r_k|^{p-1} sign(r_k) (x_{i_k} - y_{j_k})`` (the plan is locally constant).
    """
    proj = Linear()
    U, V = proj(X, A), proj(Y, A)
    res = solve_line(U, V, a, b, cost=p, return_plan=True)
    plan = res.plan
    c = plan.w * _d_power(nx, nx.take(U, plan.i) - nx.take(V, plan.j), p)
    L, n, m = A.shape[0], X.shape[0], Y.shape[0]
    rows = _iota(nx, L, plan.i)[:, None]
    c = c.reshape(-1)
    Rx = nx.scatter_add_rows(L * n, (plan.i + rows * n).reshape(-1), c).reshape(L, n)
    Ry = nx.scatter_add_rows(L * m, (plan.j + rows * m).reshape(-1), c).reshape(L, m)
    return res.cost, nx.matmul(Rx, X) - nx.matmul(Ry, Y)


def _moments(Xh, ah):
    mean = ah @ Xh
    Z = Xh - mean
    return mean, (Z * ah[:, None]).T @ Z


def _psd_sqrt(S):
    w, V = np.linalg.eigh(S)
    return (V * np.sqrt(np.clip(w, 0.0, None))) @ V.T


def gaussian_frame(X, Y, a=None, b=None, *, eps: float = 1e-6):
    """Orthonormal eigenvectors (rows) of the optimal linear map between the Gaussian fits of two samples.

    The map between ``N(m1, S1)`` and ``N(m2, S2)`` is
    ``S1^{-1/2} (S1^{1/2} S2 S1^{1/2})^{1/2} S1^{-1/2}``; ``S1`` is regularized
    by ``eps`` times the mean variance. Used as the start of the ascents.

    Parameters
    ----------
    X, Y : numpy arrays (n, d), (m, d)
    a, b : numpy arrays (n,), (m,), optional
        Probability weights (uniform if None).
    eps : float
        Size of the regularization of ``S1``, as a share of the mean variance.

    Returns
    -------
    numpy array (d, d)
    """
    X, Y = np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64)
    unit = max(abs(X).max(), abs(Y).max()) or 1.0
    X, Y = X / unit, Y / unit
    a, b = (np.full(len(Z), 1.0 / len(Z)) if w is None else np.asarray(w, dtype=np.float64) / np.sum(w)
            for Z, w in ((X, a), (Y, b)))
    d = X.shape[1]
    S1, S2 = _moments(X, a)[1], _moments(Y, b)[1]
    S1 = S1 + (eps * (np.trace(S1) + np.trace(S2)) / (2 * d) + 1e-300) * np.eye(d)
    w, V = np.linalg.eigh(S1)
    w = np.clip(w, 1e-300, None)
    r, ri = (V * np.sqrt(w)) @ V.T, (V / np.sqrt(w)) @ V.T
    T = ri @ _psd_sqrt(r @ S2 @ r) @ ri
    return np.ascontiguousarray(np.linalg.eigh((T + T.T) / 2)[1].T)


def optimize_slices(
    X: Array,
    Y: Array,
    a: Array | None = None,
    b: Array | None = None,
    *,
    constraint="spectral",
    n_projections: int | None = None,
    p: float = 2,
    init="auto",
    max_iter: int = 1000,
    rtol: float = 1e-5,
    patience: int = 5,
    rng=None,
) -> OptimizedSlices:
    """Maximize the sum of the 1D costs over a constrained slicing matrix.

    Solves ``max_{Theta in constraint} sum_l W_p^p(P_theta_l # mu, P_theta_l # nu)`` for linear
    projections by projected gradient ascent with backtracking, one run from
    one start.

    It needs the values of the arrays, so it does not run inside ``jax.jit``.

    Parameters
    ----------
    X, Y : arrays (n, d), (m, d)
        Support points.
    a, b : arrays (n,), (m,), optional
        Weights with equal total mass (uniform if None).
    constraint : {"spectral", "orthonormal", "sphere"} or object with ``project(A)``
        Feasible set of ``Theta`` (see the module docstring).
    n_projections : int, optional
        Number L of rows. Default: 1 for ``"sphere"``, d otherwise.
        ``"orthonormal"`` needs ``L <= d``; ``"spectral"`` accepts any L.
    p : float
        Exponent of the 1D cost (>= 1). The lower bound of the Wasserstein
        distance holds for ``p = 2``.
    init : {"auto", "gaussian", "random"} or array (L, d)
        Start of the ascent (projected onto the constraint). ``"gaussian"``:
        the L rows of :func:`gaussian_frame` with the largest 1D costs; with
        one row, the mean difference replaces it when its cost is larger.
        ``"random"``: a Gaussian matrix. ``"auto"``: ``"gaussian"`` for
        ``L <= d``, ``"random"`` otherwise.
    max_iter : int
        Maximum number of ascent iterations.
    rtol, patience : float, int
        Stop after ``patience`` consecutive iterations whose relative
        improvement is at most ``rtol``.
    rng : None, int, generator or JAX key
        Randomness of the ``"random"`` start (drawn with numpy on the host).

    Returns
    -------
    OptimizedSlices

    Notes
    -----
    Each iteration tries ``Theta + s G`` projected onto the constraint, with ``G``
    the gradient; the step ``s`` is halved until the value does not decrease,
    then multiplied by 1.5. The first step is ``1 / (4 lambda_max^(p/2))`` with
    ``lambda_max`` the largest eigenvalue of the pooled covariance. The value
    never decreases along the iterations. The problem is not concave: the
    result is a local maximum that depends on the start.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X = np.random.default_rng(0).normal(size=(50, 3))
    >>> Y = X + np.array([0.0, 3.0, 4.0])
    >>> result = st.optimize_slices(X, Y, constraint="sphere")  # the direction of the move
    >>> abs(result.theta).round(3).tolist(), round(float(result.value), 3)
    ([[0.0, 0.6, 0.8]], 25.0)
    """
    p = Power(p).p
    nx, X, Y = _prepare_clouds(X, Y, a, b)
    a = _prepare_weights(nx, a, X[:, 0], "a")
    b = _prepare_weights(nx, b, Y[:, 0], "b")
    _check_one_weight(a, X[:, 0], "a")
    _check_one_weight(b, Y[:, 0], "b")
    cons = as_constraint(constraint)
    d = X.shape[1]
    if n_projections is None:
        n_projections = 1 if isinstance(cons, Sphere) else d
    L = _check_sizes(n_projections, d)[0]
    if L < 1 or (isinstance(cons, Orthonormal) and L > d):
        raise ValueError(f"n_projections must be >= 1 (and <= d = {d} for orthonormal rows), got {L}")

    Xc, Yc = nx.stop_gradient(X), nx.stop_gradient(Y)
    ac = None if a is None else nx.stop_gradient(a)
    bc = None if b is None else nx.stop_gradient(b)
    if not all(z is None or nx.is_concrete(z) for z in (Xc, Yc, ac, bc)):
        raise ValueError("optimize_slices needs concrete arrays: it cannot run inside jax.jit or jax.vmap")

    def to_backend(A):
        return _cast_like(nx, np.ascontiguousarray(A), Xc)

    def evaluate(A):
        costs, G = _costs_and_grad(nx, Xc, Yc, ac, bc, to_backend(A), p)
        return nx.to_numpy(costs).astype(np.float64), nx.to_numpy(G).astype(np.float64)

    source, target = _host_measure(nx, Xc, ac), _host_measure(nx, Yc, bc)
    _maybe_check_mass(nx, ac, bc, None)
    ac, bc = (None if w is None else w / nx.sum(w) for w in (ac, bc))
    if not isinstance(init, str):
        A = np.asarray(nx.to_numpy(nx.asarray(init)), dtype=np.float64)
        if A.shape != (L, d):
            raise ValueError(f"init has shape {A.shape}, expected {(L, d)}")
        if not (np.isfinite(A).all() and A.any(1).all()):
            raise ValueError("init must hold finite directions, without a row of zeros: the search cannot leave 0")
    else:
        A = _named_start(nx, init, evaluate, source, target, L, cons, rng, nx.finfo_eps(Xc))
    lam = _largest_spread(source, target)
    step = 0.25 * float(lam) ** (-p / 2.0) if lam > 0 else 1.0
    A, n_iter, converged = _ascend(evaluate, cons.project, A, step, int(max_iter), rtol, int(patience))

    theta = nx.stop_gradient(to_backend(A))
    proj = Linear()
    costs = solve_line(proj(X, theta), proj(Y, theta), a, b, cost=p).cost
    return OptimizedSlices(nx.sum(costs), costs, theta, n_iter, converged)


def _largest_spread(source, target):
    """Largest eigenvalue of the mean of the two covariances, or the squared distance of two single points."""
    means = [w @ Z for Z, w in (source, target)]
    Z = np.concatenate([(Z - m) * np.sqrt(w / 2)[:, None] for (Z, w), m in zip((source, target), means)])
    gram = Z @ Z.T if len(Z) < Z.shape[1] else Z.T @ Z
    return np.linalg.eigvalsh(gram)[-1] or np.sum((means[0] - means[1]) ** 2)


def _host_measure(nx, X, w):
    """Points and probability weights as float64 numpy arrays."""
    X = nx.to_numpy(X).astype(np.float64)
    if not np.isfinite(X).all():
        raise ValueError("X or Y contains NaN or infinite values")
    w = np.full(len(X), 1.0 / len(X)) if w is None else nx.to_numpy(w).astype(np.float64)
    if not (w >= 0).all() or not 0 < w.sum() < np.inf:
        raise ValueError("the weights must be nonnegative numbers with a positive sum")
    return X, w / w.sum()


def _named_start(nx, init, evaluate, source, target, L, cons, rng, eps):
    """Start (L, d) for ``init`` = "auto", "gaussian" or "random" (see :func:`optimize_slices`)."""
    if init not in ("auto", "gaussian", "random"):
        raise ValueError(f"init must be 'auto', 'gaussian', 'random' or an array (L, d), got {init!r}")
    d = source[0].shape[1]
    if init == "random" or (init == "auto" and L > d):
        A = host_generator(nx, rng).standard_normal((L, d))
        return Orthonormal().project(A) if isinstance(cons, SpectralBall) else A
    if L > d:
        raise ValueError(f"init='gaussian' gives at most d = {d} rows, got n_projections={L}")
    (X, a), (Y, b) = source, target
    if d > len(X) + len(Y) >= L:
        span = np.linalg.qr(np.concatenate([X, Y]).T)[0]
        frame = gaussian_frame(X @ span, Y @ span, a, b) @ span.T
    else:
        frame = gaussian_frame(X, Y, a, b)
    costs = evaluate(frame)[0]
    diff = a @ X - b @ Y
    rounding = 4 * eps * np.maximum(abs(X).max(0), abs(Y).max(0))
    if L == 1 and (abs(diff) > rounding).any():
        direction = (diff / np.linalg.norm(diff))[None]
        if evaluate(direction)[0][0] > costs.max():
            return direction
    return frame[np.argsort(-costs, kind="stable")[:L]]


def _ascend(evaluate, project, A, step, max_iter, rtol, patience):
    """Projected gradient ascent with backtracking from ``project(A)``: ``(A, accepted steps, converged)``."""
    A = project(A)
    costs, G = evaluate(A)
    value, smallest_step = float(costs.sum()), 1e-16 * step
    calm = n_iter = 0
    while n_iter < max_iter:
        A_new = project(A + step * G)
        costs, G_new = evaluate(A_new)
        value_new = float(costs.sum())
        if value_new >= value:
            calm = calm + 1 if value_new - value <= rtol * abs(value_new) else 0
            A, G, value = A_new, G_new, value_new
            n_iter += 1
            if calm >= patience:
                return A, n_iter, True
            step *= 1.5
        elif step < smallest_step:
            return A, n_iter, True
        else:
            step *= 0.5
    return A, n_iter, False


@takes_options_of(optimize_slices, "n_projections", "constraint")
def max_sliced_wasserstein(X: Array, Y: Array, a: Array | None = None, b: Array | None = None, *, p: float = 2,
                           **kw) -> Array:
    """Max sliced p-Wasserstein distance ``max_theta W_p(theta # mu, theta # nu)`` over unit directions.

    One projected gradient ascent on the sphere (:func:`optimize_slices` with
    ``constraint="sphere"``), started at the best direction among the Gaussian
    frame and the mean difference. Keyword arguments are those of
    :func:`optimize_slices` (``init``, ``max_iter``, ``rtol``, ``patience``,
    ``rng``). The ``Max`` reducer of :func:`~sliced_transport.sliced_cost`
    takes the maximum over sampled directions instead.

    It needs the values of the arrays, so it does not run inside ``jax.jit``.

    Returns
    -------
    scalar array
        A lower bound of the true maximum (a local maximum of the ascent).

    References
    ----------
    I. Deshpande et al. Max-sliced Wasserstein distance and its use for GANs. CVPR 2019.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X = np.array([[0.0, 0.0], [2.0, 0.0], [5.0, 0.0]])
    >>> Y = X + np.array([0.0, 4.0])  # every point moves by 4
    >>> round(float(st.max_sliced_wasserstein(X, Y)), 3)
    4.0
    """
    if "n_projections" in kw:
        raise TypeError("max_sliced_wasserstein optimizes one direction and takes no n_projections; for the maximum "
                        "over sampled directions use sliced_wasserstein(X, Y, reduce='max')")
    return _root(optimize_slices(X, Y, a, b, constraint="sphere", n_projections=1, p=p, **kw).value, p)


@takes_options_of(optimize_slices, "n_projections", "constraint")
def max_k_sliced_wasserstein(X: Array, Y: Array, a: Array | None = None, b: Array | None = None, *, k: int,
                             p: float = 2, **kw) -> Array:
    """Max-K sliced p-Wasserstein distance: K orthonormal directions, average of their ``W_p^p``, p-th root.

    ``max-K-SW_p^p = max_{Theta Theta^T = I_k} (1 / k) sum_l W_p^p(P_theta_l # mu, P_theta_l # nu)``.
    ``k`` is the number of directions, at most d. Other options: ``init``, ``max_iter``, ``rtol``,
    ``patience`` and ``rng`` of :func:`optimize_slices`.

    It needs the values of the arrays, so it does not run inside ``jax.jit``.

    Returns
    -------
    array ()
        The distance, with the root ``1/p``. Differentiable, with the directions held fixed. It is a lower bound of the
        maximum, because the ascent can stop at a local one.

    References
    ----------
    B. Dai, U. Seljak. Sliced iterative normalizing flows. ICML 2021.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X = np.random.default_rng(0).normal(size=(40, 3))
    >>> Y = X + np.array([4.0, 4.0, 0.0])
    >>> round(float(st.max_k_sliced_wasserstein(X, Y, k=2)), 3)  # the root of (4^2 + 4^2) / 2
    4.0
    """
    if "n_projections" in kw:
        raise TypeError("max_k_sliced_wasserstein takes no n_projections: k is the number of directions")
    k, d = int(k), np.shape(X)[-1:]
    if k < 1 or d and k > d[0]:
        raise ValueError(f"k must be between 1 and the number of columns of X, got k={k} for shape {np.shape(X)}")
    total = optimize_slices(X, Y, a, b, constraint="orthonormal", n_projections=k, p=p, **kw).value
    nx = get_backend(total)
    return _root(nx.astype(total / k, nx.dtype(total)), p)


@takes_options_of(optimize_slices, "p", "constraint")
def optimal_sliced_wasserstein(X: Array, Y: Array, a: Array | None = None, b: Array | None = None, *,
                               n_projections: int | None = None, orthonormal: bool = False, **kw) -> Array:
    """Optimal Sliced Wasserstein distance ``OSW_{2,L}`` with linear projections.

    ``OSW_{2,L}^2 = max_{|Theta|_op <= 1} sum_{l <= L} W_2^2(P_theta_l # mu, P_theta_l # nu)``, a
    lower bound of ``W_2^2(mu, nu)`` computed from sorts only. The maximum
    does not decrease with L; the computed value is a local maximum.

    It needs the values of the arrays, so it does not run inside ``jax.jit``.

    Parameters
    ----------
    X, Y, a, b
        As in :func:`optimize_slices`.
    n_projections : int, optional
        Number L of projections (default d). More than d projections can be
        tighter; they start from a random tight frame.
    orthonormal : bool
        Restrict ``Theta`` to orthonormal rows (o-OSW, whose square
        equals ``L max-L-SW_2^2``); needs ``L <= d``.
    **kw
        ``init``, ``max_iter``, ``rtol``, ``patience``, ``rng`` of
        :func:`optimize_slices`.

    Returns
    -------
    scalar array
        ``OSW_{2,L}`` (the square root of the maximized sum), at most
        ``W_2(mu, nu)``. Use :func:`optimize_slices` for the slicing matrix
        and the per-row costs.

    References
    ----------
    K. Nguyen. Optimal sliced Wasserstein via slicing measures. arXiv:2612.38371, 2026.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    >>> Y = X * [1.0, 2.0] + [3.0, 0.0]  # every point moves by (3, 1) or (3, -1)
    >>> round(float(st.optimal_sliced_wasserstein(X, Y)), 3)
    3.162
    """
    if "p" in kw or "constraint" in kw:
        raise TypeError("optimal_sliced_wasserstein is defined for p = 2; use optimize_slices for other settings")
    res = optimize_slices(X, Y, a, b, constraint="orthonormal" if orthonormal else "spectral",
                          n_projections=n_projections, p=2.0, **kw)
    return _root(res.value, 2)
