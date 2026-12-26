# SPDX-License-Identifier: MIT
"""Sliced-regularized optimal transport (SROT).

Entropic optimal transport regularized towards a *sliced* reference coupling
instead of the independent coupling ``a b^T`` (K. Nguyen, *Sliced-Regularized
Optimal Transport*, arXiv:2604.23944, 2026)::

    pi* = argmin_{pi in Pi(a, b)}  <pi, C> + eps KL(pi || pi_ref),

    pi_ref = (1 - delta) pi_SOT + delta a b^T / M,

where ``M`` is the total mass (1 by default) and ``pi_SOT`` is the sliced plan (the reducer-weighted average of the 1D
optimal plans of L random projections, :func:`sliced_transport.sliced_plan`). The problem
is solved by Sinkhorn iterations with the kernel ``Q = pi_ref * exp(-C / eps)``.
With ``pi_ref = a b^T`` it is the usual entropic OT; in
general it is entropic OT with the shifted cost ``C - eps log(pi_ref)``.

Functions
---------
- :func:`sqeuclidean_cost`: accurate squared Euclidean cost matrix.
- :func:`sliced_reference_plan`: the dense reference ``pi_ref``.
- :func:`sliced_regularized_ot`: SROT value (and plan) between point clouds.
- :func:`sparse_sliced_regularized_ot`: the sparse variant (``delta = 0``). The
  sliced plan has at most ``L (n + m)`` entries and the SROT plan lives on its
  support, so the kernel is stored on those entries only: an iteration costs
  ``O(L (n + m))`` instead of ``O(n m)`` and no (n, m) array is formed.

Gradients: everything is written with backend ops, so torch autograd and
``jax.grad`` differentiate through the unrolled Sinkhorn iterations (with
respect to ``X``, ``Y`` through the cost matrix). The reference plan is a
constant (stop-gradient), as in the reference implementation. With a fixed
iteration count (``tol=None``) all functions are jit- and vmap-safe on JAX.
"""

from __future__ import annotations

import math
import numbers
import warnings
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np

from ._options import user_line
from .backends import get_backend
from .lifted import Euclidean
from .metric import _as_points
from .plan import SlicedPlan, sliced_plan
from .reducers import Softmin, as_reducer
from .solvers._common import (
    _as_float,
    _cast_like,
    _check_objective,
    _iota,
    _prepare_clouds,
    _prepare_weights,
    _uniform,
    _wide_int,
)

__all__ = [
    "sliced_reference_plan", "sliced_regularized_ot", "sparse_sliced_regularized_ot", "sqeuclidean_cost",
]

Array = Any

_NEG_INF = float("-inf")
_FINAL_RTOL = 1e-6
_BLOCK_ELEMS = 1 << 24


def _reducer(reduce, temperature):
    if isinstance(reduce, str) and reduce == "softmin":
        return Softmin(temperature)
    return as_reducer(reduce)


def _check_delta(delta):
    if not 0.0 <= float(delta) < 1.0:
        raise ValueError(f"delta must satisfy 0 <= delta < 1, got {delta}")
    return float(delta)


def _check_solver_options(eps, n_iter, check_every):
    if eps is None or isinstance(eps, str) or isinstance(eps, numbers.Real) and not eps > 0:
        raise ValueError(f"eps must be a number > 0, got {eps!r}")
    if int(n_iter) < 0 or int(check_every) < 1:
        raise ValueError(f"n_iter must be >= 0 and check_every >= 1, got {n_iter}, {check_every}")


def _weights(nx, w, n, like, name):
    """Weights cast to ``like``'s dtype and device (uniform if None)."""
    if w is None:
        return _uniform(nx, n, like)
    return _prepare_weights(nx, w, nx.full((n,), 0.0, like=like), name)


def _mix(nx, pi, a, b, delta):
    """(1 - delta) pi + delta a b^T / mass, a coupling of a and b."""
    if delta == 0.0:
        return pi
    return (1.0 - delta) * pi + delta * (a[:, None] * (b / nx.sum(b))[None, :])


def _total(nx, M):
    """Sum of all the entries of a dense plan (n, m) or of the values (K,) of a sparse one."""
    return nx.sum(M) if len(M.shape) == 1 else nx.sum(nx.sum(M))


def _kl(nx, pi, pi_ref):
    """Generalized KL(pi || pi_ref) = sum pi log(pi / pi_ref) - pi + pi_ref (0 log 0 = 0)."""
    tiny = nx.full((), nx.finfo_tiny(pi), like=pi)
    pos, one, ref = pi > tiny, 0.0 * pi + 1.0, nx.maximum(pi_ref, tiny)
    change = (pi - ref) / ref
    near = abs(change) < 0.5
    ratio = nx.where(near, nx.log1p(nx.where(near, change, 0.0 * change)),
                     nx.log(nx.where(pos, pi, one)) - nx.log(nx.where(pos, ref, one)))
    return _total(nx, pi * ratio - (pi - ref))


def _objective_value(nx, plan, C, ref, eps, objective):
    """``<plan, C>``, plus ``eps KL(plan || ref)`` for the "regularized" objective."""
    value = _total(nx, plan * C)
    return nx.astype(value + eps * _kl(nx, plan, ref), nx.dtype(value)) if objective == "regularized" else value


def _ground_cost(nx, ground_cost, X, Y):
    """Ground cost of all pairs, shape (n, m)."""
    n, m = X.shape[0], Y.shape[0]
    if isinstance(ground_cost, str) and ground_cost == "sqeuclidean":
        return sqeuclidean_cost(X, Y)
    if hasattr(ground_cost, "shape"):
        return _cost_matrix(nx, ground_cost, X, Y)
    one = nx.astype(nx.full((1,), 1, like=X), _wide_int(nx)[0])
    i = nx.broadcast_to(_iota(nx, n, one)[:, None], (n, m)).reshape(-1)
    j = nx.broadcast_to(_iota(nx, m, one)[None, :], (n, m)).reshape(-1)
    return _pair_costs(nx, ground_cost, X, Y, i, j).reshape(n, m)


def _cost_matrix(nx, C, X, Y):
    if tuple(C.shape) != (X.shape[0], Y.shape[0]):
        raise ValueError(f"the cost matrix must have shape {(X.shape[0], Y.shape[0])}, got {tuple(C.shape)}")
    return _cast_like(nx, C, X)


def sqeuclidean_cost(X: Array, Y: Array) -> Array:
    """Squared Euclidean cost matrix ``C[i, j] = sum_k (X[i, k] - Y[j, k])^2``.

    Computed from explicit coordinate differences (in blocks of coordinates
    bounding the temporary to about 2^24 entries), not from the expansion
    ``|x|^2 + |y|^2 - 2 <x, y>``, which
    loses relative accuracy through cancellation for nearby points. The result
    is exactly zero for identical points and is differentiable everywhere.

    Parameters
    ----------
    X, Y : arrays (n, d), (m, d)
        Point clouds (Y is cast to X's dtype and device).

    Returns
    -------
    array (n, m)

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([[3.0, 4.0], [1.0, 1.0], [0.0, 2.0]])
    >>> st.sqeuclidean_cost(X, Y).tolist()
    [[25.0, 2.0, 4.0], [13.0, 0.0, 2.0]]
    """
    nx, X, Y = _prepare_clouds(X, Y)
    n, d = X.shape
    m = Y.shape[0]
    block = max(1, min(d, _BLOCK_ELEMS // max(1, n * m)))
    C = None
    for k in range(0, d, block):
        D = X[:, None, k:k + block] - Y[None, :, k:k + block]
        part = nx.sum(D * D)
        C = part if C is None else C + part
    return C


def sliced_reference_plan(
    X: Array,
    Y: Array,
    a: Array | None = None,
    b: Array | None = None,
    *,
    projection=None,
    n_projections: int = 50,
    theta: Array | None = None,
    sampler=None,
    rng=None,
    cost=2.0,
    reduce="mean",
    temperature: float = 0.05,
    delta: float = 1e-8,
) -> Array:
    """Dense sliced reference coupling of SROT.

    ``pi_ref = (1 - delta) pi_SOT + delta a b^T / M`` with ``M`` the total mass and ``pi_SOT`` the sliced
    plan ``sum_l omega_l pi^l`` (:func:`sliced_transport.sliced_plan`), the
    weighted average of the 1D optimal plans of the L projections, read as
    couplings of the original points. ``pi_ref`` is a coupling of ``a`` and ``b``; for ``delta > 0`` and
    positive weights all its entries are positive (Nguyen, 2026, Sec. 3).

    Parameters
    ----------
    X, Y : arrays (n, d), (m, d)
        Support points.
    a, b : arrays (n,), (m,), optional
        Weights with equal total mass (uniform if None).
    projection, n_projections, theta, sampler, rng, cost
        As in :func:`sliced_transport.sliced_cost`. The reference code draws
        ``theta = rng.standard_normal((L, d))`` normalized to unit rows; pass
        that array as ``theta`` to reproduce it.
    reduce : {"mean", "softmin", "min", "max", "softmax"} or reducer
        Projection weights ``omega`` (``SlicedPlan.slice_weights``). ``"mean"``:
        ``1/L`` (the paper's default). ``"softmin"``:
        ``softmax(-cost_l / temperature)`` over the per-projection 1D costs
        ``cost_l`` (with ``cost=2.0``, ``cost_l``
        is the squared 2-Wasserstein distance of projection l).
    temperature : float
        Softmin temperature (> 0); only used with ``reduce="softmin"``.
    delta : float
        Mixing weight ``0 <= delta < 1`` of the independent coupling.

    Returns
    -------
    array (n, m)
        The reference plan, without gradient.

    References
    ----------
    K. Nguyen. Sliced-Regularized Optimal Transport. arXiv:2604.23944, 2026.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> rng = np.random.default_rng(0)
    >>> X, Y = rng.normal(size=(8, 2)), rng.normal(size=(5, 2))
    >>> P = st.sliced_reference_plan(X, Y, delta=0.01, rng=0)
    >>> P.shape, bool((P > 0).all()), np.allclose(P.sum(0), 1 / 5)
    ((8, 5), True, True)
    """
    delta = _check_delta(delta)
    reducer = _reducer(reduce, temperature)
    projection, X, Y = _as_points(X, Y, projection)
    nx, X, Y = _prepare_clouds(X, Y, a, b, theta)
    pi = sliced_plan(X, Y, a, b, projection=projection, n_projections=n_projections, theta=theta,
                     sampler=sampler, rng=rng, cost=cost, reduce=reducer, output="dense")
    if delta > 0.0:
        a = _weights(nx, a, X.shape[0], X, "a")
        b = _weights(nx, b, Y.shape[0], X, "b")
        pi = _mix(nx, pi, a, b, delta)
    return nx.stop_gradient(pi)


def _log_weights(nx, w):
    """log(w), -inf with zero gradient (not NaN) where w is 0."""
    pos = w > 0.0
    return nx.where(pos, nx.log(nx.where(pos, w, 1.0)), _NEG_INF)


class _DenseEntries:
    """Kernels stored as matrices (n, m)."""

    def __init__(self, nx, a, b, ref):
        self.nx = nx
        support = nx.where((ref > 0.0) & (a[:, None] > 0.0) & (b[None, :] > 0.0), 1.0, 0.0 * ref)
        self.rows, self.cols = nx.sum(support) > 0.0, nx.sum(support.T) > 0.0

    def expand(self, u, v):
        """u and v on the entries."""
        return u[:, None], v[None, :]

    def sums(self, w):
        """Sums of the rows and of the columns."""
        return self.nx.sum(w), self.nx.sum(w.T)

    def products(self, K):
        """The functions ``v -> K v`` and ``u -> K^T u``."""
        KT = K.T
        return lambda v: self.nx.matmul(K, v), lambda u: self.nx.matmul(KT, u)

    def log_products(self, logK):
        """The same products in the log domain; 0 for the rows and the columns without support."""
        nx, rows, cols = self.nx, self.rows, self.cols
        by_row, by_col = nx.where(rows[:, None], logK, 0.0), nx.where(cols[:, None], logK.T, 0.0)
        return (lambda beta: nx.where(rows, nx.logsumexp(by_row + beta), 0.0),
                lambda alpha: nx.where(cols, nx.logsumexp(by_col + alpha), 0.0))


class _SparseEntries:
    """Kernels stored as the values (K,) of the pairs ``(i[k], j[k])``, with the methods of :class:`_DenseEntries`."""

    def __init__(self, nx, plan):
        self.nx, self.n, self.m, self.i, self.j = nx, plan.n, plan.m, plan.i, plan.j

    def expand(self, u, v):
        return self.nx.take(u, self.i), self.nx.take(v, self.j)

    def sums(self, w):
        return self.nx.scatter_add_rows(self.n, self.i, w), self.nx.scatter_add_rows(self.m, self.j, w)

    def products(self, K):
        nx, i, j = self.nx, self.i, self.j
        return (lambda v: nx.scatter_add_rows(self.n, i, K * nx.take(v, j)),
                lambda u: nx.scatter_add_rows(self.m, j, K * nx.take(u, i)))

    def log_products(self, logK):
        nx, i, j = self.nx, self.i, self.j

        def lse(rows, idx, x):
            out = nx.segment_logsumexp(rows, idx, x)
            return nx.where(out > _NEG_INF, out, 0.0)
        return (lambda beta: lse(self.n, i, logK + nx.take(beta, j)),
                lambda alpha: lse(self.m, j, logK + nx.take(alpha, i)))


def _log_domain_solver(nx, entries, a, b, C, ref, eps):
    """Stabilized iterations on (log u, log v); zeros of the reference give log K = -inf."""
    pos = ref > 0.0
    logK = nx.where(pos, nx.log(nx.where(pos, ref, 1.0)) - C / eps, _NEG_INF)
    log_a, log_b = _log_weights(nx, a), _log_weights(nx, b)
    row_lse, col_lse = entries.log_products(logK)

    def body(_, state):
        alpha = log_a - row_lse(state[1])
        return alpha, log_b - col_lse(alpha)

    def plan(state):
        alpha, beta = entries.expand(*state)
        return nx.exp(logK + alpha + beta)

    def potentials(state):
        return eps * state[0], eps * state[1]

    init = (nx.zeros(tuple(a.shape), like=C), nx.zeros(tuple(b.shape), like=C))
    return init, body, plan, potentials


_ABSORB_EVERY = 50


def _absorbing_loop(nx, entries, a, b, body, plan, k, state):
    """``k`` iterations of ``body`` with the potentials absorbed in the kernel.

    Between two absorptions, an iteration is two products with the kernel ``plan(state)`` instead of two log-sum-exps.
    If a scaling leaves the safe range of the floating-point numbers, the block is computed again by ``body`` and
    shorter blocks. See B. Schmitzer. Stabilized sparse scaling algorithms for entropy regularized transport problems.
    SIAM Journal on Scientific Computing 41(3), 2019.
    """
    limit = -0.25 * math.log(nx.finfo_tiny(a))

    def scaling(w):
        pos = w > 0.0
        log_w, lost = nx.log(nx.where(pos, w, 1.0)), nx.where(pos, 0.0 * w + math.inf, 0.0)

        def scale(r):
            used = pos & (r > 0.0)
            log_u = log_w - nx.log(nx.where(used, r, 1.0))
            size = nx.amax(nx.where(used, abs(nx.stop_gradient(log_u)), lost))
            return nx.where(used, nx.exp(log_u), 0.0), size
        return scale

    scale_a, scale_b = scaling(a), scaling(b)

    block = _ABSORB_EVERY
    while k > 0:
        steps = min(k, block)
        row_sums, col_sums = entries.products(plan(state))
        v, size = 0.0 * b + 1.0, nx.full((), 0.0, like=b)
        with np.errstate(over="ignore", invalid="ignore"):
            for _ in range(steps):
                u, size_u = scale_a(row_sums(v))
                v, size_v = scale_b(col_sums(u))
                size = nx.maximum(size, nx.maximum(size_u, size_v))
        if float(nx.to_numpy(size)) < limit:
            state = state[0] + _log_weights(nx, u), state[1] + _log_weights(nx, v)
            k, block = k - steps, min(2 * block, _ABSORB_EVERY)
        else:
            state = body(0, state)
            k, block = k - 1, max(1, block // 2)
    return state


def _scaling_solver(nx, entries, a, b, C, ref, eps):
    """Plain scaling iterations (kernel floored at 1e-300 where the reference is positive)."""
    floor = nx.full((), max(1e-300, nx.finfo_tiny(C)), like=C)
    K = nx.where(ref > 0.0, nx.maximum(ref * nx.exp(-C / eps), floor), 0.0 * C)
    row_sums, col_sums = entries.products(K)

    def ratio(w, total):
        """w / total; the gradient of an empty row without weight is 0, not 0 / 0."""
        total = nx.where((w > 0.0) | (total > floor), nx.maximum(total, floor), 1.0)
        fixed = nx.stop_gradient(total)
        return w / fixed * nx.exp(nx.log(fixed) - nx.log(total))

    def body(_, state):
        u = ratio(a, row_sums(state[1]))
        return u, ratio(b, col_sums(u))

    def plan(state):
        u, v = entries.expand(*state)
        return u * K * v

    def potentials(state):
        return eps * nx.log(state[0]), eps * nx.log(state[1])

    init = (nx.full(tuple(a.shape), 1.0, like=C), nx.full(tuple(b.shape), 1.0, like=C))
    return init, body, plan, potentials


def _prepare_sinkhorn(a, b, C, pi_ref, eps, n_iter, check_every):
    """Validated ``(nx, a, b, C, pi_ref)``: float C (n, m), constant pi_ref of C's dtype, weights."""
    _check_solver_options(eps, n_iter, check_every)
    nx = get_backend(a, b, C, pi_ref)
    C = _as_float(nx, C)
    if len(C.shape) != 2:
        raise ValueError(f"C must have shape (n, m), got {tuple(C.shape)}")
    n, m = C.shape
    pi_ref = nx.stop_gradient(_cast_like(nx, pi_ref, C))
    if tuple(pi_ref.shape) != (n, m):
        raise ValueError(f"pi_ref has shape {tuple(pi_ref.shape)}, expected {(n, m)}")
    return nx, _weights(nx, a, n, C, "a"), _weights(nx, b, m, C, "b"), C, pi_ref


def _sinkhorn(nx, a, b, C, pi_ref, eps, n_iter, tol, check_every, log_domain, return_log, warn):
    """Sinkhorn iterations with the kernel ``pi_ref * exp(-C / eps)``; returns ``(plan, log or None, issue or None)``.

    ``issue`` describes a run that stopped at ``n_iter`` without converging
    (only computed when ``warn``; see :func:`sliced_regularized_ot`).
    """
    return _iterate(nx, _DenseEntries(nx, a, b, pi_ref), a, b, C, pi_ref, eps, n_iter, tol, check_every, log_domain,
                    return_log, warn)


def _iterate(nx, entries, a, b, C, ref, eps, n_iter, tol, check_every, log_domain, return_log, warn):
    """Sinkhorn on a dense or a sparse kernel, stored as ``entries`` says; see :func:`_sinkhorn`.

    ``return_log`` (potentials and error history) serves the tests and benchmarks.
    """
    make = _log_domain_solver if log_domain else _scaling_solver
    state, body, plan_of, potentials = make(nx, entries, a, b, C, ref, eps)

    absorb = log_domain and (nx.name == "numpy" or
                             nx.name == "torch" and nx.is_concrete(C) and not nx.in_functorch())

    def iterate(k, state):
        if absorb:
            return _absorbing_loop(nx, entries, a, b, body, plan_of, k, state)
        return nx.fori_loop(k, body, state, reused=True)

    def error_of(plan):
        """``max(max_i |(pi 1)_i - a_i|, max_j |(pi^T 1)_j - b_j|)``."""
        rows, cols = entries.sums(plan)
        return nx.maximum(nx.amax(abs(rows - a)), nx.amax(abs(cols - b)))

    history = None
    issue = None
    if tol is None:
        state = iterate(int(n_iter), state)
        done = int(n_iter)
    else:
        if not nx.is_concrete(C):
            raise ValueError("tol is not supported inside jax transformations (jit, grad, vmap); use tol=None")
        history, done, err = [], 0, None
        while done < int(n_iter):
            k = min(int(check_every), int(n_iter) - done)
            state = iterate(k, state)
            done += k
            err = float(nx.to_numpy(error_of(plan_of(state))))
            history.append((done, err))
            if err < tol:
                break
        if warn and err is not None and not err < tol:
            issue = f"marginal error {err:.3g} >= tol={tol:g} after n_iter={done}"
    plan = plan_of(state)
    readable = nx.name == "numpy" or nx.name == "torch" and nx.is_concrete(C) and not nx.in_functorch()
    if warn and tol is None and readable and int(n_iter) > 0:
        err = float(nx.to_numpy(nx.stop_gradient(error_of(plan))))
        mass = float(nx.to_numpy(nx.stop_gradient(nx.sum(a))))
        if not err <= _FINAL_RTOL * mass:
            issue = f"marginal error {err:.3g} > {_FINAL_RTOL:g} * mass after n_iter={done} (tol=None)"
    if not return_log:
        return plan, None, issue
    f, g = potentials(state)
    log = {"f": f, "g": g, "err": error_of(plan), "n_iter": done, "history": history}
    return plan, log, issue


def _warn_not_converged(func, issues):
    """One UserWarning for the non-converged Sinkhorn runs of a call."""
    warnings.warn(
        f"{func}: Sinkhorn stopped before converging ({'; '.join(issues)}). Increase n_iter (iterations "
        "grow roughly like 1 / eps) or eps, pass tol to stop early once converged, or warn=False to silence.",
        UserWarning, stacklevel=user_line())


def sliced_regularized_ot(
    X: Array,
    Y: Array,
    a: Array | None = None,
    b: Array | None = None,
    *,
    eps: float,
    ground_cost: str | Callable | Array = "sqeuclidean",
    objective: str = "regularized",
    projection=None,
    n_projections: int = 50,
    theta: Array | None = None,
    sampler=None,
    rng=None,
    cost=2.0,
    reduce="mean",
    temperature: float = 0.05,
    delta: float = 1e-8,
    n_iter: int = 1000,
    tol: float | None = None,
    check_every: int = 10,
    log_domain: bool = True,
    return_plan: bool = False,
    warn: bool = True,
) -> Array:
    """Sliced-regularized OT between weighted point clouds.

    Builds the sliced reference ``pi_ref`` (:func:`sliced_reference_plan`),
    runs Sinkhorn with the kernel ``pi_ref * exp(-C / eps)`` on the ground
    cost ``C`` (Nguyen, 2026, Algorithm 2) and returns the SROT functional
    (Definition B.1 there)::

        OT_{eps,SOT}(mu, nu) = <pi, C> + eps KL(pi || pi_ref)

    (``objective="regularized"``), or the transport cost ``<pi, C>`` of the
    plan (``objective="transport"``).

    Parameters
    ----------
    X, Y : arrays (n, d), (m, d)
        Support points.
    a, b : arrays (n,), (m,), optional
        Weights with equal total mass (uniform if None).
    eps : float
        Regularization strength (> 0).
    ground_cost : "sqeuclidean", callable c(x, y), or array (n, m)
        ``"sqeuclidean"``, a function of pairs of points mapping rows
        (K, d), (K, d) to (K,), e.g. ``sliced_transport.lifted.Euclidean(p)``,
        or a cost matrix computed before.
    objective : {"regularized", "transport"}
        Value returned (see above).
    projection, n_projections, theta, sampler, rng, cost, reduce, temperature, delta
        Reference plan options, see :func:`sliced_reference_plan`.
    n_iter : int
        Number of iterations (one iteration updates u then v), or the maximum
        number when ``tol`` is given.
    tol : float, optional
        Stop when the marginal error
        ``max(max_i abs((pi 1)_i - a_i), max_j abs((pi^T 1)_j - b_j))`` is below
        ``tol``, checked every ``check_every`` iterations. Needs concrete
        values (numpy, torch, eager jax); with the default ``None`` exactly
        ``n_iter`` iterations run and the function is jit-safe.
    check_every : int
        Iterations between two error checks when ``tol`` is given.
    log_domain : bool
        ``True`` (default): stabilized iterations on the logarithms of the
        scalings, valid for any ``eps`` (zeros of the reference handled exactly). ``False``: the
        plain scaling iterations of the reference code; faster and lighter for
        autograd, but ``exp(-C / eps)`` underflows for small ``eps``, and the
        result is then wrong, without a warning.
    warn : bool
        Emit one ``UserWarning`` when the iterations stop at ``n_iter``
        without converging: with ``tol``, when the error never fell below
        ``tol``; with ``tol=None`` (numpy and eager torch only), when the
        final marginal error exceeds ``1e-6`` times the total mass (this
        costs one extra marginal evaluation and, on CUDA, a host sync). Never
        checked inside jax transformations or ``torch.compile``.
    return_plan : bool
        Also return the plan (n, m).

    Returns
    -------
    value : scalar array
    plan : array (n, m), only if ``return_plan``

    Notes
    -----
    Choosing ``eps``, ``n_iter`` and ``tol``: the number of iterations grows
    when ``eps`` decreases. Median measured with ``tol=1e-6`` (marginal error,
    probability weights) for n = 200 Gaussian points and ``eps`` relative to
    the mean of ``C``: ``eps / mean(C) = 1``: 15 iterations; ``0.1``: 55 (up
    to 4800); ``0.03``: 3300; ``0.01``: 5200; ``0.003``: 11000.
    The default ``n_iter=1000`` is usually enough for ``eps >= 0.1 mean(C)``; for smaller
    ``eps`` pass ``tol=1e-6`` with ``n_iter`` of order ``100 mean(C) / eps``
    (eager), or a fixed larger ``n_iter`` under jit.

    Differentiable with respect to ``X`` and ``Y`` through the cost matrix and
    the unrolled Sinkhorn iterations; the reference plan is a constant.
    With autograd, JAX and ``torch.func`` keep one (n, m) buffer per log-domain
    iteration; the plain iterations keep vectors only.

    References
    ----------
    K. Nguyen. Sliced-Regularized Optimal Transport. arXiv:2604.23944, 2026.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> rng = np.random.default_rng(0)
    >>> X, Y = rng.normal(size=(30, 2)), rng.normal(size=(20, 2)) + 2
    >>> value, P = st.sliced_regularized_ot(X, Y, eps=1.0, rng=0, return_plan=True)
    >>> round(float(value), 3), P.shape, np.allclose(P.sum(1), 1 / 30)
    (9.482, (30, 20), True)
    """
    _check_objective(objective)
    projection, X, Y = _as_points(X, Y, projection)
    nx, X, Y = _prepare_clouds(X, Y, a, b, theta)
    pi_ref = sliced_reference_plan(X, Y, a, b, projection=projection, n_projections=n_projections,
                                   theta=theta, sampler=sampler, rng=rng, cost=cost, reduce=reduce,
                                   temperature=temperature, delta=delta)
    a = _weights(nx, a, X.shape[0], X, "a")
    b = _weights(nx, b, Y.shape[0], X, "b")
    C = _ground_cost(nx, ground_cost, X, Y)
    nx, a, b, C, pi_ref = _prepare_sinkhorn(a, b, C, pi_ref, eps, n_iter, check_every)
    plan, _, issue = _sinkhorn(nx, a, b, C, pi_ref, eps, n_iter, tol, check_every, log_domain, False, warn)
    value = _objective_value(nx, plan, C, pi_ref, eps, objective)
    if issue is not None:
        _warn_not_converged("sliced_regularized_ot", [issue])
    return (value, plan) if return_plan else value


def _sparse_sinkhorn(a, b, C, ref, eps, n_iter, tol, check_every, log_domain, return_log, warn):
    """``(nx, C, plan values, log, issue)`` of Sinkhorn on the entries of the COO reference ``ref``."""
    _check_solver_options(eps, n_iter, check_every)
    if not isinstance(ref, SlicedPlan):
        raise TypeError(f"ref must be a SlicedPlan (sliced_plan(..., output='coo')), got {type(ref)!r}")
    nx = get_backend(a, b, C, ref.w)
    C = _as_float(nx, C)
    w = nx.stop_gradient(_cast_like(nx, ref.w, C))
    if len(C.shape) != 1 or tuple(C.shape) != tuple(w.shape):
        raise ValueError(f"C must hold one cost per entry of ref, shape {tuple(w.shape)}, got {tuple(C.shape)}")
    a = _weights(nx, a, ref.n, C, "a")
    b = _weights(nx, b, ref.m, C, "b")
    values, log, issue = _iterate(nx, _SparseEntries(nx, ref), a, b, C, w, eps, n_iter, tol, check_every, log_domain,
                                  return_log, warn)
    return nx, C, w, values, log, issue


def _pair_costs(nx, ground_cost, X, Y, i, j):
    """Ground cost of the pairs ``(X[i[k]], Y[j[k]])``, shape (K,)."""
    options = "'sqeuclidean', a function c(x, y) of pairs of points, or an (n, m) cost matrix"
    if isinstance(ground_cost, str):
        if ground_cost != "sqeuclidean":
            raise ValueError(f"ground_cost must be {options}; got {ground_cost!r}")
        ground_cost = Euclidean(2.0)
    elif hasattr(ground_cost, "shape"):
        return _cost_matrix(nx, ground_cost, X, Y)[i, j]
    elif not callable(ground_cost):
        raise TypeError(f"ground_cost must be {options}; got {type(ground_cost)!r}")
    K, d = i.shape[0], X.shape[1]
    block = max(1, _BLOCK_ELEMS // max(1, d))
    if K <= block or not nx.is_concrete(X):
        block = max(K, 1)
    parts = []
    for s in range(0, max(K, 1), block):
        x, y = nx.take_rows(X, i[s:s + block]), nx.take_rows(Y, j[s:s + block])
        part = ground_cost(x, y)
        if tuple(part.shape) != (x.shape[0],):
            raise ValueError(f"ground_cost(x, y) must map two (K, d) arrays to the (K,) costs of the pairs "
                             f"(x[k], y[k]); got shape {tuple(part.shape)} for K = {x.shape[0]}. "
                             f"A cost matrix can be passed as an array.")
        parts.append(part)
    return parts[0] if len(parts) == 1 else nx.concat(parts)


def sparse_sliced_regularized_ot(
    X: Array,
    Y: Array,
    a: Array | None = None,
    b: Array | None = None,
    *,
    eps: float,
    ground_cost: str | Callable | Array = "sqeuclidean",
    objective: str = "regularized",
    projection=None,
    n_projections: int = 50,
    theta: Array | None = None,
    sampler=None,
    rng=None,
    cost=2.0,
    reduce="mean",
    temperature: float = 0.05,
    coalesce: bool | None = None,
    n_iter: int = 1000,
    tol: float | None = None,
    check_every: int = 10,
    log_domain: bool = True,
    return_plan: bool = False,
    warn: bool = True,
) -> Array:
    """Sparse sliced-regularized OT between weighted point clouds.

    :func:`sliced_regularized_ot` with ``delta = 0``: the reference is the
    sliced plan itself (``pi_ref = pi_SOT``), which has at most ``L (n + m)``
    non-zero entries, and the SROT plan lives on its support. The ground cost
    is evaluated on those pairs only and Sinkhorn runs on the support:
    time and memory are ``O(L (n + m))`` per
    iteration, and no (n, m) array is formed. The plan is the one of
    :func:`sliced_regularized_ot` with ``delta=0``.

    Parameters
    ----------
    X, Y : arrays (n, d), (m, d)
        Support points.
    a, b : arrays (n,), (m,), optional
        Weights with equal total mass (uniform if None).
    eps : float
        Regularization strength (> 0), in the units of the ground cost.
    ground_cost : "sqeuclidean", callable c(x, y), or array (n, m)
        ``"sqeuclidean"``, a function of pairs of points mapping rows
        (K, d), (K, d) to (K,), e.g. ``sliced_transport.lifted.Euclidean(p)``,
        or a cost matrix computed before.
    objective : {"regularized", "transport"}
        ``<pi, C> + eps KL(pi || pi_SOT)`` or the transport cost ``<pi, C>``.
    projection, n_projections, theta, sampler, rng, cost, reduce, temperature
        Sliced plan options, see :func:`sliced_reference_plan`.
    coalesce : bool, optional
        Merge duplicate pairs of the sliced plan before the iterations
        (:meth:`SlicedPlan.coalesce`): fewer entries, same plan. Needs
        concrete arrays. Default: True when possible, False inside jax
        transformations (the uncoalesced plan has a static size and stays
        jit-safe).
    n_iter, tol, check_every, log_domain, warn
        Solver options, see :func:`sliced_regularized_ot`.
    return_plan : bool
        Also return the plan as a :class:`~sliced_transport.SlicedPlan`.

    Returns
    -------
    value : scalar array
    plan : SlicedPlan, only if ``return_plan``

    Notes
    -----
    The support is as good as the projections: the plan can only use pairs matched
    by some projection, so the cost gap to exact OT decreases with
    ``n_projections`` and does not vanish as ``eps -> 0`` at fixed L. The
    sparse form pays off when ``L (n + m)`` is much smaller than ``n m``.
    Differentiable with respect to ``X`` and ``Y`` through the pair costs and
    the unrolled iterations; the sliced plan is a constant.

    References
    ----------
    K. Nguyen. Sliced-Regularized Optimal Transport. arXiv:2604.23944, 2026.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> rng = np.random.default_rng(0)
    >>> X, Y = rng.normal(size=(100, 2)), rng.normal(size=(80, 2)) + 2
    >>> value, plan = st.sparse_sliced_regularized_ot(X, Y, eps=1.0, rng=0, return_plan=True)
    >>> round(float(value), 3), len(plan.w) < 100 * 80  # only some pairs are stored
    (8.204, True)
    """
    _check_objective(objective)
    projection, X, Y = _as_points(X, Y, projection)
    nx, X, Y = _prepare_clouds(X, Y, a, b, theta)
    ref = sliced_plan(X, Y, a, b, projection=projection, n_projections=n_projections, theta=theta,
                      sampler=sampler, rng=rng, cost=cost, reduce=_reducer(reduce, temperature), output="coo")
    if coalesce is None:
        coalesce = not any(map(nx.static_shapes, (ref.i, ref.j, ref.w)))
    if coalesce:
        ref = ref.coalesce()
    C = _pair_costs(nx, ground_cost, X, Y, ref.i, ref.j)
    nx, C, w, values, _, issue = _sparse_sinkhorn(a, b, C, ref, eps, n_iter, tol, check_every, log_domain, False,
                                                  warn)
    if issue is not None:
        _warn_not_converged("sparse_sliced_regularized_ot", [issue])
    value = _objective_value(nx, values, C, w, eps, objective)
    return (value, replace(ref, w=values)) if return_plan else value
