# SPDX-License-Identifier: MIT
r"""Amortized optimal transport from sliced potentials: learn on some pairs of clouds, predict for new ones.

Experimental: the interface may change.

Entropic OT between ``(X, a)`` and ``(Y, b)`` is solved by a potential f. The dual potentials :math:`f_l` of the
projections are cheap, and f is predicted as a linear combination of them,

.. math::

    \hat f(x_i) = \sum_{l=1}^L w_l f_l(\langle\theta_l, x_i\rangle).

The same projections and the same L coefficients w are used for every pair, so the clouds can have any number of points.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from ._options import all_or_nothing, user_line
from .metric import _prepare, _sample
from .potentials import sliced_potentials
from .regularized import _ground_cost, _log_weights
from .samplers.sphere import _check_sizes
from .solvers._common import _cast_like, _uniform

Array = Any

__all__ = ["AmortizedOT"]


class AmortizedOT:
    r"""Predict entropic OT plans from the potentials of the projections.

    The problem of one pair is :math:`\min_P \langle C, P\rangle + \epsilon \, \mathrm{KL}(P \,|\, a \otimes b)`.

    Parameters
    ----------
    eps : float
        The regularization :math:`\epsilon`, on the scale of the ground cost.
    n_projections : int
        Number L of projections, and of coefficients.
    projection, sampler, rng
        As in :func:`~sliced_transport.sliced_cost`. Every fit draws the projections, the same ones for
        an integer ``rng``, which is 0 by default.
    cost : float or cost
        Cost of the projections.
    ground_cost : "sqeuclidean" or callable
        Cost C of the original problem, as in :func:`~sliced_transport.sliced_regularized_ot`.
    ridge : float
        Penalty on the coefficients, relative to the mean square s of the potentials of the projections:
        ``ridge * s * |w|^2`` for ``method="regression"``, ``ridge * s * |w|^2 / (2 eps)`` for ``"objective"``.

    Attributes
    ----------
    theta : array
        The projections.
    coef : numpy array (L,)
        The coefficients w.

    References
    ----------
    M.-P. Truong, K. Nguyen. Amortized optimal transport from sliced potentials. NeurIPS 2026, arXiv:2604.15114.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> rng = np.random.default_rng(0)
    >>> pairs = [(rng.normal(size=(40, 2)), rng.normal(size=(50, 2)) + rng.normal(size=2)) for _ in range(5)]
    >>> model = st.AmortizedOT(eps=0.5, n_projections=20, rng=0).fit(pairs[:4])
    >>> model.plan(*pairs[4]).shape
    (40, 50)
    """

    def __init__(self, eps, *, n_projections=100, projection=None, sampler=None, rng=0, cost=2.0,
                 ground_cost="sqeuclidean", ridge=1e-3) -> None:
        if not eps > 0 or not ridge >= 0:
            raise ValueError(f"eps must be positive and ridge nonnegative, got {eps}, {ridge}")
        self.eps, self.ridge = float(eps), float(ridge)
        self.n_projections = _check_sizes(n_projections, 1)[0]
        self.projection, self.sampler, self.rng = projection, sampler, rng
        self.cost, self.ground_cost = cost, ground_cost
        self.theta: Any = None
        self.coef: Any = None
        self._d = None

    @all_or_nothing
    def fit(self, pairs, *, method="objective", max_iter=200, tol=1e-6) -> AmortizedOT:
        """Learn the coefficients from pairs of clouds.

        Parameters
        ----------
        pairs : iterable of (X, Y) or (X, Y, a, b)
            The training pairs, with any numbers of points.
        method : {"objective", "regression"}
            ``"objective"`` maximizes the mean dual value of the predictions and needs no solved problem.
            ``"regression"`` solves every training pair with Sinkhorn iterations, then fits its potential by least
            squares.
        max_iter : int
            Maximum number of L-BFGS iterations (``"objective"``), or of blocks of 10 Sinkhorn iterations.
        tol : float
            Relative tolerance of L-BFGS, or marginal error of the Sinkhorn iterations.

        Returns
        -------
        AmortizedOT
            The fitted model itself.
        """
        if method not in ("objective", "regression"):
            raise ValueError(f"method must be 'objective' or 'regression', got {method!r}")
        pairs = list(pairs)
        if any(len(pair) not in (2, 3, 4) or np.ndim(pair[0]) < 2 for pair in pairs):
            raise TypeError("pairs must be a list of (X, Y) or (X, Y, a, b); for one pair, pass [(X, Y)]")
        old, self.theta = self.theta, None
        try:
            problems = [self._problem(*pair) for pair in pairs]
            if not problems:
                raise ValueError("fit needs at least one pair")
        except Exception:
            self.theta = old
            raise
        gram = sum(_weighted_product(p, p.F) for p in problems) / len(problems)
        penalty = self.ridge * np.trace(gram) / len(gram) * np.eye(len(gram))
        if method == "regression":
            target = sum(_weighted_product(p, p.solve(10 * max_iter, tol)[0][:, None])[:, 0] for p in problems)
            self.coef = np.linalg.lstsq(gram + penalty, target / len(problems), rcond=None)[0]
            return self

        from scipy.optimize import minimize

        def loss(w):
            values, grads = zip(*(p.dual(w) for p in problems))
            push = penalty @ w / self.eps
            return (w @ push / 2 - np.mean(values)) / self.eps, (push - np.mean(grads, 0)) / self.eps

        start = np.full(len(gram), 1.0 / len(gram))
        self.coef = minimize(loss, start, jac=True, method="L-BFGS-B", options=dict(maxiter=max_iter, ftol=tol)).x
        return self

    def potentials(self, X, Y, a=None, b=None, *, n_iter=0):
        """The two potentials of a new pair, arrays (n,) and (m,).

        ``n_iter`` Sinkhorn iterations can follow the prediction. With many of them the result
        approaches the exact entropic solution.
        """
        return self._predict(X, Y, a, b, n_iter)[1:]

    def plan(self, X, Y, a=None, b=None, *, n_iter=0, rounding=True):
        """The plan of a new pair, a dense array (n, m).

        Parameters
        ----------
        X, Y, a, b : arrays
            The pair, with weights normalized to sum to 1 (uniform if None).
        n_iter : int
            Number of Sinkhorn iterations after the prediction.
        rounding : bool
            Move the small remaining error of the first marginal, so that both marginals are exact.
        """
        problem, f, g = self._predict(X, Y, a, b, n_iter)
        P = problem.plan(f, g)
        return _round(problem.nx, P, problem.a, problem.b) if rounding else P

    def transport_cost(self, X, Y, a=None, b=None, *, n_iter=0):
        """Cost ``<C, P>`` of :meth:`plan`, a scalar array."""
        problem, f, g = self._predict(X, Y, a, b, n_iter)
        P = _round(problem.nx, problem.plan(f, g), problem.a, problem.b)
        return problem.nx.sum((problem.C * P).reshape(-1))

    def _problem(self, X, Y, a=None, b=None):
        nx, X, Y, a, b, _, projection = _prepare(X, Y, a, b, None, self.projection, batched=False)
        if self.theta is None:
            theta = _sample(X, projection, self.sampler, self.n_projections, self.rng)
            self.theta, self._d = np.asarray(nx.to_numpy(theta)), X.shape[1]
        elif self._d not in (None, X.shape[1]):
            raise ValueError(f"the model is fitted in dimension {self._d}, got points of dimension {X.shape[1]}")
        theta = _cast_like(nx, self.theta, X)
        F = sliced_potentials(X, Y, a, b, cost=self.cost, projection=projection, theta=theta, average=False)[0]
        a, b = (_uniform(nx, len(Z), X) if w is None else w / nx.sum(w) for w, Z in ((a, X), (b, Y)))
        F = nx.matrix_transpose(F)
        C = _ground_cost(nx, self.ground_cost, X, Y)
        return _Problem(nx, F - nx.matmul(a, F)[None], C, a, b, self.eps)

    def _predict(self, X, Y, a, b, n_iter):
        if self.coef is None:
            raise ValueError("call fit first")
        problem = self._problem(X, Y, a, b)
        f = problem.combine(self.coef)
        g = problem.other(f)
        for _ in range(int(n_iter)):
            f = problem.other(g, transpose=True)
            g = problem.other(f)
        return problem, f, g

    def __repr__(self):
        return f"AmortizedOT(eps={self.eps:g}, n_projections={self.n_projections})"


class _Problem:
    """Entropic OT of one pair, with the centered potentials F (n, L) of its projections."""

    def __init__(self, nx, F, C, a, b, eps):
        self.nx, self.F, self.C, self.a, self.b, self.eps = nx, F, C, a, b, eps
        self.log_a, self.log_b = _log_weights(nx, a), _log_weights(nx, b)

    def combine(self, w):
        return self.nx.matmul(self.F, self.nx.astype(self.nx.asarray(w, like=self.F), self.nx.dtype(self.F)))

    def other(self, f, transpose=False):
        """The best second potential for the first one; with ``transpose``, the best first one for the second."""
        C, log_w = (self.C, self.log_b) if transpose else (self.C.T, self.log_a)
        return -self.eps * self.nx.logsumexp(log_w[None] + (f[None] - C) / self.eps)

    def plan(self, f, g):
        return self.nx.exp(self.log_a[:, None] + self.log_b[None] + (f[:, None] + g[None] - self.C) / self.eps)

    def dual(self, w):
        """Dual value at the prediction with coefficients w, and its gradient in w."""
        nx, f = self.nx, self.combine(w)
        g = self.other(f)
        value = nx.sum(self.a * f) + nx.sum(self.b * g)
        gap = self.a - nx.sum(self.plan(f, g))
        return float(value), np.asarray(nx.to_numpy(nx.matmul(gap, self.F)), np.float64)

    def solve(self, n_iter, tol):
        """Sinkhorn iterations until the marginal error is below tol or the rounding errors; f is centered like F."""
        nx, f = self.nx, 0.0 * self.a
        C = nx.where((self.a[:, None] > 0) & (self.b[None] > 0), self.C, 0.0 * self.C)
        tol = max(tol, nx.finfo_eps(self.a) * float(C.max()) / self.eps)
        for k in range(1, max(n_iter, 1) + 1):
            g = self.other(f)
            f = self.other(g, transpose=True)
            if k % 10 == 0 or k >= n_iter:
                error = float(nx.sum(abs(nx.sum(self.plan(f, g).T) - self.b)))
                if error < tol:
                    break
        else:
            warnings.warn(f"AmortizedOT.fit: Sinkhorn stopped with a marginal error of {error:.2g}, above tol={tol:g}: "
                          "increase max_iter or eps", stacklevel=user_line())
        shift = nx.sum(self.a * f)
        return f - shift, g + shift


def _weighted_product(problem, Z):
    """``F^T diag(a) Z`` as a numpy array."""
    nx = problem.nx
    return np.asarray(nx.to_numpy(nx.matmul(problem.F.T, problem.a[:, None] * Z)), np.float64)


def _round(nx, P, a, b):
    """The rounding of Altschuler, Weed and Rigollet (2017) to a plan with the marginals a and b."""
    tiny, zero = nx.full((), nx.finfo_tiny(P), like=P), nx.full((), 0.0, like=P)
    P = P * nx.clip_max(a / nx.maximum(nx.sum(P), tiny), 1.0)[:, None]
    P = P * nx.clip_max(b / nx.maximum(nx.sum(P.T), tiny), 1.0)[None]
    rows, cols = nx.maximum(a - nx.sum(P), zero), nx.maximum(b - nx.sum(P.T), zero)
    return P + rows[:, None] * cols[None] / nx.maximum(nx.sum(rows), tiny)
