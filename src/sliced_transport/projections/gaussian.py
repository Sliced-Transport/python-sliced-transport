# SPDX-License-Identifier: MIT
r"""Projections of Gaussian measures onto the line, for (Gaussian) mixtures.

A Gaussian ``N(m, S)`` in dimension d is encoded as the point ``[m, vec(S)]``
of dimension ``d + d^2`` (:func:`~sliced_transport.encode_gaussians`), so a
mixture is a weighted point cloud and the projections are used like any other.

- :class:`GaussianBusemann`, :class:`GaussianBusemann1D`: Busemann functions
  of geodesic rays of the Bures-Wasserstein space (Bonet, Cazelles, Drumetz,
  Courty, "Busemann Functions in the Wasserstein Space: Existence,
  Closed-Forms, and Applications to Slicing", AISTATS 2026,
  arXiv:2510.04579; Proposition 5 and Corollary 6, Appendix B.2).
- :class:`GaussianMix`, :class:`GaussianSMix`: hybrid projections of the mean
  and of the log covariance (or log projected standard deviation), as in the
  implementation https://github.com/tmp0810/LSOT_GMM.
"""

from __future__ import annotations

from .._matrix import (
    _check_spd,
    _decode,
    _gauss_dim,
    _haar_conjugate,
    _matrix_function,
    _sym,
    _trace,
    _trace_sqrt,
    _unit,
    _wide,
)
from ..backends import get_backend
from ..costs import _root
from .base import _LineProjection


class _GaussianProjection(_LineProjection):
    """Shared parts of the projections of encoded Gaussians onto the line; theta is flat, (L, P)."""

    def param_shape(self, D: int) -> tuple:
        """``(P,)``, for encoded Gaussians of dimension ``D = d + d^2``."""
        return (self._size(_gauss_dim(D)),)

    def check_points(self, nx, X, name):
        """Refuse rows whose covariance matrix is not symmetric, or has a negative eigenvalue."""
        d = _gauss_dim(X.shape[-1])
        _check_spd(nx, X[..., d:], f"the covariance of {name}", singular=True)

    def draw(self, L, D, *, rng, like):
        """L independent random parameters (used by the default sampler)."""
        d, nx = _gauss_dim(D), get_backend(like)
        return self._draw(nx, nx.rng_normal(rng, (L, self._noise(d)), like), d)

    def __call__(self, X, theta):
        """Coordinates (..., L, K) of encoded Gaussians X (..., K, d + d^2)."""
        nx = get_backend(X, theta)
        m, S = _decode(X)
        d = m.shape[-1]
        if len(theta.shape) != 2 or theta.shape[1] != self._size(d):
            raise ValueError(f"theta must have shape (L, {self._size(d)}) for Gaussians in dimension {d}, "
                             f"got {tuple(theta.shape)}")
        return self._project(nx, m, S, theta, d)

    def _noise(self, d):
        """Number of normal variables of one draw."""
        return self._size(d)

    def _draw(self, nx, g, d):
        """theta from normal variables g (L, noise size)."""
        return self.normalize(nx, g, d)

    def unconstrained(self, nx, theta, d):
        """Parameters that :meth:`normalize` maps to ``theta``."""
        return theta

    @staticmethod
    def _along(nx, S, u, d):
        """Variances u_l^T S_k u_l, shape (..., L, K)."""
        flat = S.reshape(tuple(S.shape[:-2]) + (d * d,))
        return nx.matmul((u[:, :, None] * u[:, None, :]).reshape(-1, d * d), nx.matrix_transpose(flat))


class GaussianSMix(_GaussianProjection):
    r""":math:`\psi_1 \langle u, m\rangle + \psi_2 \log (u^\top S u)^{1/2}`, theta = [u, psi] with unit u, psi.

    References
    ----------
    K. Nguyen, P. Mueller. Summarizing nonparametric Bayesian mixture posteriors - sliced optimal transport
    metrics for Gaussian mixtures. JCGS 35(4):1584-1595, 2026, arXiv:2411.14674.

    Implementation: https://github.com/tmp0810/LSOT_GMM.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X = st.encode_gaussians(np.array([[3.0]]), np.array([[[np.exp(4.0)]]]))  # deviation exp(2)
    >>> theta = np.array([[1.0, 0.6, 0.8]])  # u = 1 and psi = (0.6, 0.8)
    >>> st.projections.GaussianSMix()(X, theta).round(3).tolist()  # 0.6 * 3 + 0.8 * 2
    [[3.4]]
    """

    def _size(self, d):
        return d + 2

    def normalize(self, nx, raw, d):
        """Feasible theta from unconstrained parameters of the same shape."""
        return nx.concat([_unit(nx, raw[:, :d]), _unit(nx, raw[:, d:d + 2])])

    def _project(self, nx, m, S, theta, d):
        u, psi = theta[:, :d], theta[:, d:]
        var = self._along(nx, S, u, d)
        return psi[:, :1] * nx.matmul(u, nx.matrix_transpose(m)) + psi[:, 1:] * 0.5 * nx.log(var)


class GaussianMix(_GaussianProjection):
    r""":math:`\psi_1 \langle u, m\rangle + \psi_2 \langle A, \log S\rangle`, theta = [u, psi, vec(A)].

    ``u`` and ``psi`` are unit vectors and ``A`` a symmetric matrix of unit
    Frobenius norm, drawn as ``Q diag(v) Q^T`` with Q Haar and v uniform on the sphere.

    References
    ----------
    K. Nguyen, P. Mueller. Summarizing nonparametric Bayesian mixture posteriors - sliced optimal transport
    metrics for Gaussian mixtures. JCGS 35(4):1584-1595, 2026, arXiv:2411.14674.

    Implementation: https://github.com/tmp0810/LSOT_GMM.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> means, S = np.array([[0.0, 0.0], [2.0, 1.0], [4.0, 0.0]]), np.stack([np.eye(2)] * 3)
    >>> X, Y = st.encode_gaussians(means, S), st.encode_gaussians(means + 1, 2 * S)
    >>> P = st.projections.GaussianMix()
    >>> round(float(st.sliced_wasserstein(X, Y, projection=P, rng=0)), 3)
    0.895
    """

    def _size(self, d):
        return d + 2 + d * d

    def _noise(self, d):
        return 2 * d + 2 + d * d

    def _draw(self, nx, g, d):
        A = _haar_conjugate(nx, g[:, 2 * d + 2:].reshape(-1, d, d), _unit(nx, g[:, d + 2:2 * d + 2]))
        return nx.concat([_unit(nx, g[:, :d]), _unit(nx, g[:, d:d + 2]), A.reshape(-1, d * d)])

    def normalize(self, nx, raw, d):
        """Feasible theta from unconstrained parameters of the same shape."""
        A = _sym(nx, raw[:, d + 2:].reshape(-1, d, d)).reshape(-1, d * d)
        return nx.concat([_unit(nx, raw[:, :d]), _unit(nx, raw[:, d:d + 2]), _unit(nx, A)])

    def check_points(self, nx, X, name):
        """The logarithm needs positive definite covariances."""
        _check_spd(nx, X[..., _gauss_dim(X.shape[-1]):], f"the covariances of {name}")

    def _project(self, nx, m, S, theta, d):
        u, psi, A = theta[:, :d], theta[:, d:d + 2], theta[:, d + 2:]
        log_S = _matrix_function(nx, S, "log").reshape(tuple(S.shape[:-2]) + (d * d,))
        return psi[:, :1] * nx.matmul(u, nx.matrix_transpose(m)) + psi[:, 1:] * nx.matmul(A, nx.matrix_transpose(log_S))


class GaussianBusemann(_GaussianProjection):
    r"""Busemann function of a geodesic ray of the Bures-Wasserstein space from :math:`N(0, I)`.

    :math:`-\langle v, m\rangle + \mathrm{tr}(T) - \mathrm{tr}\,(T S T)^{1/2}` for a
    unit direction ``theta = [v, vec(T)]``, T symmetric positive semidefinite,
    ``|v|^2 + |T|_F^2 = 1``. One symmetric eigenvalue problem per projection and component.

    By default, v and T both have norm ``1 / sqrt(2)``: v has a uniform direction, and ``T = Q diag(|w|) Q^T / sqrt(2)``
    with a random rotation Q and w uniform on the unit sphere.

    References
    ----------
    C. Bonet, E. Cazelles, L. Drumetz, N. Courty. Busemann functions in the Wasserstein space: existence,
    closed-forms, and applications to slicing. AISTATS 2026, arXiv:2510.04579.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> means, S = np.array([[0.0, 0.0], [5.0, 0.0]]), np.stack([np.eye(2)] * 2)
    >>> X, Y = st.encode_gaussians(means, S), st.encode_gaussians(means + 1, 4 * S)
    >>> distance = st.Lifted(st.projections.GaussianBusemann(), st.Min(), st.BuresWasserstein())
    >>> round(float(distance(X, Y, rng=0)), 3)  # moves (1, 1), deviations from 1 to 2
    2.0
    """

    def _size(self, d):
        return d + d * d

    def _noise(self, d):
        return 2 * d + d * d

    def _draw(self, nx, g, d):
        T = _haar_conjugate(nx, g[:, 2 * d:].reshape(-1, d, d), abs(_unit(nx, g[:, d:2 * d])))
        return _unit(nx, nx.concat([_unit(nx, g[:, :d]), T.reshape(-1, d * d)]))

    def normalize(self, nx, raw, d):
        """Feasible theta from unconstrained ``[v, vec(F)]``, with ``T = F F^T`` (rescaled)."""
        F = raw[:, d:].reshape(-1, d, d)
        return _unit(nx, nx.concat([raw[:, :d], nx.matmul(F, nx.matrix_transpose(F)).reshape(-1, d * d)]))

    def unconstrained(self, nx, theta, d):
        """Parameters that :meth:`normalize` maps to ``theta``."""
        w, V = nx.eigh(_sym(nx, theta[:, d:].reshape(-1, d, d)))
        F = nx.matmul(V * nx.maximum(w, 0.0 * w)[:, None, :] ** 0.5, nx.matrix_transpose(V))
        return nx.concat([theta[:, :d], F.reshape(-1, d * d)])

    def _project(self, nx, m, S, theta, d):
        v, T = theta[:, :d], theta[:, d:].reshape(-1, d, d)

        def shape_term(S, T):
            return _trace(nx, T)[:, None] - _trace_sqrt(nx, nx.matmul(T[:, None], S[..., None, :, :, :], T[:, None]))

        return _wide(nx, shape_term, S, T) - nx.matmul(v, nx.matrix_transpose(m))


class GaussianBusemann1D(_GaussianProjection):
    r"""Project to the line first, then the Busemann function of 1D Gaussians.

    :math:`-\alpha \langle u, m\rangle - \beta ((u^\top S u)^{1/2} - 1)` with
    ``theta = [u, alpha, beta]``, u a unit vector, alpha uniform on [-1, 1]
    and ``beta = sqrt(1 - alpha^2)``.

    References
    ----------
    C. Bonet, E. Cazelles, L. Drumetz, N. Courty. Busemann functions in the Wasserstein space: existence,
    closed-forms, and applications to slicing. AISTATS 2026, arXiv:2510.04579.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X = st.encode_gaussians(np.array([[3.0, 9.0]]), np.diag([4.0, 9.0])[None])
    >>> theta = np.array([[1.0, 0.0, 0.6, 0.8]])  # u = (1, 0): mean 3 and deviation 2
    >>> st.projections.GaussianBusemann1D()(X, theta).round(3).tolist()  # -0.6 * 3 - 0.8 * (2 - 1)
    [[-2.6]]
    """

    def _size(self, d):
        return d + 2

    def _noise(self, d):
        return d + 3

    @staticmethod
    def _speeds(nx, alpha):
        return nx.concat([alpha, nx.maximum(1.0 - alpha * alpha, 0.0 * alpha) ** 0.5])

    def normalize(self, nx, raw, d):
        """Feasible theta from unconstrained ``[u, t, s]``: ``(alpha, beta) = (t, |s|) / |(t, s)|``."""
        return nx.concat([_unit(nx, raw[:, :d]), self._speeds(nx, _unit(nx, raw[:, d:])[:, :1])])

    def _project(self, nx, m, S, theta, d):
        u, alpha, beta = theta[:, :d], theta[:, d:d + 1], theta[:, d + 1:]
        std = _root(self._along(nx, S, u, d), 2)
        return -alpha * nx.matmul(u, nx.matrix_transpose(m)) - beta * (std - 1.0)
