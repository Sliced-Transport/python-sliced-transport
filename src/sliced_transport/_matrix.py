# SPDX-License-Identifier: MIT
"""Backend-generic functions of symmetric matrices and encoded Gaussians (internal).

Functions of a matrix are differentiated through divided differences, so
repeated eigenvalues are safe; only first derivatives are available.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .backends import get_backend
from .solvers._common import _as_float, _cast_like, _first_row, _readable

Array = Any


def encode_gaussians(means, covariances) -> Array:
    """Gaussians ``N(m_k, S_k)`` as points ``[m_k, vec(S_k)]``: (..., K, d), (..., K, d, d) -> (..., K, d + d^2).

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> means, covariances = np.zeros((4, 2)), np.stack([np.eye(2)] * 4)
    >>> st.encode_gaussians(means, covariances).shape                  # four Gaussians in the plane
    (4, 6)
    """
    nx = get_backend(means, covariances)
    m = _as_float(nx, means)
    S = _cast_like(nx, covariances, m)
    d = m.shape[-1]
    if tuple(S.shape) != tuple(m.shape) + (d,):
        raise ValueError(f"expected means (..., K, d) and covariances (..., K, d, d), got {tuple(m.shape)}, "
                         f"{tuple(S.shape)}")
    return nx.concat([m, S.reshape(tuple(m.shape[:-1]) + (d * d,))])


def _gauss_dim(D: int) -> int:
    d = (math.isqrt(1 + 4 * int(D)) - 1) // 2
    if d < 1 or d * (d + 1) != D:
        raise ValueError(f"encoded Gaussians have dimension d + d^2, got {D}; use encode_gaussians")
    return d


def _decode(Z):
    """(means (..., d), covariances (..., d, d)) of encoded Gaussians."""
    d = _gauss_dim(Z.shape[-1])
    return Z[..., :d], Z[..., d:].reshape(tuple(Z.shape[:-1]) + (d, d))


def _sym(nx, S):
    return 0.5 * (S + nx.matrix_transpose(S))


def _wide(nx, f, *arrays):
    """``f`` of the arrays in the accumulation dtype, back in the dtype of the first one.

    Products such as R S R square the condition number of a matrix, which float32 cannot hold.
    """
    arrays = [_as_float(nx, z) for z in arrays]
    return nx.astype(f(*(nx.astype(z, nx.acc_dtype(z)) for z in arrays)), nx.dtype(arrays[0]))


def _matrix_function(nx, S, kind):
    """f(S) for symmetric positive definite S (..., d, d), f = "log", "sqrt" or "rsqrt".

    The value comes from a detached eigendecomposition; the first-order term
    ``V (K * V^T dS V) V^T`` with the divided differences K of f
    (Daleckii-Krein) carries the gradient, which stays finite for repeated
    eigenvalues.
    """
    S = _as_float(nx, S)
    dtype = nx.dtype(S)
    S = _sym(nx, nx.astype(S, nx.acc_dtype(S)))
    S0 = nx.stop_gradient(S)
    w, V = nx.eigh(S0)
    w = nx.maximum(w, 0.0 * w + nx.finfo_tiny(w))
    null = w <= 4 * w.shape[-1] * nx.finfo_eps(w) * nx.amax(w)[..., None]
    a, b = w[..., :, None], w[..., None, :]
    ra, rb = a ** 0.5, b ** 0.5
    if kind == "sqrt":
        f = w ** 0.5
        K = nx.where(null[..., :, None] & null[..., None, :], 0.0 * (a + b), 1.0 / (ra + rb))
    elif kind == "rsqrt":
        f, K = w ** -0.5, -1.0 / (ra * rb * (ra + rb))
    else:
        f = nx.log(w)
        gap = a - b
        near = abs(gap) <= 1e-4 * (a + b)
        K = nx.where(near, 2.0 / (a + b), (nx.log(a) - nx.log(b)) / nx.where(near, 0.0 * gap + 1.0, gap))
    Vt = nx.matrix_transpose(V)
    return nx.astype(nx.matmul(V * f[..., None, :], Vt) + nx.matmul(V, K * nx.matmul(Vt, S - S0, V), Vt), dtype)


def _trace_sqrt(nx, M):
    """tr(M^{1/2}) for symmetric positive semidefinite M (..., d, d); gradient ``M^{-1/2} / 2``."""
    M = _sym(nx, M)
    M0 = nx.stop_gradient(M)
    w, V = nx.eigh(M0)
    pos = w > 0.0
    r = nx.where(pos, w, 0.0 * w + 1.0) ** 0.5
    inv = nx.where(pos, 0.5 / r, 0.0 * w)
    G = nx.matmul(V * inv[..., None, :], nx.matrix_transpose(V))
    dM = M - M0
    flat = tuple(M.shape[:-2]) + (M.shape[-1] ** 2,)
    return nx.sum(nx.where(pos, r, 0.0 * w)) + nx.sum((G * dM).reshape(flat))


def _trace(nx, S):
    d = S.shape[-1]
    return nx.sum(S.reshape(tuple(S.shape[:-2]) + (d * d,))[..., ::d + 1])


def _unit(nx, g):
    return g / nx.maximum(nx.sum(g * g), 0.0 * g[..., 0] + nx.finfo_tiny(g))[..., None] ** 0.5


def _haar_conjugate(nx, G, eigenvalues):
    """Q diag(eigenvalues) Q^T with Q Haar distributed, from Gaussian matrices G (L, d, d)."""
    Q = nx.qr(G)
    return nx.matmul(Q * eigenvalues[:, None, :], nx.matrix_transpose(Q))


def _matrix_dim(D: int) -> int:
    d = math.isqrt(int(D))
    if d < 1 or d * d != D:
        raise ValueError(f"matrices are points of dimension d^2 (vec of a d x d matrix), got {D}; "
                         "reshape n matrices of shape (n, d, d) to (n, d * d)")
    return d


def _check_spd(nx, X, name, *, singular=False):
    """Refuse rows vec(S) whose matrix is not symmetric positive (semi)definite, before a logarithm hides it."""
    values = _readable(nx, X)
    if values is None:
        return
    S = _as_matrices(values)
    size = abs(S).max((-1, -2))
    bad = abs(S - S.swapaxes(-1, -2)).max((-1, -2)) > 1e-3 * size
    if bad.any():
        raise ValueError(f"{_first_row(bad, name)} is not a symmetric matrix: a row must be a flattened matrix "
                         "S.reshape(-1) with all d * d entries, not only a triangle")
    w = np.linalg.eigvalsh(S)
    if singular:
        bad = w[..., 0] < -1e-3 * size
        if bad.any():
            raise ValueError(f"{_first_row(bad, name)} is not positive semidefinite (smallest eigenvalue "
                             f"{w[bad][0, 0]:.3g}, largest {w[bad][0, -1]:.3g})")
        return
    bad = w[..., 0] <= max(10, S.shape[-1]) * np.finfo(w.dtype).eps * abs(w).max(-1)
    if bad.any():
        raise ValueError(f"{_first_row(bad, name)} is not positive definite (smallest eigenvalue {w[bad][0, 0]:.3g}, "
                         f"largest {w[bad][0, -1]:.3g}): project singular covariance matrices to their common "
                         "subspace of full rank, or add a small multiple of the identity")


def _check_metric(A):
    """Refuse a matrix A of a metric ``x^T A y`` that is not symmetric positive definite."""
    A = A if hasattr(A, "shape") else np.asarray(A)
    S = _readable(get_backend(A), A)
    if S is None or len(S.shape) != 2 or S.shape[0] != S.shape[1]:
        return
    symmetric = abs(S - S.T).max() <= 1e-3 * abs(S).max()
    if not symmetric or not np.linalg.eigvalsh(S)[0] > 0:
        raise ValueError("A must be a symmetric positive definite matrix")


def _as_matrices(X):
    """Rows vec(S) (..., d^2) -> matrices (..., d, d)."""
    d = _matrix_dim(X.shape[-1])
    return X.reshape(tuple(X.shape[:-1]) + (d, d))
