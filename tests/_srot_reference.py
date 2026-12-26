# SPDX-License-Identifier: MIT
"""Verbatim copy of ``lib/sinkhorn_methods.py`` from the SROT reference implementation.

Source: https://github.com/khainb/SROT, commit 626a3c5 (K. Nguyen, "Sliced-Regularized Optimal
Transport", arXiv:2604.23944, 2026). Used only as the ground truth of
``tests/test_regularized.py``; do not edit. Changes: this docstring, and the
docstring of ``entropic_ot_functional`` made a raw string (it had an invalid escape sequence).
"""

import numpy as np
import ot
import torch


def build_cost(X, Y):
    """Squared Euclidean cost matrix."""
    return ot.dist(X, Y, metric="sqeuclidean")


def exact_ot(a, b, C):
    """Exact LP optimal transport cost (ground truth)."""
    G = ot.emd(a, b, C)
    return float(np.sum(G * C)), G


def coupling_error(pi, pi_ref):
    """L1 distance between two couplings."""
    return float(np.sum(np.abs(pi - pi_ref)))


def build_sot_plan(X, Y, a, b, L=50, delta=1e-8, rng=None):
    """
    Uniform-average SOT reference plan from L random 1D projections.

    Returns (1 - delta) pi_SOT + delta pi_ind with pi_ind = a outer b (product /
    independent coupling). Same marginals as pi_SOT; for delta > 0 every entry is
    strictly positive when a, b > 0 (helps Sinkhorn kernel support).
    """

    rng = rng or np.random.default_rng(0)
    n, d = X.shape
    m = Y.shape[0]
    pi_sot = np.zeros((n, m), dtype=np.float64)

    thetas = rng.standard_normal((L, d))
    theta_norms = np.linalg.norm(thetas, axis=1, keepdims=True)
    theta_norms = np.maximum(theta_norms, 1e-300)
    thetas /= theta_norms

    px_all = X @ thetas.T
    py_all = Y @ thetas.T
    emd_1d = ot.emd_1d
    inv_L = 1.0 / L

    for ell in range(L):
        pi_sot += emd_1d(px_all[:, ell], py_all[:, ell], a, b)

    pi_sot *= inv_L
    if delta > 0.0:
        pi_ind = np.outer(a, b)
        pi_sot = (1.0 - delta) * pi_sot + delta * pi_ind
    return pi_sot


def build_sot_plan_softmax(X, Y, a, b, L=50, temperature=0.05, delta=1e-8, rng=None):
    """
    Softmax-weighted SOT reference plan.
    Lower 1D transport cost => larger projection weight.

    Same optional (1-delta)S + delta(a outer b) blend as build_sot_plan for full support.
    """
    if L <= 0:
        raise ValueError("L must be a positive integer.")
    if temperature <= 0:
        raise ValueError("temperature must be strictly positive.")
    if not (0.0 <= delta < 1.0):
        raise ValueError("delta must satisfy 0 <= delta < 1.")

    rng = rng or np.random.default_rng(0)
    n, d = X.shape
    m = Y.shape[0]

    thetas = rng.standard_normal((L, d))
    theta_norms = np.linalg.norm(thetas, axis=1, keepdims=True)
    theta_norms = np.maximum(theta_norms, 1e-300)
    thetas /= theta_norms

    px_all = X @ thetas.T
    py_all = Y @ thetas.T
    emd_1d = ot.emd_1d

    S = np.zeros((n, m), dtype=np.float64)
    logZ = -np.inf
    for ell in range(L):
        px = px_all[:, ell]
        py = py_all[:, ell]
        G1d = emd_1d(px, py, a, b)
        c1d = np.subtract.outer(px, py) ** 2
        cost_ell = float(np.sum(G1d * c1d))
        logw = -cost_ell / temperature

        if np.isneginf(logZ):
            S = G1d.copy()
            logZ = logw
        else:
            new_logZ = np.logaddexp(logZ, logw)
            alpha_old = np.exp(logZ - new_logZ)
            alpha_new = np.exp(logw - new_logZ)
            S = alpha_old * S + alpha_new * G1d
            logZ = new_logZ
    if delta > 0.0:
        pi_ind = np.outer(a, b)
        S = (1.0 - delta) * S + delta * pi_ind
    return S


def sinkhorn_std(a, b, C, eps, max_iter=2000, tol=1e-9, log_freq=1):
    """Standard entropic Sinkhorn with Gibbs kernel exp(-C/eps)."""
    K = np.exp(-C / eps)
    K = np.maximum(K, 1e-300)
    u = np.ones(len(a))
    v = np.ones(len(b))
    log = []

    for it in range(1, max_iter + 1):
        Kv = np.maximum(K @ v, 1e-300)
        u = a / Kv
        KTu = np.maximum(K.T @ u, 1e-300)
        v = b / KTu

        if it % log_freq == 0:
            pi = u[:, None] * K * v[None, :]
            cost = float(np.sum(pi * C))
            log.append((it, cost, pi))
            err = max(
                np.max(np.abs(pi.sum(axis=1) - a)),
                np.max(np.abs(pi.sum(axis=0) - b)),
            )
            if err < tol:
                break
    return log


def sinkhorn_sot(a, b, C, pi_sot, eps, max_iter=2000, tol=1e-9, log_freq=1):
    """Sinkhorn with SOT-guided kernel pi_sot * exp(-C/eps)."""
    K = pi_sot * np.exp(-C / eps)
    K = np.maximum(K, 1e-300)
    u = np.ones(len(a))
    v = np.ones(len(b))
    log = []

    for it in range(1, max_iter + 1):
        Kv = np.maximum(K @ v, 1e-300)
        u = a / Kv
        KTu = np.maximum(K.T @ u, 1e-300)
        v = b / KTu

        if it % log_freq == 0:
            pi = u[:, None] * K * v[None, :]
            cost = float(np.sum(pi * C))
            log.append((it, cost, pi))
            err = max(
                np.max(np.abs(pi.sum(axis=1) - a)),
                np.max(np.abs(pi.sum(axis=0) - b)),
            )
            if err < tol:
                break
    return log


def sinkhorn_std_torch(a, b, C, eps, max_iter=2000, tol=1e-9, log_freq=1, device="cuda"):
    """Torch implementation of standard Sinkhorn (runs on CUDA if available)."""
    dev = torch.device(device)
    a_t = torch.as_tensor(a, dtype=torch.float64, device=dev)
    b_t = torch.as_tensor(b, dtype=torch.float64, device=dev)
    C_t = torch.as_tensor(C, dtype=torch.float64, device=dev)
    K = torch.exp(-C_t / eps).clamp_min(1e-300)
    u = torch.ones_like(a_t)
    v = torch.ones_like(b_t)
    log = []
    for it in range(1, max_iter + 1):
        u = a_t / (K @ v).clamp_min(1e-300)
        v = b_t / (K.t() @ u).clamp_min(1e-300)
        if it % log_freq == 0:
            pi = (u[:, None] * K) * v[None, :]
            cost = float((pi * C_t).sum().item())
            log.append((it, cost, pi.detach().cpu().numpy()))
            err = max(
                torch.max(torch.abs(pi.sum(dim=1) - a_t)).item(),
                torch.max(torch.abs(pi.sum(dim=0) - b_t)).item(),
            )
            if err < tol:
                break
    return log


def sinkhorn_sot_torch(a, b, C, pi_sot, eps, max_iter=2000, tol=1e-9, log_freq=1, device="cuda"):
    """Torch implementation of SOT-guided Sinkhorn (runs on CUDA if available)."""
    dev = torch.device(device)
    a_t = torch.as_tensor(a, dtype=torch.float64, device=dev)
    b_t = torch.as_tensor(b, dtype=torch.float64, device=dev)
    C_t = torch.as_tensor(C, dtype=torch.float64, device=dev)
    pi_sot_t = torch.as_tensor(pi_sot, dtype=torch.float64, device=dev)
    K = (pi_sot_t * torch.exp(-C_t / eps)).clamp_min(1e-300)
    u = torch.ones_like(a_t)
    v = torch.ones_like(b_t)
    log = []
    for it in range(1, max_iter + 1):
        u = a_t / (K @ v).clamp_min(1e-300)
        v = b_t / (K.t() @ u).clamp_min(1e-300)
        if it % log_freq == 0:
            pi = (u[:, None] * K) * v[None, :]
            cost = float((pi * C_t).sum().item())
            log.append((it, cost, pi.detach().cpu().numpy()))
            err = max(
                torch.max(torch.abs(pi.sum(dim=1) - a_t)).item(),
                torch.max(torch.abs(pi.sum(dim=0) - b_t)).item(),
            )
            if err < tol:
                break
    return log


def _sinkhorn_std_torch_plan(a_t, b_t, C_t, eps, max_iter=200, tol=1e-9):
    """Differentiable Torch Sinkhorn plan for K=exp(-C/eps)."""
    K = torch.exp(-C_t / eps).clamp_min(1e-12)
    u = torch.ones_like(a_t)
    v = torch.ones_like(b_t)
    for _ in range(max_iter):
        u_prev = u
        u = a_t / (K @ v).clamp_min(1e-12)
        v = b_t / (K.t() @ u).clamp_min(1e-12)
        if tol > 0:
            err = torch.mean(torch.abs(u - u_prev))
            if float(err.detach().cpu().item()) < tol:
                break
    return (u[:, None] * K) * v[None, :]


def _sinkhorn_sot_torch_plan(a_t, b_t, C_t, pi_sot_t, eps, max_iter=200, tol=1e-9):
    """Differentiable Torch Sinkhorn plan for K=pi_sot*exp(-C/eps)."""
    K = (pi_sot_t * torch.exp(-C_t / eps)).clamp_min(1e-12)
    u = torch.ones_like(a_t)
    v = torch.ones_like(b_t)
    for _ in range(max_iter):
        u_prev = u
        u = a_t / (K @ v).clamp_min(1e-12)
        v = b_t / (K.t() @ u).clamp_min(1e-12)
        if tol > 0:
            err = torch.mean(torch.abs(u - u_prev))
            if float(err.detach().cpu().item()) < tol:
                break
    return (u[:, None] * K) * v[None, :]


def entropic_ot_functional(a, b, C, eps, max_iter=500, tol=1e-9):
    r"""
    Entropic OT functional:
      OT_eps(mu,nu) = <C,pi> + eps * KL(pi | a \otimes b),
    where pi is the Sinkhorn coupling for kernel exp(-C/eps).
    """
    log = sinkhorn_std(a, b, C, eps=eps, max_iter=max_iter, tol=tol, log_freq=max_iter)
    if not log:
        raise RuntimeError("sinkhorn_std returned an empty log.")
    _, transport_cost, pi = log[-1]
    return transport_cost, pi


def sinkhorn_divergence(X, Y, eps, max_iter=500, tol=1e-9, use_torch=False, device="cuda"):
    """
    Debiased Sinkhorn divergence:
      S_eps(mu,nu) = OT_eps(mu,nu) - 0.5 OT_eps(mu,mu) - 0.5 OT_eps(nu,nu)
    with uniform empirical weights on supports X and Y.
    """
    n = X.shape[0]
    m = Y.shape[0]
    a = np.ones(n, dtype=np.float64) / n
    b = np.ones(m, dtype=np.float64) / m

    C_xy = build_cost(X, Y)
    C_xx = build_cost(X, X)
    C_yy = build_cost(Y, Y)

    if use_torch and torch.cuda.is_available():
        log_xy = sinkhorn_std_torch(a, b, C_xy, eps=eps, max_iter=max_iter, tol=tol, log_freq=max_iter, device=device)
        log_xx = sinkhorn_std_torch(a, a, C_xx, eps=eps, max_iter=max_iter, tol=tol, log_freq=max_iter, device=device)
        log_yy = sinkhorn_std_torch(b, b, C_yy, eps=eps, max_iter=max_iter, tol=tol, log_freq=max_iter, device=device)
        _, ot_xy, pi_xy = log_xy[-1]
        _, ot_xx, pi_xx = log_xx[-1]
        _, ot_yy, pi_yy = log_yy[-1]
    else:
        ot_xy, pi_xy = entropic_ot_functional(a, b, C_xy, eps=eps, max_iter=max_iter, tol=tol)
        ot_xx, pi_xx = entropic_ot_functional(a, a, C_xx, eps=eps, max_iter=max_iter, tol=tol)
        ot_yy, pi_yy = entropic_ot_functional(b, b, C_yy, eps=eps, max_iter=max_iter, tol=tol)

    div = float(ot_xy - 0.5 * ot_xx - 0.5 * ot_yy)
    return div, {
        "ot_xy": ot_xy,
        "ot_xx": ot_xx,
        "ot_yy": ot_yy,
        "pi_xy": pi_xy,
        "pi_xx": pi_xx,
        "pi_yy": pi_yy,
    }


def kl_divergence(pi, pi_ref):
    """
    Discrete KL(pi | pi_ref) with convention 0 * log(0/q) = 0.
    Both inputs are assumed nonnegative and same shape.
    """
    if pi.shape != pi_ref.shape:
        raise ValueError("pi and pi_ref must have the same shape.")
    if np.any(pi_ref <= 0):
        raise ValueError("pi_ref must be strictly positive for KL(pi|pi_ref).")

    pi_safe = np.maximum(pi, 1e-300)
    return float(np.sum(pi * (np.log(pi_safe) - np.log(pi_ref)) - pi + pi_ref))


def sr_ot_functional(
    X,
    Y,
    a,
    b,
    eps,
    L=100,
    max_iter=500,
    tol=1e-9,
    use_softmax=False,
    temperature=0.05,
    delta=1e-8,
    rng=None,
    use_torch=False,
    device="cuda",
):
    """
    SR-OT functional:
      OT_{eps,SOT}(mu,nu) = <C,pi> + eps * KL(pi | pi_sot),
    where pi solves Sinkhorn with kernel K = pi_sot * exp(-C/eps).
    """
    rng = rng or np.random.default_rng(0)
    C = build_cost(X, Y)

    if use_softmax:
        pi_sot = build_sot_plan_softmax(
            X, Y, a, b, L=L, temperature=temperature, delta=delta, rng=rng
        )
    else:
        pi_sot = build_sot_plan(X, Y, a, b, L=L, delta=delta, rng=rng)

    if use_torch and torch.cuda.is_available():
        log = sinkhorn_sot_torch(
            a, b, C, pi_sot, eps=eps, max_iter=max_iter, tol=tol, log_freq=max_iter, device=device
        )
    else:
        log = sinkhorn_sot(
            a, b, C, pi_sot, eps=eps, max_iter=max_iter, tol=tol, log_freq=max_iter
        )
    if not log:
        raise RuntimeError("Sinkhorn-SOT returned an empty log.")

    _, cost, pi = log[-1]
    return cost, pi, pi_sot, C


def sr_sinkhorn_divergence(
    X,
    Y,
    eps,
    L=100,
    max_iter=500,
    tol=1e-9,
    use_softmax=False,
    temperature=0.05,
    delta=1e-8,
    rng=None,
    use_torch=False,
    device="cuda",
):
    """
    SR-Sinkhorn divergence:
      S_{eps,SOT}(mu,nu)
      = OT_{eps,SOT}(mu,nu)
      - 0.5 OT_{eps,SOT}(mu,mu)
      - 0.5 OT_{eps,SOT}(nu,nu)
    for empirical measures on supports X and Y with uniform weights.
    """
    rng = rng or np.random.default_rng(0)
    n = X.shape[0]
    m = Y.shape[0]
    a = np.ones(n, dtype=np.float64) / n
    b = np.ones(m, dtype=np.float64) / m

    val_xy, pi_xy, pi_sot_xy, _ = sr_ot_functional(
        X, Y, a, b, eps=eps, L=L, max_iter=max_iter, tol=tol,
        use_softmax=use_softmax, temperature=temperature, delta=delta,
        use_torch=use_torch, device=device,
        rng=np.random.default_rng(rng.integers(1, 2**31 - 1)),
    )
    val_xx, pi_xx, pi_sot_xx, _ = sr_ot_functional(
        X, X, a, a, eps=eps, L=L, max_iter=max_iter, tol=tol,
        use_softmax=use_softmax, temperature=temperature, delta=delta,
        use_torch=use_torch, device=device,
        rng=np.random.default_rng(rng.integers(1, 2**31 - 1)),
    )
    val_yy, pi_yy, pi_sot_yy, _ = sr_ot_functional(
        Y, Y, b, b, eps=eps, L=L, max_iter=max_iter, tol=tol,
        use_softmax=use_softmax, temperature=temperature, delta=delta,
        use_torch=use_torch, device=device,
        rng=np.random.default_rng(rng.integers(1, 2**31 - 1)),
    )

    div = float(val_xy - 0.5 * val_xx - 0.5 * val_yy)
    details = {
        "ot_xy": val_xy,
        "ot_xx": val_xx,
        "ot_yy": val_yy,
        "pi_xy": pi_xy,
        "pi_xx": pi_xx,
        "pi_yy": pi_yy,
        "pi_sot_xy": pi_sot_xy,
        "pi_sot_xx": pi_sot_xx,
        "pi_sot_yy": pi_sot_yy,
    }
    return div, details


def sinkhorn_divergence_torch_autograd(X_t, Y_t, eps, max_iter=100, tol=0.0):
    """
    Differentiable Sinkhorn divergence for autograd-based optimization.
    Returns a scalar torch.Tensor.
    """
    n = X_t.shape[0]
    m = Y_t.shape[0]
    a_t = torch.full((n,), 1.0 / n, dtype=X_t.dtype, device=X_t.device)
    b_t = torch.full((m,), 1.0 / m, dtype=Y_t.dtype, device=Y_t.device)

    C_xy = torch.cdist(X_t, Y_t, p=2) ** 2
    C_xx = torch.cdist(X_t, X_t, p=2) ** 2
    C_yy = torch.cdist(Y_t, Y_t, p=2) ** 2

    pi_xy = _sinkhorn_std_torch_plan(a_t, b_t, C_xy, eps=eps, max_iter=max_iter, tol=tol)
    pi_xx = _sinkhorn_std_torch_plan(a_t, a_t, C_xx, eps=eps, max_iter=max_iter, tol=tol)
    pi_yy = _sinkhorn_std_torch_plan(b_t, b_t, C_yy, eps=eps, max_iter=max_iter, tol=tol)

    ot_xy = torch.sum(pi_xy * C_xy)
    ot_xx = torch.sum(pi_xx * C_xx)
    ot_yy = torch.sum(pi_yy * C_yy)
    return ot_xy - 0.5 * ot_xx - 0.5 * ot_yy


def sr_sinkhorn_divergence_torch_autograd(
    X_t,
    Y_t,
    eps,
    L=80,
    max_iter=100,
    tol=0.0,
    use_softmax=False,
    temperature=0.05,
    delta=1e-8,
):
    """
    Differentiable SR-Sinkhorn divergence for autograd-based optimization.
    The SOT references are rebuilt each call and treated as constants (stop-gradient).
    """
    n = X_t.shape[0]
    m = Y_t.shape[0]
    a = np.ones(n, dtype=np.float64) / n
    b = np.ones(m, dtype=np.float64) / m
    a_t = torch.full((n,), 1.0 / n, dtype=X_t.dtype, device=X_t.device)
    b_t = torch.full((m,), 1.0 / m, dtype=Y_t.dtype, device=Y_t.device)

    X_np = X_t.detach().cpu().numpy()
    Y_np = Y_t.detach().cpu().numpy()

    if use_softmax:
        pi_sot_xy = build_sot_plan_softmax(
            X_np, Y_np, a, b, L=L, temperature=temperature, delta=delta
        )
    else:
        pi_sot_xy = build_sot_plan(X_np, Y_np, a, b, L=L, delta=delta)

    pi_sot_xx = np.eye(n, dtype=np.float64) / n
    pi_sot_yy = np.eye(m, dtype=np.float64) / m
    if delta > 0.0:
        pi_sot_xx =(1.0 - delta) * pi_sot_xx + delta * np.outer(a, a)
        pi_sot_yy = (1.0 - delta) * pi_sot_yy + delta * np.outer(b, b)

    C_xy = torch.cdist(X_t, Y_t, p=2) ** 2
    C_xx = torch.cdist(X_t, X_t, p=2) ** 2
    C_yy = torch.cdist(Y_t, Y_t, p=2) ** 2
    pi_sot_xy_t = torch.as_tensor(pi_sot_xy, dtype=X_t.dtype, device=X_t.device)
    pi_sot_xx_t = torch.as_tensor(pi_sot_xx, dtype=X_t.dtype, device=X_t.device)
    pi_sot_yy_t = torch.as_tensor(pi_sot_yy, dtype=X_t.dtype, device=X_t.device)

    pi_xy = _sinkhorn_sot_torch_plan(a_t, b_t, C_xy, pi_sot_xy_t, eps=eps, max_iter=max_iter, tol=tol)
    pi_xx = _sinkhorn_sot_torch_plan(a_t, a_t, C_xx, pi_sot_xx_t, eps=eps, max_iter=max_iter, tol=tol)
    pi_yy = _sinkhorn_sot_torch_plan(b_t, b_t, C_yy, pi_sot_yy_t, eps=eps, max_iter=max_iter, tol=tol)

    ot_xy = torch.sum(pi_xy * C_xy)
    ot_xx = torch.sum(pi_xx * C_xx)
    ot_yy = torch.sum(pi_yy * C_yy)
    return ot_xy - 0.5 * ot_xx - 0.5 * ot_yy


def sr_sinkhorn_divergence_torch_autograd_mixed_self_sinkhorn(
    X_t,
    Y_t,
    eps,
    L=80,
    max_iter=100,
    tol=0.0,
    use_softmax=False,
    temperature=0.05,
    delta=1e-8,
):
    """
    Differentiable SR-Sinkhorn divergence variant:
    - XY term uses SOT-guided Sinkhorn kernel.
    - XX and YY self terms use standard Sinkhorn.
    """
    n = X_t.shape[0]
    m = Y_t.shape[0]
    a = np.ones(n, dtype=np.float64) / n
    b = np.ones(m, dtype=np.float64) / m
    a_t = torch.full((n,), 1.0 / n, dtype=X_t.dtype, device=X_t.device)
    b_t = torch.full((m,), 1.0 / m, dtype=Y_t.dtype, device=Y_t.device)

    X_np = X_t.detach().cpu().numpy()
    Y_np = Y_t.detach().cpu().numpy()

    if use_softmax:
        pi_sot_xy = build_sot_plan_softmax(
            X_np, Y_np, a, b, L=L, temperature=temperature, delta=delta
        )
    else:
        pi_sot_xy = build_sot_plan(X_np, Y_np, a, b, L=L, delta=delta)

    C_xy = torch.cdist(X_t, Y_t, p=2) ** 2
    C_xx = torch.cdist(X_t, X_t, p=2) ** 2
    C_yy = torch.cdist(Y_t, Y_t, p=2) ** 2
    pi_sot_xy_t = torch.as_tensor(pi_sot_xy, dtype=X_t.dtype, device=X_t.device)

    pi_xy = _sinkhorn_sot_torch_plan(a_t, b_t, C_xy, pi_sot_xy_t, eps=eps, max_iter=max_iter, tol=tol)
    pi_xx = _sinkhorn_std_torch_plan(a_t, a_t, C_xx, eps=eps, max_iter=max_iter, tol=tol)
    pi_yy = _sinkhorn_std_torch_plan(b_t, b_t, C_yy, eps=eps, max_iter=max_iter, tol=tol)

    ot_xy = torch.sum(pi_xy * C_xy)
    ot_xx = torch.sum(pi_xx * C_xx)
    ot_yy = torch.sum(pi_yy * C_yy)
    return ot_xy - 0.5 * ot_xx - 0.5 * ot_yy
