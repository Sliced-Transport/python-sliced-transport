# SPDX-License-Identifier: MIT
"""Deterministic QMC point constructions (pure numpy, float64).

These functions build the point sets of Nguyen, Bariletto and Ho, "Quasi-Monte
Carlo for 3D Sliced Wasserstein", ICLR 2024 (arXiv:2309.11713), Section 3.1,
and the natural general-dimension versions. They are backend independent and
are converted to the caller's array type by :mod:`sliced_transport.samplers.qmc`.

- low-discrepancy sequences in [0, 1]^d: Halton (own implementation, optional
  random digit permutation scrambling) and Sobol (``scipy.stats.qmc``,
  optional scrambling);
- maps to the sphere: Gaussian (``Phi^{-1}`` then normalization, any d) and
  equal-area / Lambert cylindrical (S^2);
- generalized spiral points (S^2);
- maximal-distance and minimal-Coulomb-energy sets (projected gradient
  descent, as in the paper's official code).

The minimal-variance sets (any d) are those of X. S. Ni and X. Huo, "Certified
Optimal Designs for Randomized Projection Estimators", arXiv:2612.35792.
"""

from __future__ import annotations

import math
import statistics

import numpy as np

GAUSSIAN_EPS = 1e-6
SPIRAL_C = 1.8
L1_ENERGY_EPS = 1e-6
ENERGIES = ("coulomb", "distance", "variance")


def first_primes(n: int) -> np.ndarray:
    """The first ``n`` primes (int64)."""
    if n < 1:
        return np.zeros(0, dtype=np.int64)
    limit = max(16, int(n * (math.log(n + 1) + math.log(math.log(n + 2)) + 3)))
    sieve = np.ones(limit + 1, dtype=bool)
    sieve[:2] = False
    for p in range(2, int(limit ** 0.5) + 1):
        if sieve[p]:
            sieve[p * p::p] = False
    return np.flatnonzero(sieve)[:n].astype(np.int64)


def _digits(idx: np.ndarray, b: int, n_digits: int) -> np.ndarray:
    """Base-b digits (least significant first) of non-negative ints, shape (n_digits, len(idx))."""
    out = np.empty((n_digits, idx.shape[0]), dtype=np.int64)
    n = idx.copy()
    for k in range(n_digits):
        out[k] = n % b
        n //= b
    return out


def _n_digits(b: int) -> int:
    """Digits of a base-b expansion that resolve float64 (b^-K <= 2^-53)."""
    return int(math.ceil(53 * math.log(2) / math.log(b)))


def halton(L: int, d: int, *, scramble: bool = False, seed=None) -> np.ndarray:
    """First L points (indices 0, ..., L-1) of the d-dimensional Halton sequence, shape (L, d).

    Coordinate j is the radical inverse of the index in the j-th prime base
    (2, 3, 5, ...), so the first point is the origin, as in
    ``scipy.stats.qmc.Halton(d, scramble=False)``. ``scramble=True`` applies
    random digit permutations: for each coordinate and each digit position k
    an independent uniform permutation ``pi_k`` of {0, ..., b-1} replaces the
    digit ``a_k`` by ``pi_k(a_k)`` (trailing zero digits included, down to
    ``b^-K <= 2^-53``), so every point is uniform on [0, 1)^d up to float64
    resolution. ``seed`` is a numpy seed or Generator.
    """
    idx = np.arange(int(L), dtype=np.int64)
    out = np.empty((int(L), int(d)), dtype=np.float64)
    rng = np.random.default_rng(seed) if scramble else None
    for j, b in enumerate(first_primes(int(d)).tolist()):
        if not scramble:
            x = np.zeros(idx.shape[0], dtype=np.float64)
            n = idx.copy()
            f = 1.0 / b
            while n.any():
                x += (n % b) * f
                n //= b
                f /= b
            out[:, j] = x
            continue
        K = max(_n_digits(b), 1)
        a = _digits(idx, b, K)
        perms = np.argsort(rng.random((K, b)), axis=1)
        a = np.take_along_axis(perms, a, axis=1)
        w = float(b) ** -np.arange(1, K + 1, dtype=np.float64)
        out[:, j] = (w[::-1, None] * a[::-1]).sum(0)
    return out


def sobol(L: int, d: int, *, scramble: bool = False, seed=None) -> np.ndarray:
    """First L points of the d-dimensional Sobol sequence (``scipy.stats.qmc.Sobol``), shape (L, d).

    Joe-Kuo direction numbers; the unscrambled sequence starts at the origin
    and equals ``torch.quasirandom.SobolEngine``. ``scramble=True`` is scipy's
    linear matrix scrambling with a random digital shift (seeded by ``seed``).
    """
    from scipy.stats import qmc

    kw = {"scramble": bool(scramble)}
    if scramble:
        kw["rng"] = np.random.default_rng(seed)
    try:
        eng = qmc.Sobol(int(d), **kw)
    except TypeError:
        kw["seed"] = kw.pop("rng", None)
        eng = qmc.Sobol(int(d), **kw)
    return np.concatenate([eng.random(1), eng.random(int(L) - 1)])


def cube_points(sequence: str, L: int, d: int, *, scramble: bool = False, seed=None) -> np.ndarray:
    if sequence == "sobol":
        return sobol(L, d, scramble=scramble, seed=seed)
    if sequence == "halton":
        return halton(L, d, scramble=scramble, seed=seed)
    raise ValueError(f"sequence must be 'sobol' or 'halton', got {sequence!r}")


_inv_cdf = np.frompyfunc(statistics.NormalDist().inv_cdf, 1, 1)


def ndtri(u) -> np.ndarray:
    """Standard normal quantile Phi^{-1}(u) for u in (0, 1), float64.

    Uses the Python standard library (Wichura's AS241, about 1e-16 relative
    accuracy), so the results are platform independent.
    """
    u = np.asarray(u, dtype=np.float64)
    return _inv_cdf(u).astype(np.float64).reshape(u.shape)


def gaussian_map(u: np.ndarray, eps: float = GAUSSIAN_EPS) -> np.ndarray:
    """Gaussian map of the paper: ``theta = z / ||z||`` with ``z = Phi^{-1}(u)``.

    As in the official code, u is clipped to [eps, 1 - eps] and eps is added
    to z (otherwise the Sobol point (1/2, ..., 1/2) would give z = 0).
    """
    z = ndtri(np.clip(u, eps, 1.0 - eps)) + eps
    return z / np.linalg.norm(z, axis=-1, keepdims=True)


def equal_area_map(u: np.ndarray) -> np.ndarray:
    """Equal-area (Lambert cylindrical) map [0, 1]^2 -> S^2 of the paper.

    ``(x, y) -> (2 sqrt(y - y^2) cos(2 pi x), 2 sqrt(y - y^2) sin(2 pi x), 1 - 2 y)``.
    """
    x, y = u[:, 0], u[:, 1]
    r = 2.0 * np.sqrt(np.maximum(y - y * y, 0.0))
    return np.stack([r * np.cos(2 * np.pi * x), r * np.sin(2 * np.pi * x), 1.0 - 2.0 * y], axis=1)


def spiral(L: int) -> np.ndarray:
    """Generalized spiral points on S^2 (paper, Section 3.1), shape (L, 3).

    ``z_i = 1 - (2i - 1)/L``, ``phi1_i = arccos(z_i)``,
    ``phi2_i = 1.8 sqrt(L) phi1_i mod 2 pi``, then
    ``(sin phi1 cos phi2, sin phi1 sin phi2, cos phi1)``, i = 1, ..., L.
    """
    L = int(L)
    z = 1.0 - (2.0 * np.arange(1, L + 1) - 1.0) / L
    p1 = np.arccos(z)
    p2 = np.mod(SPIRAL_C * np.sqrt(L) * p1, 2 * np.pi)
    return np.stack([np.sin(p1) * np.cos(p2), np.sin(p1) * np.sin(p2), np.cos(p1)], axis=1)


def _normalize(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def check_energy(energy: str, metric: str = "euclidean", lr: float = 1.0, init: str = "auto") -> None:
    if energy not in ENERGIES:
        raise ValueError(f"energy must be 'coulomb', 'distance' or 'variance', got {energy!r}")
    if metric not in ("euclidean", "l1"):
        raise ValueError(f"metric must be 'euclidean' or 'l1', got {metric!r}")
    if energy == "variance" and (metric, lr, init) != ("euclidean", 1.0, "auto"):
        raise ValueError("energy='variance' has no metric, lr and init; its only option is n_iter")


def mean_energy(theta: np.ndarray, energy: str, metric: str = "euclidean") -> float:
    """Mean pairwise energy (1/L^2) sum_{i != j} f(||theta_i - theta_j||).

    ``energy="coulomb"``: f(r) = 1/r; ``energy="distance"``: f(r) = r (to be
    maximized). ``metric="l1"`` uses the l1 distance (official code).
    ``energy="variance"``: sqrt(1 - s^2) + s arcsin(s) of the inner products s.
    """
    check_energy(energy, metric)
    if energy == "variance":
        return _variance_energy(theta)[0]
    L = theta.shape[0]
    diff = theta[:, None, :] - theta[None, :, :]
    r = np.abs(diff).sum(-1) if metric == "l1" else np.sqrt((diff * diff).sum(-1))
    off = ~np.eye(L, dtype=bool)
    if energy == "coulomb":
        return float((1.0 / r[off]).sum() / L ** 2)
    return float(r[off].sum() / L ** 2)


def _energy_grad(theta, energy, metric):
    """Gradient of the official loss (mean over the L^2 pairs) w.r.t. theta (L, d).

    loss = mean_{i,j} 1/(r_ij [+ eps]) (coulomb) or -mean_{i,j} r_ij (distance),
    so grad_i = (2/L^2) sum_j f'(r_ij) dr_ij/dtheta_i.
    """
    L = theta.shape[0]
    if metric == "l1":
        diff = theta[:, None, :] - theta[None, :, :]
        r = np.abs(diff).sum(-1)
        fp = -1.0 / (r + L1_ENERGY_EPS) ** 2 if energy == "coulomb" else -np.ones_like(r)
        return (2.0 / L ** 2) * np.einsum("ij,ijk->ik", fp, np.sign(diff))
    sq = (theta * theta).sum(1)
    r2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (theta @ theta.T), 0.0)
    np.fill_diagonal(r2, 1.0)
    r = np.sqrt(r2)
    w = -1.0 / (r2 * r) if energy == "coulomb" else -1.0 / r
    np.fill_diagonal(w, 0.0)
    return (2.0 / L ** 2) * (theta * w.sum(1)[:, None] - w @ theta)


def _variance_energy(theta):
    """(1/L^2) sum_{i != j} sqrt(1 - s_ij^2) + s_ij arcsin(s_ij), s_ij = <theta_i, theta_j>, and its gradient (L, d)."""
    L = theta.shape[0]
    s = np.clip(theta @ theta.T, -1.0, 1.0)
    np.fill_diagonal(s, 0.0)
    angle = np.arcsin(s)
    return float((np.sqrt(1.0 - s * s) + s * angle).sum() - L) / L ** 2, (2.0 / L ** 2) * (angle @ theta)


def _least_variance(theta, n_iter):
    """The set (L, d) that L-BFGS reaches from ``theta``, over the vectors x with theta = x / ||x||."""
    from scipy.optimize import minimize

    def loss(x):
        x = x.reshape(theta.shape)
        r = np.linalg.norm(x, axis=1, keepdims=True)
        u = x / r
        value, g = _variance_energy(u)
        return value * len(u), ((g - (g * u).sum(1, keepdims=True) * u) / r * len(u)).ravel()

    options = dict(maxiter=n_iter, ftol=1e-13, gtol=1e-9)
    out = minimize(loss, theta.ravel(), jac=True, method="L-BFGS-B", options=options)
    return _normalize(out.x.reshape(theta.shape))


def orthonormal_blocks(L: int, d: int, seed: int = 0) -> np.ndarray:
    """L directions (L, d) in blocks of d orthonormal ones, always the same for a ``seed``."""
    rng = np.random.default_rng(seed)
    if L <= d:
        return np.linalg.qr(rng.normal(size=(d, L)))[0].T
    return np.swapaxes(np.linalg.qr(rng.normal(size=(-(-L // d), d, d)))[0], 1, 2).reshape(-1, d)[:L]


def variance_points(L: int, d: int, n_iter: int = 2000) -> np.ndarray:
    """Minimal-variance point set on S^{d-1}, shape (L, d).

    It minimizes ``mean_{i,j} sqrt(1 - s^2) + s arcsin(s)`` of the inner
    products ``s`` with at most ``n_iter`` steps of L-BFGS, from orthonormal
    blocks. These are already optimal for ``L <= d``, and so are the
    :func:`spread_angles` for d = 2.
    """
    if d == 2:
        return spread_angles(L)
    if L <= d or n_iter == 0:
        return orthonormal_blocks(L, d)
    sets = (_least_variance(orthonormal_blocks(L, d, seed), n_iter) for seed in range(3 if L <= 100 else 1))
    return min(sets, key=lambda theta: _variance_energy(theta)[0])


def spread_angles(L: int) -> np.ndarray:
    """L directions equally spaced up to sign, at the angles ``pi (k + 1/2) / L`` and every second one opposite; (L, 2).

    The linear projections of theta and -theta have the same 1D cost, so equal gaps pi / L between the lines are
    the best set. The signs alternate for the projections where theta and -theta differ, such as Circular.
    """
    k = np.arange(int(L))
    a = np.pi * (k + 0.5) / int(L) + np.pi * (k % 2)
    return np.stack([np.cos(a), np.sin(a)], axis=1)


def default_energy_init(d: int) -> str:
    """Starting set of :func:`energy_points` for ``init="auto"``."""
    return {2: "circle", 3: "spiral"}.get(int(d), "gaussian_sobol")


def energy_points(L: int, d: int, *, energy: str = "coulomb", metric: str = "euclidean", n_iter: int = 2000,
                  lr: float = 1.0, init: str = "auto") -> np.ndarray:
    """Minimal-Coulomb-energy, maximal-distance or minimal-variance point set on S^{d-1}, shape (L, d).

    Projected gradient descent, as in the paper's official code: ``n_iter``
    steps ``theta <- normalize(theta - lr * grad)`` of the mean pairwise loss
    ``mean_{i,j} 1/||theta_i - theta_j||`` (``energy="coulomb"``, CQSW) or
    ``-mean_{i,j} ||theta_i - theta_j||`` (``energy="distance"``, DQSW),
    started from the spiral points (d = 3; the paper's initialization) or the
    Gaussian-mapped Sobol points (d > 3) for ``init="auto"``. The official
    code uses the l1 distance with 1/(r + 1e-6) in these losses, available as
    ``metric="l1"``; the default is the Euclidean distance (the Coulomb
    energy of the paper's formula).

    d = 2 (``init="auto"`` / ``"circle"``) is solved in closed form, without
    optimization (``n_iter``, ``lr`` and ``metric`` are ignored):
    :func:`spread_angles`, L angles equally spaced up to sign.
    Sliced costs do not distinguish theta from -theta, so the relevant
    energy is that of the symmetric set {+-theta_l}; on S^1 its minimizer
    (Coulomb and distance energies alike) is the regular 2L-gon, i.e. L
    directions equally spaced up to sign. The regular L-gon of the
    full circle would repeat every direction (up to sign) for even L, and
    the projected gradient descent with step 1 is unstable around it for
    L >= ~30.

    ``energy="variance"`` is :func:`variance_points`.
    """
    L, d = int(L), int(d)
    check_energy(energy, metric, lr, init)
    if energy == "variance":
        return variance_points(L, d, int(n_iter))
    init = default_energy_init(d) if init == "auto" else init
    if init == "circle":
        if d != 2:
            raise ValueError("init='circle' needs d = 2")
        return spread_angles(L)
    if init == "spiral":
        if d != 3:
            raise ValueError("init='spiral' needs d = 3")
        theta = spiral(L)
    elif init == "gaussian_halton":
        theta = gaussian_map(halton(L, d))
    elif init == "gaussian_sobol":
        theta = gaussian_map(sobol(L, d))
    else:
        raise ValueError(f"init must be 'auto', 'circle', 'spiral', 'gaussian_halton' or 'gaussian_sobol', "
                         f"got {init!r}")
    if L == 1:
        return theta
    gram = theta @ theta.T
    np.fill_diagonal(gram, 0.0)
    if gram.max() > 1.0 - 1e-12:
        raise ValueError(f"init={init!r} has coincident points for L={L}, d={d}; choose another init")
    for _ in range(int(n_iter)):
        theta = _normalize(theta - lr * _energy_grad(theta, energy, metric))
    return theta


METHODS = {
    "gaussian_sobol": ("GQSW", "any d"),
    "gaussian_halton": ("GQSW with Halton points", "any d"),
    "equal_area_sobol": ("EQSW", "d = 3"),
    "equal_area_halton": ("EQSW with Halton points", "d = 3"),
    "spiral": ("SQSW", "d = 3"),
    "distance": ("DQSW", "any d (spiral start for d = 3)"),
    "coulomb": ("CQSW", "any d (spiral start for d = 3)"),
    "variance": ("optimal design", "any d"),
}
S2_ONLY = ("equal_area_sobol", "equal_area_halton", "spiral")


def check_method(method: str, d: int) -> None:
    if method not in METHODS:
        raise ValueError(f"unknown QMC method {method!r}; choose from {sorted(METHODS)}")
    if method in S2_ONLY and int(d) != 3:
        raise ValueError(f"the {method!r} construction is defined on S^2 only (d = 3), got d = {d}; "
                         "use 'gaussian_sobol', 'gaussian_halton' or 'coulomb' for other dimensions")


def generate_qmc_set(method: str, d: int, L: int, **options) -> np.ndarray:
    """Compute the deterministic QMC point set ``method`` with L points on S^{d-1}, shape (L, d), float64.

    ``method`` is one of ``gaussian_sobol``, ``gaussian_halton`` (any d),
    ``equal_area_sobol``, ``equal_area_halton``, ``spiral`` (d = 3),
    ``coulomb``, ``distance``, ``variance`` (any d; ``options`` are the energy
    optimization's ``metric``, ``n_iter``, ``lr`` and ``init``, see
    :class:`~sliced_transport.samplers.EnergyQMC`).
    This always recomputes (the energy sets take seconds to minutes for
    L >= 512); :func:`sliced_transport.samplers.load_qmc_set` serves the precomputed ones.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> theta = st.generate_qmc_set("spiral", 3, 50)
    >>> theta.shape, np.allclose(theta, st.SpiralQMC().sample(50, 3, like=theta))
    ((50, 3), True)
    """
    L, d = int(L), int(d)
    if L < 1 or d < 2:
        raise ValueError(f"need L >= 1 and d >= 2, got L={L}, d={d}")
    check_method(method, d)
    if options and method not in ENERGIES:
        raise TypeError(f"{method!r} takes no options, got {sorted(options)}")
    if method.startswith("gaussian_"):
        return gaussian_map(cube_points(method[len("gaussian_"):], L, d))
    if method.startswith("equal_area_"):
        return equal_area_map(cube_points(method[len("equal_area_"):], L, 2))
    if method == "spiral":
        return spiral(L)
    return energy_points(L, d, energy=method, **options)
