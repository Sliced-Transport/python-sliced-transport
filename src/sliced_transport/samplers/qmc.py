# SPDX-License-Identifier: MIT
"""Quasi-Monte Carlo (QMC) directions on the sphere for sliced optimal transport.

Monte Carlo sliced Wasserstein averages the 1D costs over L i.i.d. uniform
directions; its error decays as ``O(L^{-1/2})``. Quasi-Monte Carlo replaces
them by a deterministic low-discrepancy point set on S^{d-1}, which on S^2
gives faster decay for the smooth integrands of sliced Wasserstein. The
constructions follow

    K. Nguyen, N. Bariletto, N. Ho. Quasi-Monte Carlo for 3D Sliced
    Wasserstein. ICLR 2024 (arXiv:2309.11713),

with their estimator names (QSW = quasi sliced Wasserstein):

- ``GaussianQMC``: Sobol / Halton points mapped by ``Phi^{-1}`` and normalized (GQSW, any d);
- ``EqualAreaQMC``: Sobol / Halton points mapped by the Lambert equal-area map (EQSW, d = 3);
- ``SpiralQMC``: generalized spiral points (SQSW, d = 3);
- ``EnergyQMC``: minimal Coulomb energy / maximal distance sets (CQSW / DQSW), and the
  minimal-variance sets of Ni and Huo (arXiv:2612.35792);
- ``FixedQMC``: the above, precomputed and shipped with the package.

Randomized QMC (RQSW): ``randomize="rotation"`` applies a fresh uniformly
random (Haar) rotation to the point set at every call (RRGQSW, RREQSW,
RSQSW, RCQSW, RDQSW) and ``scramble=True`` scrambles the Sobol / Halton
points before the map (RGQSW, REQSW). The paper studies both.

Backends: points are built in numpy (float64, cached) and converted to the
backend, dtype and device of ``like``. Rotations use the backend RNG
(``rng_normal`` + ``qr``), so they accept the same ``rng`` as
:class:`~sliced_transport.samplers.SphereIID` (numpy seed / Generator, torch Generator,
jax key) and work under ``jax.jit``. Scrambling runs in numpy with a seed
drawn from ``rng``; under ``jax.jit`` the key is traced and scrambling raises
(use ``randomize="rotation"``, or sample outside jit and pass ``theta``).
"""

from __future__ import annotations

import functools

import numpy as np

from ..backends import get_backend
from . import _qmc_points as _pts
from ._qmc_data import load_qmc_set, stored_options
from .sphere import _check_sizes

_RANDOMIZE = (None, "rotation")


def _check_randomize(randomize):
    if randomize not in _RANDOMIZE:
        raise ValueError(f"randomize must be None or 'rotation', got {randomize!r}")
    return randomize


def _to_backend(nx, pts, like):
    """numpy float64 points -> array of ``like``'s backend, dtype and device (a fresh copy)."""
    like = nx.asarray(like)
    like = like if nx.is_floating(like) else nx.to_float(like)
    return nx.astype(nx.asarray(np.array(pts, dtype=np.float64), like=like), nx.dtype(like))


def random_rotation(d: int, *, rng=None, like):
    """Uniform (Haar) random orthogonal matrix (d, d) with ``like``'s backend, dtype and device.

    QR of a standard Gaussian matrix with diag(R) >= 0 (backend ``qr`` hook). ``rng`` as for
    :class:`~sliced_transport.samplers.SphereIID`.
    """
    nx = get_backend(like)
    d = int(d)
    return nx.qr(nx.rng_normal(rng, (d, d), like))


@functools.lru_cache(maxsize=256)
def _cached(method: str, d: int, L: int, options: tuple) -> np.ndarray:
    x = _pts.generate_qmc_set(method, d, L, **dict(options))
    x.setflags(write=False)
    return x


class _SphereQMC:
    """Shared machinery: deterministic numpy points + optional random rotation."""

    scramble = False
    uniform = True

    def __init__(self, randomize=None) -> None:
        self.randomize = _check_randomize(randomize)

    def param_shape(self, d: int) -> tuple:
        return (int(d),)

    def points(self, n_projections: int, d: int) -> np.ndarray:
        """The deterministic point set (L, d) as a float64 numpy array (no randomization)."""
        L, d = _check_sizes(n_projections, d)
        if self.scramble:
            raise ValueError("scrambled points are random; use sample(...) with an rng")
        return np.array(self._points(L, d, None))

    def _points(self, L, d, seed):
        raise NotImplementedError

    def _numpy_points(self, L, d, nx, rng):
        """(points, rng for the rotation): scrambling consumes one seed from rng."""
        if not self.scramble:
            return self._points(L, d, None), rng
        seed = nx.draw_seed(rng)
        return self._points(L, d, seed), (seed ^ 0x5DEECE66D) % (2 ** 31)

    def sample(self, n_projections, d, *, rng=None, like):
        """Directions theta of shape (L, d) (see the class docstring)."""
        L, d = _check_sizes(n_projections, d)
        nx = get_backend(like)
        pts, rot_rng = self._numpy_points(L, d, nx, rng)
        theta = _to_backend(nx, pts, like)
        if self.randomize == "rotation":
            theta = nx.matmul(theta, random_rotation(d, rng=rot_rng, like=theta).T)
        return theta

    def _rand_repr(self):
        return "" if self.randomize is None else f", randomize={self.randomize!r}"


class _SequenceQMC(_SphereQMC):
    """Directions mapped from a Sobol or Halton sequence."""

    def __init__(self, sequence: str = "sobol", *, scramble: bool = False, randomize=None):
        if sequence not in ("sobol", "halton"):
            raise ValueError(f"sequence must be 'sobol' or 'halton', got {sequence!r}")
        super().__init__(randomize)
        self.sequence = sequence
        self.scramble = bool(scramble)

    def __repr__(self):
        return f"{type(self).__name__}(sequence={self.sequence!r}, scramble={self.scramble}{self._rand_repr()})"


class GaussianQMC(_SequenceQMC):
    """Gaussian-mapped Sobol or Halton points on S^{d-1}, any d (GQSW; Nguyen et al. 2024).

    ``theta_l = z_l / ||z_l||`` with ``z_l = Phi^{-1}(x_l)`` for the first L
    points ``x_l`` of a low-discrepancy sequence in [0, 1]^d, ``Phi^{-1}`` the
    standard normal quantile (entrywise). As in the official code, ``x_l`` is
    clipped to [1e-6, 1 - 1e-6] and 1e-6 is added to ``z_l``.

    Parameters
    ----------
    sequence : {"sobol", "halton"}
        Sobol (Joe-Kuo directions, via ``scipy.stats.qmc``; the paper's
        choice) or Halton.
    scramble : bool
        Random scrambling of the sequence at every call (RGQSW): scipy's
        linear matrix scrambling + digital shift for Sobol, random digit
        permutations for Halton. The seed is drawn from ``rng``.
    randomize : {None, "rotation"}
        Apply a fresh Haar random rotation at every call (RRGQSW).

    Notes
    -----
    The deterministic set is a prefix of the sequence: ``sample(L, ...)``
    returns the first L points, so sets for increasing L are nested. In
    d = 2 Sobol points on the diagonal map to repeated (antipodal)
    directions; use :class:`EnergyQMC` there (L directions equally spaced
    up to sign). In every dimension a few Sobol points map to exact
    antipodal pairs (theta, -theta), which give the same 1D cost: 3 pairs in
    d = 3, 2 in d = 4 for the tested L in 16..256, so they matter only for
    small L. The Halton variant has none for d >= 3.

    References
    ----------
    K. Nguyen, N. Bariletto, N. Ho. Quasi-Monte Carlo for 3D sliced Wasserstein. ICLR 2024, arXiv:2309.11713.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.random.default_rng(1).normal(size=(2, 100, 5))
    >>> sampler = st.GaussianQMC(randomize="rotation")
    >>> round(float(st.sliced_wasserstein(X, Y + 1, n_projections=64, sampler=sampler, rng=0)), 3)
    0.995
    """

    def _points(self, L, d, seed):
        if d < 2:
            raise ValueError(f"QMC directions need d >= 2, got d = {d}")
        if self.scramble:
            return _pts.gaussian_map(_pts.cube_points(self.sequence, L, d, scramble=True, seed=seed))
        return _cached(f"gaussian_{self.sequence}", d, L, ())


class EqualAreaQMC(_SequenceQMC):
    """Equal-area (Lambert) mapped Sobol or Halton points on S^2 (EQSW; Nguyen et al. 2024).

    A 2D point (x, y) in [0, 1]^2 maps to
    ``(2 sqrt(y - y^2) cos(2 pi x), 2 sqrt(y - y^2) sin(2 pi x), 1 - 2 y)``,
    which carries the uniform measure of the square to the uniform measure of
    the sphere. Only d = 3.

    Parameters
    ----------
    sequence : {"sobol", "halton"}
        2D low-discrepancy sequence.
    scramble : bool
        Scramble the 2D points at every call (REQSW).
    randomize : {None, "rotation"}
        Fresh Haar random rotation at every call (RREQSW).

    References
    ----------
    K. Nguyen, N. Bariletto, N. Ho. Quasi-Monte Carlo for 3D sliced Wasserstein. ICLR 2024, arXiv:2309.11713.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> theta = st.EqualAreaQMC().sample(4, 3, like=np.zeros(1))
    >>> np.round(theta[:, 2], 3).tolist()                                    # heights on the sphere
    [1.0, 0.0, 0.5, -0.5]
    >>> st.EqualAreaQMC("halton", randomize="rotation").sample(50, 3, rng=0, like=theta).shape
    (50, 3)
    """

    def _points(self, L, d, seed):
        _pts.check_method(f"equal_area_{self.sequence}", d)
        if self.scramble:
            return _pts.equal_area_map(_pts.cube_points(self.sequence, L, 2, scramble=True, seed=seed))
        return _cached(f"equal_area_{self.sequence}", d, L, ())


class SpiralQMC(_SphereQMC):
    """Generalized spiral points on S^2 (SQSW; Nguyen et al. 2024). Only d = 3.

    For i = 1, ..., L: ``z_i = 1 - (2i - 1)/L``, ``phi1_i = arccos(z_i)``,
    ``phi2_i = 1.8 sqrt(L) phi1_i mod 2 pi`` and
    ``theta_i = (sin phi1_i cos phi2_i, sin phi1_i sin phi2_i, cos phi1_i)``.
    The set depends on L (not nested).

    Parameters
    ----------
    randomize : {None, "rotation"}
        Fresh Haar random rotation at every call (RSQSW).

    References
    ----------
    K. Nguyen, N. Bariletto, N. Ho. Quasi-Monte Carlo for 3D sliced Wasserstein. ICLR 2024, arXiv:2309.11713.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> theta = st.SpiralQMC().sample(4, 3, like=np.zeros(1))
    >>> np.round(theta[:, 2], 3).tolist()                                    # 1 - (2 i - 1) / 4
    [0.75, 0.25, -0.25, -0.75]
    """

    def _points(self, L, d, seed):
        _pts.check_method("spiral", d)
        return _cached("spiral", d, L, ())

    def __repr__(self):
        return f"SpiralQMC({self._rand_repr()[2:]})"


class EnergyQMC(_SphereQMC):
    """Points on S^{d-1} that optimize a pairwise energy (Nguyen et al. 2024; Ni and Huo 2026).

    ``energy="coulomb"`` minimizes ``sum_{i != j} 1/||theta_i - theta_j||`` (CQSW),
    ``energy="distance"`` maximizes ``sum_{i, j} ||theta_i - theta_j||`` (DQSW),
    ``energy="variance"`` minimizes ``sum_{i != j} sqrt(1 - s^2) + s arcsin(s)``
    with ``s = <theta_i, theta_j>``: Ni and Huo derive it from the variance of
    the average over a randomly rotated set, so use it with
    ``randomize="rotation"``. It suits a small number of projections.

    The first two are computed as in the official code of Nguyen et al.: ``n_iter`` projected
    gradient steps (step ``lr`` on the mean over the L^2 pairs, then
    renormalization) from the spiral points (d = 3) or the Gaussian-mapped
    Sobol points (d > 3). The last one uses L-BFGS from orthonormal blocks.

    In d = 2 the optimal set is returned directly, without optimization: the
    L directions at angles ``pi (k + 1/2) / L``, with alternating signs.
    Sliced costs do not distinguish theta from -theta, so this is the
    minimizer of the energy of the symmetric set {+-theta_l} (the regular
    2L-gon) and has no antipodal duplicates, unlike the regular L-gon of the
    full circle for even L.

    The optimization costs ``O(n_iter L^2 d)``, so the sets of
    :func:`~sliced_transport.samplers.available_qmc_sets` (d = 3 and some larger d, L
    from 16 to 2048) are loaded from the package data; other sizes are
    computed on first use and cached in memory.

    Parameters
    ----------
    energy : {"coulomb", "distance", "variance"}
        Objective.
    randomize : {None, "rotation"}
        Fresh Haar random rotation at every call (RCQSW / RDQSW).
    metric : {"euclidean", "l1"}
        Distance in the objective. The official code uses the l1 distance
        (with ``1/(r + 1e-6)``); ``"euclidean"`` is the Coulomb energy of the
        paper's formula. Only the Euclidean sets are precomputed.
    n_iter, lr : int, float
        Projected gradient descent schedule (official code: 2000, 1.0).
        For ``"variance"``, ``n_iter`` is the largest number of steps and the only option.
    init : {"auto", "spiral", "circle", "gaussian_sobol", "gaussian_halton"}
        Starting set; ``"auto"`` is spiral for d = 3, the closed-form half
        circle (``"circle"``, no optimization) for d = 2 and Gaussian-Sobol
        otherwise.
    use_fixed : bool
        Serve the precomputed set when it exists for these options.

    References
    ----------
    K. Nguyen, N. Bariletto, N. Ho. Quasi-Monte Carlo for 3D sliced Wasserstein. ICLR 2024, arXiv:2309.11713.

    X. S. Ni, X. Huo. Certified optimal designs for randomized projection estimators. arXiv:2612.35792, 2026.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> theta = st.EnergyQMC().sample(4, 3, like=np.zeros(1))                # a regular tetrahedron
    >>> np.round(theta @ theta[0], 3).tolist()
    [1.0, -0.333, -0.333, -0.333]
    """

    def __init__(self, energy: str = "coulomb", randomize=None, *, metric: str = "euclidean", n_iter: int = 2000,
                 lr: float = 1.0, init: str = "auto", use_fixed: bool = True):
        _pts.check_energy(energy, metric, lr, init)
        super().__init__(randomize)
        self.energy, self.metric, self.n_iter, self.lr = energy, metric, int(n_iter), float(lr)
        self.init, self.use_fixed = init, bool(use_fixed)

    def options(self, d: int) -> dict:
        """Construction options for dimension d (``init`` resolved), as recorded in the fixed-set manifest."""
        if self.energy == "variance":
            return {"n_iter": self.n_iter}
        init = _pts.default_energy_init(d) if self.init == "auto" else self.init
        return {"metric": self.metric, "n_iter": self.n_iter, "lr": self.lr, "init": init}

    def _points(self, L, d, seed):
        _pts.check_method(self.energy, d)
        opts = self.options(d)
        if self.use_fixed and stored_options(self.energy, d, L) == opts:
            return load_qmc_set(self.energy, d, L)
        return _cached(self.energy, d, L, tuple(sorted(opts.items())))

    def __repr__(self):
        return (f"EnergyQMC(energy={self.energy!r}{self._rand_repr()}, metric={self.metric!r}, n_iter={self.n_iter}, "
                f"lr={self.lr}, init={self.init!r}, use_fixed={self.use_fixed})")


class FixedQMC(_SphereQMC):
    """Precomputed point set ``method`` loaded from the package data (:func:`~sliced_transport.samplers.load_qmc_set`).

    ``sample(L, d, ...)`` returns the stored (L, d) set; a size that is not
    stored raises ``KeyError`` listing the stored ones. The sets are
    bit-for-bit those of ``scripts/gen_qmc_sets.py`` (SHA-256 checked).

    Parameters
    ----------
    method : str
        ``gaussian_sobol``, ``gaussian_halton``, ``equal_area_sobol``,
        ``equal_area_halton``, ``spiral``, ``distance`` or ``coulomb``.
    randomize : {None, "rotation"}
        Fresh Haar random rotation at every call.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.random.default_rng(1).normal(size=(2, 100, 3))
    >>> sampler = st.FixedQMC("coulomb")
    >>> round(float(st.sliced_wasserstein(X, Y + 1, n_projections=128, sampler=sampler)), 3)
    1.136
    """

    def __init__(self, method: str, randomize=None):
        if method not in _pts.METHODS:
            raise ValueError(f"unknown QMC method {method!r}; choose from {sorted(_pts.METHODS)}")
        super().__init__(randomize)
        self.method = method

    def _points(self, L, d, seed):
        return load_qmc_set(self.method, d, L)

    def __repr__(self):
        return f"FixedQMC({self.method!r}{self._rand_repr()})"


class SphereOrthogonal:
    """Random orthogonal directions: blocks of d orthonormal vectors from independent Haar rotations.

    Orthogonal Monte Carlo, studied by Rowland et al. (2019).
    L that is not a multiple of d uses the first rows of the last block.
    theta has shape (L, d).

    References
    ----------
    M. Rowland, J. Hron, Y. Tang, K. Choromanski, T. Sarlos, A. Weller. Orthogonal estimation of Wasserstein
    distances. AISTATS 2019, arXiv:1903.03784.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> theta = st.SphereOrthogonal().sample(6, 3, rng=0, like=np.zeros(1))  # two blocks of three
    >>> np.allclose(theta[:3] @ theta[:3].T, np.eye(3))
    True
    """

    uniform = True

    def block_size(self, d: int) -> int:
        """Number of consecutive directions that depend on each other."""
        return int(d)

    def param_shape(self, d: int) -> tuple:
        return (int(d),)

    def sample(self, n_projections, d, *, rng=None, like):
        L, d = _check_sizes(n_projections, d)
        nx = get_backend(like)
        if L < d:
            return nx.matrix_transpose(nx.qr(nx.rng_normal(rng, (d, L), like)))
        blocks = -(-L // d)
        Q = nx.qr(nx.rng_normal(rng, (blocks, d, d), like))
        return Q.reshape(blocks * d, d)[:L]

    def __repr__(self):
        return "SphereOrthogonal()"


def _frames_from_normals(n: np.ndarray) -> np.ndarray:
    """Right-handed orthonormal frames (L, 3, 2) [u1, u2] of the planes orthogonal to unit normals n (L, 3).

    u1 is the normalized projection of the coordinate axis least aligned with
    n, and u2 = n x u1, so u1 x u2 = n.
    """
    e = np.eye(3)[np.argmin(np.abs(n), axis=1)]
    u1 = e - (e * n).sum(1, keepdims=True) * n
    u1 /= np.linalg.norm(u1, axis=1, keepdims=True)
    u2 = np.cross(n, u1)
    return np.stack([u1, u2], axis=-1)


class StiefelQMC:
    """QMC great circles of S^2 for spherical sliced Wasserstein: frames (L, 3, 2) with QMC normals.

    In d = 3 a great circle is determined by its unit normal n. The 1D
    circle OT cost is invariant to rotations of the circle, so the projection cost
    of a frame U = [u1, u2] depends only on n = u1 x u2: taking the normals
    from a QMC point set on S^2 gives QMC great circles (a natural extension
    of Nguyen et al. 2024 to :class:`~sliced_transport.projections.SphereToCircle`; not in
    the paper). With ``randomize="rotation"`` the frames are rotated by a
    fresh random rotation R (``R U``). Only d = 3 and k = 2; other
    dimensions use :class:`~sliced_transport.samplers.StiefelIID`.

    Parameters
    ----------
    normals : sphere QMC sampler, optional
        Source of the normals (default :class:`SpiralQMC`); it must not be
        randomized by rotation itself (randomize here instead), but may be
        scrambled.
    randomize : {None, "rotation"}
        Fresh Haar random rotation of all frames at every call.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> X, Y = np.eye(3), -np.eye(3)                                         # rows of norm 1
    >>> sampler = st.StiefelQMC(randomize="rotation")
    >>> round(float(st.spherical_sliced_wasserstein(X, Y, sampler=sampler, rng=0)), 3)
    0.272
    """

    k = 2

    def __init__(self, normals=None, randomize=None) -> None:
        normals = SpiralQMC() if normals is None else normals
        if not isinstance(normals, _SphereQMC):
            raise TypeError(f"normals must be a QMC sphere sampler (GaussianQMC, SpiralQMC, ...), got {normals!r}")
        if normals.randomize is not None:
            raise ValueError("pass randomize to StiefelQMC, not to its normals sampler")
        self.normals = normals
        self.randomize = _check_randomize(randomize)

    def param_shape(self, d: int) -> tuple:
        return (int(d), 2)

    def sample(self, n_projections, d, *, rng=None, like):
        L, d = _check_sizes(n_projections, d)
        if d != 3:
            raise ValueError(f"StiefelQMC builds great circles of S^2 (d = 3), got d = {d}; use StiefelIID")
        nx = get_backend(like)
        n, rot_rng = self.normals._numpy_points(L, d, nx, rng)
        U = _to_backend(nx, _frames_from_normals(np.asarray(n)), like)
        if self.randomize == "rotation":
            U = nx.matmul(random_rotation(3, rng=rot_rng, like=U), U)
        return U

    def __repr__(self):
        r = "" if self.randomize is None else f", randomize={self.randomize!r}"
        return f"StiefelQMC(normals={self.normals!r}{r})"
