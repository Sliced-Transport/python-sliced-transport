# SPDX-License-Identifier: MIT
"""Quasi-Monte Carlo directions (sliced_transport.samplers.qmc) and the precomputed fixed sets.

References: the official Quasi-SW code (tests/_qsw_reference.py, transcribed
from https://github.com/khainb/Quasi-SW) for the paper's constructions
(Nguyen, Bariletto, Ho, ICLR 2024), scipy.stats.qmc for the Halton sequence
and scipy.special.ndtri for the normal quantile, closed-form sliced
Wasserstein values, and a Gauss-Legendre x trapezoid product quadrature on
S^2 for smooth spherical integrals.
"""

import importlib.util
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from _arrays import BACKENDS, HAS_CUDA, jax, jnp, needs_cuda, needs_jax, needs_torch, to_b, to_np, torch

import sliced_transport as st
from sliced_transport import (
    EnergyQMC,
    EqualAreaQMC,
    FixedQMC,
    GaussianQMC,
    Sampler,
    SphereIID,
    SphereOrthogonal,
    SphereToCircle,
    SpiralQMC,
    StiefelIID,
    StiefelQMC,
    available_qmc_sets,
    generate_qmc_set,
    load_qmc_set,
    sliced_cost,
    sliced_cost_details,
    sliced_wasserstein,
)
from sliced_transport.samplers import _qmc_data, _qmc_points, random_rotation

try:
    import scipy
    from scipy.special import ndtri as sp_ndtri
    from scipy.stats import qmc as sp_qmc
except ImportError:
    scipy = None

needs_scipy = pytest.mark.skipif(scipy is None, reason="no scipy")

DETERMINISTIC = {
    "gaussian_sobol": lambda: GaussianQMC("sobol"),
    "gaussian_halton": lambda: GaussianQMC("halton"),
    "equal_area_sobol": lambda: EqualAreaQMC("sobol"),
    "equal_area_halton": lambda: EqualAreaQMC("halton"),
    "spiral": lambda: SpiralQMC(),
    "coulomb": lambda: EnergyQMC("coulomb"),
    "distance": lambda: EnergyQMC("distance"),
    "variance": lambda: EnergyQMC("variance"),
}


def seed_for(backend, s):
    return jax.random.key(s) if backend == "jax" else s


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def gauss_sphere_quadrature(n=160):
    """Nodes (N, 3) and weights (N,) integrating against the uniform probability on S^2.

    Gauss-Legendre in z = cos(polar angle) x trapezoid in the azimuth: exact
    for spherical polynomials of degree < 2n.
    """
    z, w = np.polynomial.legendre.leggauss(n)
    phi = (np.arange(2 * n) + 0.5) * np.pi / n
    Z, PH = np.meshgrid(z, phi, indexing="ij")
    s = np.sqrt(1 - Z ** 2)
    nodes = np.stack([s * np.cos(PH), s * np.sin(PH), Z], -1).reshape(-1, 3)
    weights = np.repeat(w / 2, 2 * n) / (2 * n)
    return nodes, weights


def gaussian_sw_integrand(dmu, S1, S2):
    """theta -> W_2^2 of the 1D projections of N(m1, S1) and N(m1 + dmu, S2) (closed form)."""
    def f(th):
        v1 = np.einsum("li,ij,lj->l", th, S1, th)
        v2 = np.einsum("li,ij,lj->l", th, S2, th)
        return (th @ dmu) ** 2 + (np.sqrt(v1) - np.sqrt(v2)) ** 2
    return f


def gaussian_problem():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
    return np.array([1.0, -0.5, 0.3]), A @ A.T / 3 + 0.2 * np.eye(3), B @ B.T / 3 + 0.2 * np.eye(3)


def cap_discrepancy(theta, n_caps=4000, seed=0):
    """Lower estimate of the spherical cap discrepancy on S^2 (max over random caps <w, x> <= t).

    sigma(C(w, t)) = (1 + t)/2 on S^2.
    """
    rng = np.random.default_rng(seed)
    w = unit(rng.normal(size=(n_caps, 3)))
    t = rng.uniform(-1, 1, size=n_caps)
    frac = ((theta @ w.T) <= t).mean(0)
    return np.abs(frac - (1 + t) / 2).max()


def test_samplers_follow_protocol():
    for s in [GaussianQMC(), EqualAreaQMC(), SpiralQMC(), EnergyQMC(), FixedQMC("spiral"), SphereOrthogonal(),
              StiefelQMC()]:
        assert isinstance(s, Sampler)
        assert "QMC" in repr(s) or "Orthogonal" in repr(s)
    assert StiefelQMC().param_shape(3) == (3, 2) and SpiralQMC().param_shape(3) == (3,)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("method", sorted(DETERMINISTIC))
def test_deterministic_unit_norm_and_reproducible(backend, method):
    like = to_b(np.zeros(1), backend)
    s = DETERMINISTIC[method]()
    th = to_np(s.sample(64, 3, like=like))
    assert th.shape == (64, 3) and th.dtype == np.float64
    np.testing.assert_allclose(np.linalg.norm(th, axis=1), 1.0, atol=1e-12)
    np.testing.assert_array_equal(th, to_np(s.sample(64, 3, rng=seed_for(backend, 3), like=like)))
    np.testing.assert_array_equal(th, s.points(64, 3))
    assert len(np.unique(th.round(12), axis=0)) == 64


def test_general_dimension_methods():
    for d in [4, 7, 20]:
        for s in [GaussianQMC(), GaussianQMC("halton"), EnergyQMC(n_iter=50, use_fixed=False), EnergyQMC("variance")]:
            th = s.sample(33, d, like=np.zeros(1))
            assert th.shape == (33, d)
            np.testing.assert_allclose(np.linalg.norm(th, axis=1), 1.0, atol=1e-12)
    th = EnergyQMC(use_fixed=False).points(12, 2)
    a = np.pi * (np.arange(12) + 0.5) / 12 + np.pi * (np.arange(12) % 2)
    np.testing.assert_allclose(th, np.stack([np.cos(a), np.sin(a)], 1), atol=1e-14)
    with pytest.raises(ValueError, match="coincident"):
        EnergyQMC(init="gaussian_sobol", use_fixed=False).points(16, 2)
    for s in [EqualAreaQMC(), SpiralQMC(), FixedQMC("spiral")]:
        with pytest.raises((ValueError, KeyError), match="d = 3|d=4"):
            s.sample(10, 4, like=np.zeros(1))
    with pytest.raises(ValueError, match="d = 3"):
        StiefelQMC().sample(10, 4, like=np.zeros(1))
    with pytest.raises(ValueError):
        GaussianQMC("random")
    with pytest.raises(ValueError):
        SpiralQMC(randomize="shift")
    with pytest.raises(ValueError):
        GaussianQMC(scramble=True).points(8, 3)


def _direction_gaps(theta):
    """Angular gaps between the directions of theta (L, 2) taken modulo pi (theta ~ -theta)."""
    a = np.sort(np.mod(np.arctan2(theta[:, 1], theta[:, 0]), np.pi))
    return np.diff(np.concatenate([a, [a[0] + np.pi]]))


@pytest.mark.parametrize("L", [1, 2, 3, 7, 16, 31, 32, 33, 64, 100, 257])
@pytest.mark.parametrize("kw", [dict(), dict(energy="distance"), dict(lr=0.1), dict(n_iter=0), dict(metric="l1"),
                                dict(randomize="rotation"), dict(energy="variance")])
def test_energy_qmc_d2_is_equally_spaced_up_to_sign(L, kw):
    """d = 2: no antipodal duplicates, all gaps pi / L, for odd, even and large L."""
    th = EnergyQMC(**kw).sample(L, 2, rng=0, like=np.zeros(1))
    assert th.shape == (L, 2)
    np.testing.assert_allclose(np.linalg.norm(th, axis=1), 1.0, atol=1e-14)
    np.testing.assert_allclose(_direction_gaps(th), np.pi / L, atol=1e-6)
    if L > 1:
        G = th @ th.T
        np.fill_diagonal(G, 0.0)
        assert np.abs(G).max() <= np.cos(np.pi / L) + 1e-12
    if "randomize" not in kw:
        np.testing.assert_allclose(th, _qmc_points.spread_angles(L), atol=1e-15)
        opts = {k: v for k, v in kw.items() if k != "energy"}
        np.testing.assert_array_equal(th, generate_qmc_set(kw.get("energy", "coulomb"), 2, L, **opts))


def test_sequences_are_nested_and_sets_depend_on_L():
    g = GaussianQMC().points(100, 5)
    np.testing.assert_array_equal(g[:37], GaussianQMC().points(37, 5))
    assert not np.allclose(SpiralQMC().points(37, 3), SpiralQMC().points(100, 3)[:37])


@needs_torch
@needs_scipy
def test_gaussian_and_equal_area_match_official_code():
    import _qsw_reference as ref
    for L in [1, 2, 7, 64, 100]:
        np.testing.assert_allclose(GaussianQMC().points(L, 3), ref.gaussian_sobol(L), atol=1e-14)
        np.testing.assert_allclose(EqualAreaQMC().points(L, 3), ref.equal_area_sobol(L), atol=1e-14)
    np.testing.assert_allclose(GaussianQMC().points(50, 10), ref.gaussian_sobol(50, 10), atol=1e-14)


@needs_torch
def test_spiral_matches_official_code():
    import _qsw_reference as ref
    for L in [1, 5, 64, 333]:
        np.testing.assert_allclose(SpiralQMC().points(L, 3), ref.spiral(L), atol=1e-14)


def test_spiral_matches_the_formula_of_the_paper():
    L = 10
    i = np.arange(1, L + 1)
    p1 = np.arccos(1 - (2 * i - 1) / L)
    p2 = np.mod(1.8 * np.sqrt(L) * p1, 2 * np.pi)
    want = np.stack([np.sin(p1) * np.cos(p2), np.sin(p1) * np.sin(p2), np.cos(p1)], 1)
    np.testing.assert_allclose(SpiralQMC().points(L, 3), want, atol=0)


@needs_torch
@pytest.mark.parametrize("energy", ["coulomb", "distance"])
@pytest.mark.parametrize("metric", ["l1", "euclidean"])
def test_energy_sets_match_official_optimizer(energy, metric):
    """metric='l1' is the official code verbatim; 'euclidean' checks the analytic gradient against autograd."""
    import _qsw_reference as ref
    got = EnergyQMC(energy, metric=metric, n_iter=300, use_fixed=False).points(24, 3)
    np.testing.assert_allclose(got, ref.energy(24, energy, metric, n_iter=300), atol=1e-10)
    assert np.abs(got - SpiralQMC().points(24, 3)).max() > 1e-3


@needs_torch
@needs_scipy
def test_energy_general_d_matches_autograd():
    import _qsw_reference as ref
    init = GaussianQMC().points(20, 6)
    got = EnergyQMC(n_iter=200, use_fixed=False).points(20, 6)
    np.testing.assert_allclose(got, ref.energy(20, "coulomb", "euclidean", n_iter=200, init=init), atol=1e-10)


@pytest.mark.parametrize("L", [16, 64, 256])
def test_energy_optimization_improves_objective(L):
    s = SpiralQMC().points(L, 3)
    c = EnergyQMC("coulomb").points(L, 3)
    dmax = EnergyQMC("distance").points(L, 3)
    assert _qmc_points.mean_energy(c, "coulomb") < _qmc_points.mean_energy(s, "coulomb")
    assert _qmc_points.mean_energy(dmax, "distance") > _qmc_points.mean_energy(s, "distance")


@needs_scipy
def test_halton_matches_scipy_and_ndtri():
    for d in [1, 3, 11]:
        np.testing.assert_allclose(_qmc_points.halton(300, d), sp_qmc.Halton(d, scramble=False).random(300),
                                   atol=2e-16, rtol=0)
    u = np.concatenate([np.linspace(1e-6, 1 - 1e-6, 2001), [1e-6, 0.5, 0.975, 1 - 1e-6]])
    np.testing.assert_allclose(_qmc_points.ndtri(u), sp_ndtri(u), rtol=1e-14, atol=1e-15)
    assert _qmc_points.ndtri(np.array([[0.5]])).shape == (1, 1)


def test_scrambled_halton_is_uniform_and_seeded():
    a = _qmc_points.halton(64, 4, scramble=True, seed=1)
    np.testing.assert_array_equal(a, _qmc_points.halton(64, 4, scramble=True, seed=1))
    assert not np.array_equal(a, _qmc_points.halton(64, 4, scramble=True, seed=2))
    first = np.array([_qmc_points.halton(4, 3, scramble=True, seed=s)[0] for s in range(4000)])
    np.testing.assert_allclose(first.mean(0), 0.5, atol=0.015)
    assert first.min() >= 0 and first.max() < 1
    assert ((a[:, 0] < 0.5).sum()) == 32


def test_equal_area_map_preserves_area():
    """Lambert map: z = 1 - 2y is uniform for uniform y, so cap measures are exact on a grid."""
    g = (np.arange(400) + 0.5) / 400
    u = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    th = _qmc_points.equal_area_map(u)
    np.testing.assert_allclose(np.linalg.norm(th, axis=1), 1.0, atol=1e-14)
    for t in [-0.7, 0.0, 0.3]:
        assert abs((th[:, 2] <= t).mean() - (1 + t) / 2) <= 1 / 400 + 1e-12


@pytest.mark.parametrize("L", [128, 512])
def test_cap_discrepancy_and_energy_lower_than_iid(L):
    iid = [SphereIID().sample(L, 3, rng=s, like=np.zeros(1)) for s in range(10)]
    iid_disc = np.mean([cap_discrepancy(t) for t in iid])
    iid_energy = np.mean([_qmc_points.mean_energy(t, "coulomb") for t in iid])
    for method in ["gaussian_sobol", "equal_area_sobol", "spiral", "coulomb", "distance"]:
        th = DETERMINISTIC[method]().points(L, 3)
        assert cap_discrepancy(th) < 0.6 * iid_disc, method
        assert _qmc_points.mean_energy(th, "coulomb") < iid_energy, method


def test_polynomial_moments_integrated_better_than_iid():
    """E[x^2] = 1/3, E[x^4] = 1/5, E[x^2 y^2] = 1/15 on S^2; QMC errors at L = 512 are below the iid RMSE / 4."""
    def err(th):
        x, y, z = th.T
        return max(abs((x * x).mean() - 1 / 3), abs((z ** 4).mean() - 1 / 5), abs((x * x * y * y).mean() - 1 / 15),
                   abs((x * y * z).mean()), abs(th.mean(0)).max())
    rmse = np.sqrt(np.mean([err(SphereIID().sample(512, 3, rng=s, like=np.zeros(1))) ** 2 for s in range(50)]))
    for method in ["gaussian_sobol", "equal_area_sobol", "spiral", "coulomb", "distance"]:
        assert err(DETERMINISTIC[method]().points(512, 3)) < rmse / 4, method


def test_smooth_integral_error_decays_faster_than_mc():
    """Closed-form Gaussian slice costs: QMC errors vs L on S^2 fall faster than the MC RMSE ~ L^-1/2.

    Deterministic errors oscillate with L, so the rate is a least-squares
    slope over L = 32, ..., 1024 (measured: -1.1 to -1.6; Gaussian-Halton
    -0.4 and Coulomb flat at about 2e-4 are only checked against MC).
    """
    dmu, S1, S2 = gaussian_problem()
    f = gaussian_sw_integrand(dmu, S1, S2)
    nodes, w = gauss_sphere_quadrature(160)
    ref = (f(nodes) * w).sum()
    nodes2, w2 = gauss_sphere_quadrature(200)
    assert abs((f(nodes2) * w2).sum() - ref) < 1e-12
    Ls = np.array([32, 64, 128, 256, 512, 1024])
    mc = np.array([np.sqrt(np.mean([(f(SphereIID().sample(L, 3, rng=s, like=np.zeros(1))).mean() - ref) ** 2
                                    for s in range(100)])) for L in Ls])
    assert -0.6 < np.polyfit(np.log(Ls), np.log(mc), 1)[0] < -0.4
    for method in sorted(DETERMINISTIC):
        e = np.array([abs(f(DETERMINISTIC[method]().points(L, 3)).mean() - ref) for L in Ls])
        assert e[-1] < mc[-1] / (3 if method == "gaussian_halton" else 5), method
        if method not in ("gaussian_halton", "coulomb"):
            assert np.polyfit(np.log(Ls), np.log(e), 1)[0] < -0.9, method


@pytest.mark.parametrize("backend", BACKENDS)
def test_sw_closed_form_translation(backend):
    """Y = X + dmu: every slice has W_2^2 = <theta, dmu>^2, so SW_2^2 = |dmu|^2 / d exactly."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    dmu = np.array([1.0, 2.0, -0.5])
    exact = dmu @ dmu / 3
    B = lambda z: to_b(z, backend)
    iid = [float(to_np(sliced_cost(B(X), B(X + dmu), n_projections=256, rng=seed_for(backend, s),
                                    split_mean=False)))
           for s in range(20)]
    iid_rmse = np.sqrt(np.mean((np.array(iid) - exact) ** 2))
    for method in ["gaussian_sobol", "equal_area_sobol", "spiral", "coulomb"]:
        v = float(to_np(sliced_cost(B(X), B(X + dmu), n_projections=256, sampler=DETERMINISTIC[method](),
                                    rng=seed_for(backend, 0), split_mean=False)))
        assert abs(v - exact) < iid_rmse / 10, method
    v = float(to_np(sliced_cost(B(X), B(X + dmu), n_projections=1024, sampler=SpiralQMC(),
                                split_mean=False)))
    assert abs(v - exact) < 1e-4 * exact


def test_sw_point_clouds_qmc_beats_mc():
    """Empirical point clouds (the paper's setting): QMC SW_2^2 error at L = 512 vs a quadrature reference."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 3)) * np.array([1.0, 0.5, 2.0])
    Y = rng.normal(size=(250, 3)) @ np.array([[1, 0.4, 0], [0, 1, 0.3], [0, 0, 0.7]]) + np.array([1.0, 0.0, -1.0])
    nodes, w = gauss_sphere_quadrature(120)
    ref = float(sliced_cost_details(X, Y, theta=nodes).costs @ w)
    ref_fine = gauss_sphere_quadrature(240)
    ref2 = float(sliced_cost_details(X, Y, theta=ref_fine[0]).costs @ ref_fine[1])
    assert abs(ref - ref2) < 1e-5 * ref
    L = 512
    mc = np.sqrt(np.mean([(float(sliced_cost(X, Y, n_projections=L, rng=s)) - ref) ** 2 for s in range(30)]))
    for method in ["gaussian_sobol", "equal_area_sobol", "spiral", "coulomb", "distance"]:
        v = float(sliced_cost(X, Y, n_projections=L, sampler=DETERMINISTIC[method]()))
        assert abs(v - ref) < mc / 4, method


@pytest.mark.parametrize("name", ["rotation_spiral", "rotation_gaussian", "rotation_coulomb", "scramble_sobol",
                                  "scramble_halton", "scramble_equal_area"])
def test_rqmc_unbiased_with_lower_variance(name):
    """Mean over randomizations matches the exact integral (|z| < 4); variance < iid variance / 4."""
    sampler = {
        "rotation_spiral": SpiralQMC(randomize="rotation"),
        "rotation_gaussian": GaussianQMC(randomize="rotation"),
        "rotation_coulomb": EnergyQMC(randomize="rotation"),
        "scramble_sobol": GaussianQMC(scramble=True),
        "scramble_halton": GaussianQMC("halton", scramble=True),
        "scramble_equal_area": EqualAreaQMC(scramble=True),
    }[name]
    f = gaussian_sw_integrand(*gaussian_problem())
    nodes, w = gauss_sphere_quadrature(160)
    ref = (f(nodes) * w).sum()
    L, R = 64, 400
    g = np.random.default_rng(0)
    q = np.array([f(sampler.sample(L, 3, rng=g, like=np.zeros(1))).mean() for _ in range(R)])
    m = np.array([f(SphereIID().sample(L, 3, rng=g, like=np.zeros(1))).mean() for _ in range(R)])
    assert abs(q.mean() - ref) < 4 * q.std() / np.sqrt(R) + 1e-12
    assert q.var() < m.var() / 4


def test_rotation_makes_each_direction_uniform():
    th = np.stack([SpiralQMC(randomize="rotation").sample(8, 3, rng=s, like=np.zeros(1))[3] for s in range(20000)])
    np.testing.assert_allclose(th.mean(0), 0.0, atol=0.02)
    np.testing.assert_allclose(np.cov(th.T, bias=True), np.eye(3) / 3, atol=0.01)


@pytest.mark.parametrize("backend", BACKENDS)
def test_random_rotation_is_orthogonal_and_seeded(backend):
    like = to_b(np.zeros(1), backend)
    R = to_np(random_rotation(5, rng=seed_for(backend, 1), like=like))
    np.testing.assert_allclose(R @ R.T, np.eye(5), atol=1e-14)
    np.testing.assert_array_equal(R, to_np(random_rotation(5, rng=seed_for(backend, 1), like=like)))
    s = GaussianQMC(randomize="rotation")
    a = to_np(s.sample(32, 5, rng=seed_for(backend, 1), like=like))
    np.testing.assert_array_equal(a, to_np(s.sample(32, 5, rng=seed_for(backend, 1), like=like)))
    assert not np.allclose(a, to_np(s.sample(32, 5, rng=seed_for(backend, 2), like=like)))
    np.testing.assert_allclose(a, GaussianQMC().points(32, 5) @ R.T, atol=1e-14)
    np.testing.assert_allclose(a @ a.T, GaussianQMC().points(32, 5) @ GaussianQMC().points(32, 5).T, atol=1e-13)


@pytest.mark.parametrize("backend", BACKENDS)
def test_scramble_seeded_by_backend_rng(backend):
    like = to_b(np.zeros(1), backend)
    s = GaussianQMC(scramble=True, randomize="rotation")
    a = to_np(s.sample(16, 3, rng=seed_for(backend, 4), like=like))
    np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-12)
    np.testing.assert_array_equal(a, to_np(s.sample(16, 3, rng=seed_for(backend, 4), like=like)))
    assert not np.allclose(a, to_np(s.sample(16, 3, rng=seed_for(backend, 5), like=like)))
    if backend == "numpy":
        g1, g2 = np.random.default_rng(0), np.random.default_rng(0)
        np.testing.assert_array_equal(s.sample(16, 3, rng=g1, like=like), s.sample(16, 3, rng=g2, like=like))
        assert not np.allclose(s.sample(16, 3, like=like), s.sample(16, 3, like=like))
    if backend == "torch":
        gen = torch.Generator().manual_seed(0)
        b1 = to_np(s.sample(16, 3, rng=gen, like=like))
        assert not np.allclose(b1, to_np(s.sample(16, 3, rng=gen, like=like)))
        assert s.sample(4, 3, like=like).shape == (4, 3)


@needs_torch
def test_torch_dtype_device():
    devices = ["cpu"] + (["cuda"] if HAS_CUDA else [])
    for dev in devices:
        like = torch.zeros(1, dtype=torch.float32, device=dev)
        for s in [GaussianQMC(), SpiralQMC(randomize="rotation"), GaussianQMC("halton", scramble=True),
                  EnergyQMC(), FixedQMC("coulomb", randomize="rotation"), SphereOrthogonal()]:
            th = s.sample(16, 3, rng=torch.Generator(device=dev).manual_seed(0), like=like)
            assert th.dtype == torch.float32 and th.device.type == dev and th.shape == (16, 3)
            torch.testing.assert_close(th.norm(dim=1), torch.ones(16, device=dev))
        U = StiefelQMC(randomize="rotation").sample(16, 3, rng=0, like=like)
        assert U.dtype == torch.float32 and U.device.type == dev and U.shape == (16, 3, 2)
    th = SpiralQMC().sample(16, 3, like=torch.zeros(1, dtype=torch.float64))
    np.testing.assert_array_equal(to_np(th), SpiralQMC().points(16, 3))


@needs_cuda
def test_cuda_matches_cpu():
    X = np.random.default_rng(0).normal(size=(50, 3))
    Y = X + 0.3
    for s in [EqualAreaQMC(), SpiralQMC(randomize="rotation")]:
        vals = [float(sliced_cost(torch.as_tensor(X, device=dev), torch.as_tensor(Y, device=dev), sampler=s,
                                  n_projections=64, rng=7)) for dev in ["cpu", "cuda"]]
        np.testing.assert_allclose(vals[0], vals[1], rtol=1e-12)


@needs_jax
def test_jax_jit_with_rotation_and_explicit_theta():
    X = jnp.asarray(np.random.default_rng(0).normal(size=(40, 3)))
    Y = X + 0.5
    s = SpiralQMC(randomize="rotation")

    @jax.jit
    def f(X, Y, key):
        return sliced_cost(X, Y, sampler=s, n_projections=64, rng=key)

    key = jax.random.key(3)
    np.testing.assert_allclose(float(f(X, Y, key)), float(sliced_cost(X, Y, sampler=s, n_projections=64, rng=key)),
                               rtol=1e-12)
    g = jax.jit(lambda X, Y: sliced_cost(X, Y, sampler=EnergyQMC(), n_projections=64, split_mean=False))
    theta = EnergyQMC().sample(64, 3, like=X)
    h = jax.jit(lambda X, Y, th: sliced_cost(X, Y, theta=th))
    np.testing.assert_allclose(float(g(X, Y)), float(h(X, Y, theta)), rtol=1e-12)
    np.testing.assert_allclose(float(g(X, Y)), 0.25 * 3 / 3, rtol=1e-2)
    gx = jax.grad(lambda X: sliced_cost(X, Y, theta=theta))(X)
    assert np.isfinite(np.asarray(gx)).all()
    with pytest.raises(ValueError, match="concrete PRNG key"):
        jax.jit(lambda X, key: GaussianQMC(scramble=True).sample(8, 3, rng=key, like=X))(X, key)
    with pytest.raises(ValueError, match="PRNG key"):
        GaussianQMC(scramble=True).sample(8, 3, like=X)


@needs_jax
def test_jax_float32_default():
    jax.config.update("jax_enable_x64", False)
    try:
        th = SpiralQMC(randomize="rotation").sample(8, 3, rng=jax.random.key(0), like=jnp.zeros(1, jnp.float32))
        assert th.dtype == jnp.float32
    finally:
        jax.config.update("jax_enable_x64", True)


@needs_torch
def test_torch_autograd_through_qmc_sw():
    X = torch.randn(30, 3, dtype=torch.float64, requires_grad=True)
    Y = torch.randn(30, 3, dtype=torch.float64)
    sliced_wasserstein(X, Y, sampler=SpiralQMC(randomize="rotation"), n_projections=32, rng=0).backward()
    assert torch.isfinite(X.grad).all()


@pytest.mark.parametrize("L, d, inner", [(3, 5, 0.0), (7, 7, 0.0), (4, 3, 1 / 3), (6, 3, 5 ** -0.5), (10, 5, 1 / 3),
                                         (16, 6, 1 / 3), (28, 7, 1 / 3), (11, 10, 1 / 10)])
def test_variance_energy_finds_the_known_optimal_sets(L, d, inner):
    """Orthonormal directions, the simplex, and the other equiangular sets: every |<theta_i, theta_j>| is the same."""
    theta = EnergyQMC("variance").points(L, d)
    np.testing.assert_allclose(np.abs(theta @ theta.T)[~np.eye(L, dtype=bool)], inner, atol=2e-5)


def test_variance_energy_gives_the_variance_of_a_rotated_set():
    """SW_1 of a shifted copy is the mean of |<theta, v>|: its variance over the rotation is eq. (14) of the paper."""
    from math import gamma, pi
    L, d, v = 12, 4, np.array([1.0, -2.0, 0.5, 1.5])
    mean = gamma(d / 2) / (pi ** 0.5 * gamma((d + 1) / 2))
    relative = {}
    for energy in ("variance", "coulomb"):
        sampler = EnergyQMC(energy, randomize="rotation")
        values = np.array([np.abs(sampler.sample(L, d, rng=k, like=v) @ v).mean() for k in range(3000)])
        pairs = L ** 2 * _qmc_points.mean_energy(sampler.points(L, d), "variance") + L * pi / 2
        relative[energy] = 2 / (pi * d) * pairs / (L * mean) ** 2 - 1
        assert values.mean() == pytest.approx(mean * np.linalg.norm(v), rel=0.005)
        assert values.var() / (mean ** 2 * (v @ v)) == pytest.approx(relative[energy], rel=0.15)
    assert relative["variance"] < 0.5 * relative["coulomb"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_variance_energy_is_exact_for_the_squared_distance_of_a_shifted_copy(backend):
    X = np.random.default_rng(0).normal(size=(40, 5))
    shift = np.array([1.0, 0.0, -2.0, 0.5, 0.0])
    for L in (5, 10):
        value = st.sliced_cost(to_b(X, backend), to_b(X + shift, backend), n_projections=L, split_mean=False,
                               sampler=EnergyQMC("variance", randomize="rotation"), rng=seed_for(backend, 1))
        assert float(value) == pytest.approx(shift @ shift / 5, rel=1e-6)


def test_variance_energy_options():
    for wrong in (dict(metric="l1"), dict(lr=0.1), dict(init="spiral")):
        with pytest.raises(ValueError, match="its only option is n_iter"):
            EnergyQMC("variance", **wrong)
    with pytest.raises(ValueError, match="'coulomb', 'distance' or 'variance'"):
        EnergyQMC("energy")
    start = EnergyQMC("variance", n_iter=0).points(9, 4)
    np.testing.assert_allclose(start[4:8] @ start[4:8].T, np.eye(4), atol=1e-13)
    best = _qmc_points.mean_energy(EnergyQMC("variance").points(9, 4), "variance")
    assert best < _qmc_points.mean_energy(start, "variance")
    np.testing.assert_array_equal(generate_qmc_set("variance", 4, 9), EnergyQMC("variance").points(9, 4))
    few = EnergyQMC("variance").points(5, 2000)
    np.testing.assert_allclose(few @ few.T, np.eye(5), atol=1e-13)


@pytest.mark.parametrize("backend", BACKENDS)
def test_sphere_orthogonal_blocks(backend):
    like = to_b(np.zeros(1), backend)
    th = to_np(SphereOrthogonal().sample(13, 4, rng=seed_for(backend, 0), like=like))
    assert th.shape == (13, 4)
    for b in range(3):
        blk = th[4 * b: 4 * b + 4]
        np.testing.assert_allclose(blk @ blk.T, np.eye(len(blk)), atol=1e-13)
    th = SphereOrthogonal().sample(40000, 4, rng=1, like=np.zeros(1))
    np.testing.assert_allclose(th.mean(0), 0.0, atol=0.02)
    np.testing.assert_allclose(np.cov(th.T, bias=True), np.eye(4) / 4, atol=0.01)


def sphere_problem(seed=0, n=60):
    rng = np.random.default_rng(seed)
    X = unit(rng.normal(size=(n, 3)))
    Y = unit(rng.normal(size=(n, 3)) + np.array([1.5, 0.0, 0.5]))
    return X, Y


def test_stiefel_qmc_frames():
    U = StiefelQMC().sample(50, 3, like=np.zeros(1))
    np.testing.assert_allclose(np.swapaxes(U, 1, 2) @ U, np.broadcast_to(np.eye(2), (50, 2, 2)), atol=1e-14)
    np.testing.assert_allclose(np.cross(U[..., 0], U[..., 1]), SpiralQMC().points(50, 3), atol=1e-14)
    U2 = StiefelQMC(GaussianQMC("halton")).sample(50, 3, like=np.zeros(1))
    np.testing.assert_allclose(np.cross(U2[..., 0], U2[..., 1]), GaussianQMC("halton").points(50, 3), atol=1e-14)
    with pytest.raises(ValueError):
        StiefelQMC(SpiralQMC(randomize="rotation"))
    with pytest.raises(TypeError):
        StiefelQMC(SphereIID())


def test_circle_slice_cost_depends_only_on_the_normal():
    """Rotating a frame within its plane leaves the circle OT cost unchanged (basis of StiefelQMC)."""
    X, Y = sphere_problem()
    U = StiefelIID(2).sample(10, 3, rng=0, like=X)
    a = np.random.default_rng(1).uniform(0, 2 * np.pi, 10)
    c, s = np.cos(a)[:, None], np.sin(a)[:, None]
    V = np.stack([c * U[..., 0] + s * U[..., 1], -s * U[..., 0] + c * U[..., 1]], -1)
    for p in [1, 2]:
        cu = sliced_cost_details(X, Y, projection=SphereToCircle(), theta=U, cost=p).costs
        cv = sliced_cost_details(X, Y, projection=SphereToCircle(), theta=V, cost=p).costs
        np.testing.assert_allclose(cu, cv, rtol=1e-10, atol=1e-12)


def test_spherical_sw_qmc_more_accurate_and_rqmc_unbiased():
    X, Y = sphere_problem()
    proj = SphereToCircle()
    nodes, w = gauss_sphere_quadrature(100)
    ref = float(sliced_cost_details(X, Y, projection=proj, theta=_frames(nodes)).costs @ w)
    L = 256
    mc = np.array([float(sliced_cost(X, Y, projection=proj, n_projections=L, rng=s)) for s in range(40)])
    mc_rmse = np.sqrt(np.mean((mc - ref) ** 2))
    for normals in [SpiralQMC(), GaussianQMC(), EnergyQMC()]:
        v = float(sliced_cost(X, Y, projection=proj, n_projections=L, sampler=StiefelQMC(normals)))
        assert abs(v - ref) < mc_rmse / 3, repr(normals)
    q = np.array([float(sliced_cost(X, Y, projection=proj, n_projections=64,
                                    sampler=StiefelQMC(randomize="rotation"), rng=s)) for s in range(300)])
    assert abs(q.mean() - ref) < 4 * q.std() / np.sqrt(300)
    m = np.array([float(sliced_cost(X, Y, projection=proj, n_projections=64, rng=1000 + s)) for s in range(300)])
    assert q.var() < m.var() / 4


def _frames(normals):
    from sliced_transport.samplers.qmc import _frames_from_normals
    return _frames_from_normals(normals)


def test_fixed_sets_manifest_and_checksums():
    man = _qmc_data.manifest()
    assert man["format"] == _qmc_data.FORMAT_VERSION and man["sets"]
    keys = available_qmc_sets()
    for m in ["gaussian_sobol", "gaussian_halton", "equal_area_sobol", "equal_area_halton", "spiral", "distance",
              "coulomb"]:
        assert [k[2] for k in available_qmc_sets(m, 3)] == [16, 32, 64, 128, 256, 512, 1024, 2048], m
    assert len(available_qmc_sets("coulomb")) > 8 and available_qmc_sets(d=10)
    total = 0
    for e in man["sets"]:
        with np.load(_qmc_data.DATA_DIR / e["file"]) as z:
            raw = z[e["key"]]
        assert raw.dtype == np.float64 and raw.shape == (e["L"], e["d"])
        assert _qmc_data.checksum(raw) == e["sha256"]
        x = load_qmc_set(e["method"], e["d"], e["L"])
        np.testing.assert_array_equal(x, raw)
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1.0, atol=1e-12)
        total += 1
    assert total == len(keys)
    size = sum(p.stat().st_size for p in _qmc_data.DATA_DIR.iterdir())
    assert size < 5e6


def test_fixed_sets_inside_a_zip_file(tmp_path):
    package = Path(st.__file__).parent
    with zipfile.ZipFile(tmp_path / "pst.zip", "w") as z:
        for f in package.rglob("*"):
            if f.is_file() and "__pycache__" not in f.parts:
                z.write(f, f.relative_to(package.parent))
    code = "import sliced_transport as st; print(st.__file__, len(st.available_qmc_sets()), st.load_qmc_set('coulomb', 3, 16).shape)"
    env = {**os.environ, "PYTHONPATH": str(tmp_path / "pst.zip")}
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=tmp_path, capture_output=True, text=True, check=True).stdout
    assert "pst.zip" in out and out.split()[-3:] == [str(len(available_qmc_sets())), "(16,", "3)"]


def test_load_returns_copies_and_missing_sizes_raise():
    a = load_qmc_set("spiral", 3, 16)
    a[:] = 0
    assert np.abs(load_qmc_set("spiral", 3, 16)).max() > 0
    with pytest.raises(KeyError, match="stored L"):
        load_qmc_set("spiral", 3, 17)
    with pytest.raises(KeyError, match="generate_qmc_set"):
        load_qmc_set("spiral", 7, 16)
    with pytest.raises(KeyError):
        FixedQMC("coulomb").sample(100, 3, like=np.zeros(1))
    with pytest.raises(ValueError):
        FixedQMC("sobol")


@pytest.mark.parametrize("method", ["gaussian_sobol", "gaussian_halton", "equal_area_sobol", "equal_area_halton",
                                    "spiral"])
def test_fixed_cheap_sets_equal_fresh_computation(method):
    for L in [16, 2048]:
        np.testing.assert_allclose(load_qmc_set(method, 3, L), generate_qmc_set(method, 3, L), atol=1e-14)
        np.testing.assert_allclose(FixedQMC(method).points(L, 3), DETERMINISTIC[method]().points(L, 3), atol=1e-14)


def test_energy_sampler_serves_fixed_sets():
    for d, L in [(3, 32), (3, 2048), (10, 1024)]:
        e = _qmc_data._entries()[("coulomb", d, L)]
        assert e["options"] == EnergyQMC().options(d)
        np.testing.assert_array_equal(EnergyQMC().points(L, d), load_qmc_set("coulomb", d, L))
    np.testing.assert_allclose(EnergyQMC(use_fixed=False).points(32, 3), load_qmc_set("coulomb", 3, 32), atol=1e-12)
    assert not np.allclose(EnergyQMC(n_iter=10).points(32, 3), load_qmc_set("coulomb", 3, 32))


def _gen_script():
    for parent in Path(__file__).resolve().parents:
        p = parent / "scripts" / "gen_qmc_sets.py"
        if p.is_file():
            spec = importlib.util.spec_from_file_location("gen_qmc_sets", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    pytest.skip("scripts/gen_qmc_sets.py not found")


@needs_scipy
def test_generator_script_reproduces_stored_sets(capsys):
    gen = _gen_script()
    assert gen.main(["--check", "--max-L", "64"]) == 0
    out = capsys.readouterr().out
    assert "BAD" not in out and out.count("ok ") == len([g for g in gen.grid() if g[2] <= 64])
    assert sorted(gen.grid()) == available_qmc_sets()
    for m, d, L in gen.grid():
        assert _qmc_data._entries()[(m, d, L)]["options"] == gen.options_for(m, d)


@needs_scipy
def test_generator_script_writes_valid_files(tmp_path, monkeypatch):
    gen = _gen_script()
    monkeypatch.setattr(gen, "grid", lambda: [("spiral", 3, 16), ("coulomb", 4, 16), ("gaussian_sobol", 3, 32)])
    assert gen.main(["--out", str(tmp_path)]) == 0
    man = json.loads((tmp_path / "manifest.json").read_text())
    for e in man["sets"]:
        with np.load(tmp_path / e["file"]) as z:
            x = z[e["key"]]
        assert _qmc_data.checksum(x) == e["sha256"]
        np.testing.assert_allclose(x, load_qmc_set(e["method"], e["d"], e["L"]), atol=1e-10)


def test_package_exports():
    for name in ["GaussianQMC", "EqualAreaQMC", "SpiralQMC", "EnergyQMC", "FixedQMC", "SphereOrthogonal", "StiefelQMC",
                 "load_qmc_set", "available_qmc_sets", "generate_qmc_set"]:
        assert hasattr(st, name) and hasattr(st.samplers, name) and name in st.__all__


@pytest.mark.parametrize("d, factor", [(4, 0.8), (8, 0.8), (16, 0.8), (32, 1.0)])
def test_stored_sets_beat_random_directions_in_higher_dimension(d, factor):
    theta, err = load_qmc_set("coulomb", d, 1024), []
    many = SphereIID().sample(40_000, d, rng=9, like=theta)
    for seed in range(12):
        rng = np.random.default_rng(seed)
        X, Y = rng.normal(size=(20, d)) @ rng.normal(size=(d, d)) / d**0.5, rng.normal(size=(20, d)) + 0.3
        ref = sliced_cost(X, Y, theta=many, split_mean=False)
        random = [sliced_cost(X, Y, n_projections=1024, rng=k, split_mean=False) for k in range(4)]
        err.append([(sliced_cost(X, Y, theta=theta, split_mean=False) / ref - 1) ** 2,
                    np.mean((np.array(random) / ref - 1) ** 2)])
    stored, random = np.sqrt(np.mean(err, axis=0))
    assert stored < factor * random


def test_scramble_inside_jit_with_a_fixed_key():
    jax = pytest.importorskip("jax")
    X = jax.random.normal(jax.random.key(0), (10, 3))

    def value(X, key):
        return st.sliced_wasserstein(X, X + 1, sampler=GaussianQMC(scramble=True), n_projections=8, rng=key)

    key = jax.random.key(1)
    np.testing.assert_allclose(jax.jit(lambda X: value(X, key))(X), value(X, key), rtol=1e-5)
    with pytest.raises(ValueError, match="concrete PRNG key"):
        jax.jit(value)(X, key)
