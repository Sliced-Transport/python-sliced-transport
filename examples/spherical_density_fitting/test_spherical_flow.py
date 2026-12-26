# SPDX-License-Identifier: MIT
"""Fast headless checks of the spherical flow example (CPU): ``pytest test_spherical_flow.py``."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spherical_flow as S


def test_vmf_mean_resultant_length():
    """E<x, mu> = coth(kappa) - 1/kappa for the vMF on S^2."""
    rng = np.random.default_rng(0)
    mu = np.array([0.0, 0.6, 0.8])
    for kappa in (2.0, 20.0):
        X = S.sample_vmf(mu, kappa, 20000, rng)
        np.testing.assert_allclose(np.linalg.norm(X, axis=1), 1.0, atol=1e-12)
        assert (X @ mu).mean() == pytest.approx(1 / np.tanh(kappa) - 1 / kappa, abs=0.01)


def test_earth_like_deterministic_on_sphere():
    A = S.earth_like(500, np.random.default_rng(1))
    B = S.earth_like(500, np.random.default_rng(1))
    np.testing.assert_array_equal(A, B)
    np.testing.assert_allclose(np.linalg.norm(A, axis=1), 1.0, atol=1e-12)


def test_riemannian_step_stays_on_sphere_and_caps_angle():
    Z = torch.tensor(S.uniform_sphere(50, np.random.default_rng(0)))
    g = torch.randn(50, 3, dtype=torch.float64) * 100
    Z1 = S.riemannian_step(Z, g, 1.0, 0.1)
    np.testing.assert_allclose(Z1.norm(dim=1).numpy(), 1.0, atol=1e-12)
    ang = torch.arccos((Z * Z1).sum(1).clamp(-1, 1))
    assert float(ang.max()) <= 0.1 + 1e-9


@pytest.mark.parametrize("name", S.SAMPLERS)
def test_samplers_give_frames(name):
    th = S.make_sampler(name).sample(32, 3, rng=torch.Generator().manual_seed(0),
                                     like=torch.zeros(1, dtype=torch.float64))
    assert th.shape == (32, 3, 2)
    gram = th.transpose(1, 2) @ th
    np.testing.assert_allclose(gram.numpy(), np.broadcast_to(np.eye(2), (32, 2, 2)), atol=1e-10)


def test_geodesic_w2_zero_on_identical():
    X = S.uniform_sphere(60, np.random.default_rng(2))
    assert S.geodesic_w2(X, X) == pytest.approx(0.0, abs=1e-6)


def test_tiny_flow_decreases_w2(tmp_path):
    out = S.main(["--device", "cpu", "--n", "200", "--steps", "40", "--n-evals", "3", "--L-eval", "64",
                  "--spread-reps", "3", "--samplers", "iid", "coulomb-rot", "--out", str(tmp_path)])
    for name, hist in out["histories"].items():
        assert hist[-1]["W2_fit"] < 0.6 * hist[0]["W2_fit"], name
    for f in ("sphere_3d.png", "mollweide.png", "curves.png", "results.md", "results.json"):
        assert (tmp_path / f).is_file(), f
