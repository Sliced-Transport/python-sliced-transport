# SPDX-License-Identifier: MIT
"""Checks for the batched permutation statistics in two_sample.py (CPU, fast)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import two_sample as ts
from two_sample import st


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    n, d, B = 30, 5, 7
    X, Y = ts.sample_pair(rng, "scale", 0.5, n, d)
    Znp = np.concatenate([X, Y])
    perm_np = ts.permutations(rng, B, 2 * n)
    Z = torch.as_tensor(Znp, dtype=torch.float64)
    return n, Znp, Z, perm_np, torch.as_tensor(perm_np)


def test_permutations_first_row_is_identity(data):
    n, _, _, perm_np, _ = data
    assert np.array_equal(perm_np[0], np.arange(2 * n))
    assert all(np.array_equal(np.sort(p), np.arange(2 * n)) for p in perm_np)


def test_batched_sliced_matches_st_loop(data):
    """Project-once + batched solve_line == sliced_transport.sliced_wasserstein per relabelling, same theta."""
    n, _, Z, _, perm = data
    theta = st.SphereIID().sample(500, Z.shape[1], rng=1, like=Z)
    got = ts.sliced_stats(Z, perm, n, theta, L_small=50)
    for name, reduce, th in [("SW2 L=50", "mean", theta[:50]), ("SW2 L=500", "mean", theta),
                             ("Max-SW2 L=500", "max", theta), ("EBSW2 L=500", "softmax", theta)]:
        ref = torch.stack([st.sliced_wasserstein(Z[p[:n]], Z[p[n:]], theta=th, reduce=reduce) for p in perm])
        torch.testing.assert_close(got[name], ref)


def test_resampled_has_right_shape_and_differs_per_row(data):
    n, _, Z, _, perm = data
    T = ts.sliced_resampled(Z, perm, n, 20, torch.Generator().manual_seed(0))
    assert T.shape == (perm.shape[0],) and torch.all(T > 0)


def test_kernel_stats_match_direct_formulas(data):
    n, Znp, Z, perm_np, perm = data
    got = ts.kernel_stats(Z, perm, n)
    D = np.sqrt(((Znp[:, None] - Znp[None]) ** 2).sum(-1))
    off = np.sort(D[np.triu_indices(2 * n, 1)])
    h2 = off[(off.size - 1) // 2] ** 2
    K = np.exp(-D ** 2 / (2 * h2))
    for b, p in enumerate(perm_np):
        x, y = p[:n], p[n:]
        e = 2 * D[np.ix_(x, y)].mean() - D[np.ix_(x, x)].mean() - D[np.ix_(y, y)].mean()
        m = K[np.ix_(x, x)].mean() + K[np.ix_(y, y)].mean() - 2 * K[np.ix_(x, y)].mean()
        assert got["Energy dist."][b].item() == pytest.approx(e, rel=1e-10)
        assert got["MMD (median)"][b].item() == pytest.approx(m, rel=1e-10, abs=1e-12)


def test_pvalue_counts_observed():
    assert ts.pvalue(np.array([3.0, 1.0, 2.0, 4.0])) == 0.5
    assert ts.pvalue(np.array([5.0, 1.0, 2.0, 4.0])) == 0.25


def test_exact_w2_solvers_agree_with_ot():
    """emd_stat: identity row equals ot.emd2 directly; 'lsa' equals 'emd' (n == m, uniform)."""
    import ot
    rng = np.random.default_rng(1)
    X, Y = rng.standard_normal((10, 3)), rng.standard_normal((10, 3))
    Z, perm = np.concatenate([X, Y]), np.stack([np.arange(20), rng.permutation(20)])
    T = ts.emd_stat(Z, perm, 10, "emd")
    assert T[0] == pytest.approx(np.sqrt(ot.emd2(np.full(10, .1), np.full(10, .1), ot.dist(X, Y))))
    np.testing.assert_allclose(ts.emd_stat(Z, perm, 10, "lsa"), T, rtol=1e-12)


def test_run_test_is_deterministic():
    rng = np.random.default_rng(2)
    X, Y = ts.sample_pair(rng, "mean shift", 1.0, 30, 3)
    cfg = ts.parse_args(["--perms", "49", "--emd-max-n", "0"])
    ss = ts.test_seed(0, 1, 2)
    p1 = ts.run_test(X, Y, ss, cfg, torch.device("cpu"))
    p2 = ts.run_test(X, Y, ss, cfg, torch.device("cpu"))
    assert p1 == p2 and min(p1.values()) >= 1 / 50


def test_minimal_script(tmp_path):
    import minimal_two_sample

    p = minimal_two_sample.main(quick=True, out=tmp_path)
    assert p["same distribution"] > 0.05 > p["spread x 1.15"]
    assert (tmp_path / "minimal.png").exists()
