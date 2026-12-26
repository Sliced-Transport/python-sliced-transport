# SPDX-License-Identifier: MIT
"""Tests for the color transfer example helpers (CPU, small data, seconds)."""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import color_transfer as ct

import sliced_transport as st


def _clouds(n=300, m=300, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, 3, generator=g), 0.5 * torch.rand(m, 3, generator=g) + 0.3


def test_barycentric_of_permutation_plan_is_the_matching():
    u = torch.tensor([[3.0, 1.0, 2.0]])
    v = torch.tensor([[10.0, 30.0, 20.0]])
    plan = st.solve_line(u, v, return_plan=True).plan
    t = ct.barycentric_rows(plan.i, plan.j, plan.w, v, 3)
    assert torch.allclose(t, torch.tensor([[30.0, 10.0, 20.0]]))


@pytest.mark.parametrize("m", [300, 200])
def test_chunked_plan_equals_single_call(m):
    X, Y = (Z.double() for Z in _clouds(m=m))
    full = ct.transfer_plan(X, Y, n_projections=40, chunk=40, seed=1)
    chunked = ct.transfer_plan(X, Y, n_projections=40, chunk=10, seed=1)
    assert torch.allclose(full, chunked, atol=1e-5)
    theta = st.SphereIID().sample(40, 3, rng=1, like=X)
    P = st.sliced_plan(X, Y, theta=theta, output="dense")
    ref = (P @ Y) / P.sum(1, keepdim=True)
    assert torch.allclose(full, ref, atol=1e-5)


@pytest.mark.parametrize("m", [300, 250])
def test_sliced_methods_reduce_sliced_distance(m):
    X, Y = _clouds(m=m)
    theta = st.SphereIID().sample(200, 3, rng=5, like=X)
    before = ct.sliced_w2(X, Y, theta)
    after_iter = ct.sliced_w2(ct.transfer_iterative(X, Y, 30, seed=0), Y, theta)
    after_map = ct.sliced_w2(ct.transfer_map(X, Y, 30, 200, seed=0), Y, theta)
    after_grad = ct.sliced_w2(ct.transfer_gradient(X, Y, 40, 16, 1.0, seed=0), Y, theta)
    assert after_iter < 0.15 * before
    assert after_map < 0.25 * before
    assert after_grad < 0.15 * before


def test_sliced_w2_chunking_matches_st():
    X, Y = _clouds()
    theta = st.SphereIID().sample(250, 3, rng=3, like=X)
    ref = float(st.sliced_wasserstein(X, Y, theta=theta))
    assert ct.sliced_w2(X, Y, theta, chunk=60) == pytest.approx(ref, rel=1e-5)


def test_guided_filter_preserves_constant_displacement():
    rng = np.random.default_rng(0)
    src = rng.random((20, 30, 3)).astype(np.float32)
    out = ct.smooth_displacement(src, src + np.float32(0.1), radius=2, eps=1e-3)
    assert np.allclose(out, src + 0.1, atol=1e-5)


def test_minimal_script(tmp_path):
    import minimal_color_transfer

    before, after = minimal_color_transfer.main(quick=True, out=tmp_path)
    assert after < 0.2 * before
    assert (tmp_path / "minimal.png").exists()
