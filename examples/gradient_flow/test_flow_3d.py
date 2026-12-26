# SPDX-License-Identifier: MIT
"""Fast checks of the gradient-flow example (CPU only): ``pytest test_flow_3d.py``."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flow_3d as F


@pytest.mark.parametrize("name", list(F.SCENARIOS))
def test_clouds_deterministic(name):
    X1, Y1 = F.make_clouds(name, 300, seed=3)
    X2, Y2 = F.make_clouds(name, 300, seed=3)
    assert X1.shape == Y1.shape == (300, 3) and X1.dtype == np.float32
    np.testing.assert_array_equal(X1, X2)
    np.testing.assert_array_equal(Y1, Y2)


def test_st_mean_matches_a_direct_formula_and_pot():
    """Same generator -> same directions: st-mean is the mean of the squared sorted differences; POT agrees in law."""
    X0, Y = F.make_clouds("sphere2torus", 400, seed=0)
    X, Yt = torch.tensor(X0, dtype=torch.float64), torch.tensor(Y, dtype=torch.float64)
    a = F.LOSSES["st-mean"](X, Yt, 50, torch.Generator().manual_seed(1))
    theta = torch.randn(50, 3, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    theta /= theta.norm(dim=1, keepdim=True)
    b = ((torch.sort(theta @ X.T).values - torch.sort(theta @ Yt.T).values) ** 2).mean()
    assert torch.allclose(a, b, rtol=1e-12)
    theta = torch.randn(3, 2000, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    theta /= theta.norm(dim=0, keepdim=True)
    pot = F.ot.sliced_wasserstein_distance(X, Yt, projections=theta) ** 2
    mine = F.sliced_transport.sliced_cost(X, Yt, theta=theta.T)
    assert torch.allclose(pot, mine, rtol=1e-6)


def test_min_reducer_picks_smallest_slice():
    c = torch.tensor([3.0, 1.0, 2.0], requires_grad=True)
    r = F.sliced_transport.Min()
    assert float(r(c)) == 1.0
    assert torch.equal(r.weights(c), torch.tensor([0.0, 1.0, 0.0]))


def test_eval_schedule():
    s = F.eval_schedule(150, 12)
    assert 1 in s and 150 in s and max(s) == 150 and len(s) <= 12


def test_w2_tracker_floor_and_zero():
    _, Y = F.make_clouds("sphere2torus", 600, seed=0)
    tr = F.W2Tracker(Y, 200, seed=0)
    assert tr.floor > 0
    X = np.empty_like(Y)
    X[tr.idx_x] = tr.Ys
    assert tr(X) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("method", ["st-mean", "st-mean-step3", "st-max", "st-energy", "pot"])
def test_short_flow_decreases_w2(method):
    args = F.parse_args(["--device", "cpu", "--n", "500", "--iters", "15", "--n-evals", "3", "--w2-sub", "200"])
    X0, Y = F.make_clouds("sphere2torus", args.n, args.seed)
    tr = F.W2Tracker(Y, args.w2_sub, args.seed)
    hist, _ = F.run_flow_torch(method, X0, Y, 50, args, tr, set())
    assert hist["w2"][-1] < 0.7 * hist["w2"][0]
    assert hist["iter"][-1] == 15


def test_minimal_script(tmp_path):
    import minimal_flow

    distance = minimal_flow.main(quick=True, out=tmp_path)
    assert distance[30] < 0.5 * distance[0]
    assert (tmp_path / "minimal.png").exists()
