# SPDX-License-Identifier: MIT
"""Fast headless checks of the barycenter example (CPU): ``pytest test_barycenters.py``."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import barycenters as B


@pytest.mark.parametrize("name", ["ring", "square", "heart", "star", "sphere", "torus", "cube"])
def test_shapes_deterministic(name):
    X1, X2 = B.make_shape(name, 200, 3), B.make_shape(name, 200, 3)
    assert X1.shape[0] == 200 and X1.dtype == np.float32
    np.testing.assert_array_equal(X1, X2)
    assert np.abs(X1).max() <= 1.1


def test_bilinear_weights_sum_to_one():
    for gx, gy in [(0, 0), (1, 0), (0.3, 0.7)]:
        w = B.bilinear_weights(gx, gy)
        assert w.min() >= 0 and w.sum() == pytest.approx(1.0)


def test_flow_between_two_copies_is_their_barycenter():
    """Barycenter of a cloud and its translate by v (weights 1/2) is the translate by v/2."""
    X = torch.tensor(B.make_shape("square", 300, 0), dtype=torch.float64)
    v = torch.tensor([0.6, -0.4], dtype=torch.float64)
    Z = B.barycenter_flow([X, X + v], [0.5, 0.5], X.clone(), steps=60, L=64, seed=0)
    assert B.w2_exact(Z.numpy(), (X + v / 2).numpy()) < 0.05


def test_library_barycenter_and_loop_agree():
    """Both minimize the same objective, so they end at the same value."""
    Xs = [torch.tensor(B.make_shape(c, 200, 0), dtype=torch.float64) for c in ("ring", "star")]
    w = [0.3, 0.7]
    theta = B.sample_directions(500, 2, 1, Xs[0])
    loop = B.barycenter_flow(Xs, w, Xs[0], steps=100, L=64, seed=0)
    library = B.sw_barycenter(Xs, w, init=Xs[0], steps=100, L=64, seed=0)
    objective = [float(sum(a * B.sw2_squared(Z, X, theta) for a, X in zip(w, Xs))) for Z in (loop, library)]
    assert objective[1] == pytest.approx(objective[0], rel=0.02)


def test_fair_reduces_the_largest_distance():
    args = B.parse_args(["--n", "200", "--steps", "60", "--L", "32"])
    _, names, (equal, fair) = B.exp_fair(args, torch.device("cpu"))
    assert max(fair[c] for c in names) < max(equal[c] for c in names)


def test_1d_barycenter_is_the_quantile_average():
    args = B.parse_args(["--quick", "--device", "cpu"])
    res = B.exp_1d(args, torch.device("cpu"))
    assert res["flow_vs_quantile_W2"] < 1e-8
    for c in res["checks"]:
        assert c["mean"] == pytest.approx(c["mean (closed form)"], abs=0.05)
        assert c["std"] == pytest.approx(c["std (closed form)"], abs=0.05)


def test_tiny_end_to_end(tmp_path):
    B.main(["--device", "cpu", "--n", "150", "--n3d", "200", "--grid", "3", "--n-path", "3", "--steps", "20",
            "--L", "16", "--n1d", "500", "--n-flow1d", "100", "--out", str(tmp_path)])
    for name in ("shape_barycenters.png", "interpolation_heart_star.png", "clouds_3d.png", "barycenters_1d.png",
                 "flow_loss.png", "fair_barycenter.png", "results.md", "results.json"):
        assert (tmp_path / name).is_file(), name
