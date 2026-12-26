# SPDX-License-Identifier: MIT
"""Checks of the example uniform_embeddings (quick settings)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ot")
pytest.importorskip("sklearn")

spec = importlib.util.spec_from_file_location("uniform_embeddings_script", Path(__file__).with_name("uniform_embeddings.py"))
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_quick_run(tmp_path):
    res = script.main(["--quick", "--device", "cpu", "--out", str(tmp_path)])
    assert (tmp_path / "uniform_embeddings.png").exists() and (tmp_path / "results.json").exists()
    collapsed = res["terms"][script.NONE]["weights"]["0"]
    assert collapsed["uniform"][0] > 1.5
    for name in script.TERMS:
        term = res["terms"][name]
        best = term["weights"][term["best"]]
        assert best["knn"][0] > collapsed["knn"][0] + 0.1
        assert best["uniform"][0] < 0.8 * collapsed["uniform"][0]


@pytest.mark.parametrize("name", script.TERMS)
def test_terms_are_smaller_on_a_uniform_sample_and_accept_a_batch(name):
    torch.manual_seed(0)
    spread = script.uniform_like(torch.zeros(300, 3))
    cap = torch.nn.functional.normalize(spread + torch.tensor([0.0, 0.0, 1.5]), dim=-1)
    values = script.TERMS[name][0](torch.stack([spread, cap]), 64)
    assert values.shape == (2,) and values[0] < values[1]


def test_stacked_networks_train_as_one_network():
    X = torch.tensor(script.load_data()[0])
    pair, _ = script.train(script.gaussian_kernel, (1.0, 0.25), (3, 4), X, 5, 32, 8)
    alone, _ = script.train(script.gaussian_kernel, (0.25,), (4,), X, 5, 32, 8)
    for p, q in zip(pair, alone):
        np.testing.assert_allclose(p[1].detach().numpy(), q[0].detach().numpy(), atol=1e-4)


def test_distance_to_uniform():
    assert script.distance_to_uniform(script.spread_points(200)) == pytest.approx(0, abs=1e-6)
    pole = np.tile([0.0, 0.0, 1.0], (2000, 1))
    assert script.distance_to_uniform(pole) == pytest.approx(np.sqrt(np.pi ** 2 / 2 - 2), abs=1e-3)
