# SPDX-License-Identifier: MIT
"""Checks of the example batch_effect (quick settings)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ot")
pytest.importorskip("sklearn")

spec = importlib.util.spec_from_file_location("batch_effect_script", Path(__file__).with_name("batch_effect.py"))
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_quick_run(tmp_path):
    res = script.main(["--quick", "--out", str(tmp_path)])
    assert (tmp_path / "batch_effect.png").exists() and (tmp_path / "results.json").exists()
    for table in res["features"]["4"].values():
        for name in ("quantiles per feature", "linear OT map", "IDT"):
            assert table[name]["error"] < 0.6 * table["no correction"]["error"]
        assert table["true values"]["error"] == 0


def test_linear_map_undoes_a_linear_distortion_of_the_same_rows():
    X = script.make_batches(4, 0.0, seed=0)[0]
    D = script.distortion(4, 0.0, np.random.default_rng(1))(X)
    np.testing.assert_allclose(script.linear_map(D, X, D), X, atol=1e-3)


def test_quantile_map_undoes_a_change_of_one_feature():
    x = np.random.default_rng(0).standard_normal((500, 1))
    np.testing.assert_allclose(script.quantile_map(2 * x + 1, x, 2 * x[:50] + 1)[:, 0], x[:50, 0], atol=0.5)


def test_batches_are_disjoint_and_repeatable():
    a, b = script.make_batches(4, 0.5, seed=3), script.make_batches(4, 0.5, seed=3)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert len(a[0]) + len(a[2]) + len(a[3]) == 569
