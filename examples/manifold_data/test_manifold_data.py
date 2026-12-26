# SPDX-License-Identifier: MIT
"""Checks of the example manifold_data (quick settings)."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("torch")

spec = importlib.util.spec_from_file_location("manifold_data_manifolds", Path(__file__).with_name("manifolds.py"))
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_quick_run(tmp_path):
    res = script.main(["--quick", "--out", str(tmp_path)])
    assert list(tmp_path.glob("*.png"))
    assert res["poincare_flow"]["exact_W2_end"] < res["poincare_flow"]["exact_W2_start"]
    assert res["poincare_flow"]["held_out_W2_end"] < res["poincare_flow"]["held_out_W2_start"]
    assert "Euclidean" in res["sessions"]["sliced_distance"]
    assert min(res["sessions"]["lifted_cost_over_exact"].values()) >= 1 - 1e-9
