# SPDX-License-Identifier: MIT
"""Checks of the example gaussian_mixtures (quick settings)."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("sklearn")

spec = importlib.util.spec_from_file_location("gaussian_mixtures_mixtures", Path(__file__).with_name("mixtures.py"))
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_quick_run(tmp_path):
    res = script.main(["--quick", "--out", str(tmp_path)])
    assert list(tmp_path.glob("*.png"))
    ratios = [v for kind in res["lifted_cost_over_exact"].values() for v in kind.values()]
    assert min(ratios) > 1 - 1e-6
    assert res["exact_W2_to_target"]["mapped source"] < 0.5 * res["exact_W2_to_target"]["source"]
