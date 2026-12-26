# SPDX-License-Identifier: MIT
"""Checks of the example orlicz_tails (quick settings)."""

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("orlicz_tails_orlicz", Path(__file__).with_name("orlicz.py"))
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_quick_run(tmp_path):
    res = script.main(["--quick", "--out", str(tmp_path)])
    assert list(tmp_path.glob("*.png"))
    for rates in res["test"]["rejection_rate"].values():
        assert set(rates) == set(script.COSTS) and all(0 <= rate <= 1 for rate in rates.values())
    own = {pair: values["own cost"] for pair, values in res["own_cost"].items()}
    assert own["1% of the points moved by 8"] > 10 * own["all points moved by 0.8"]


def test_the_huber_test_finds_a_clear_group():
    rng = np.random.default_rng(0)
    p = script.p_values(script.sample(400, 0.0, rng), script.sample(400, 0.15, rng), 39, 32, rng)
    assert p["Huber, delta = 1"] <= 0.05 and set(p) == set(script.COSTS)
