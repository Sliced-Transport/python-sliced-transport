# SPDX-License-Identifier: MIT
"""Checks of the example circular_times (quick settings)."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("circular_times_times", Path(__file__).with_name("times.py"))
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_quick_run(tmp_path):
    res = script.main(["--quick", "--out", str(tmp_path)])
    assert list(tmp_path.glob("*.png"))
    move = res["two_hours_later"]
    assert abs(move["circle_mean_move_hours"] - 2) < 0.4 < move["line_mean_move_hours"] - 2
