# SPDX-License-Identifier: MIT
"""Checks of the example partial_matching (quick settings)."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("partial_matching_partial", Path(__file__).with_name("partial.py"))
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_quick_run(tmp_path):
    res = script.main(["--quick", "--out", str(tmp_path)])
    assert (tmp_path / "partial_matching.png").exists() and (tmp_path / "plans.png").exists()
    assert res["largest_weight_ratio_of_noise"] < 0.1 * res["smallest_weight_ratio_of_shape"]
    assert res["move"]["sliced partial OT"]["mean_point_error"] < res["move"]["SW"]["mean_point_error"]
    plans, exact = res["plans"], res["plans"]["exact partial OT (POT)"]
    assert plans["lifted partial OT"]["mean_squared_distance"] >= exact["mean_squared_distance"] - 1e-12
    assert all(plans[name]["mass_on_noise"] < 0.05 for name in ("lifted partial OT", "lifted unbalanced OT"))


def test_partial_plans_match_the_requested_number_of_points():
    X, Y, _ = script.data(30, 0.2, 0)
    for P in (script.exact_partial_plan(X, Y, 20), script.lifted_plans(X, Y, 20, reg_m=0.3)["lifted partial OT"]):
        assert abs(P.sum() * max(len(X), len(Y)) - 20) < 1e-9
        assert script.used(P, 0).sum() == script.used(P, 1).sum() == 20
