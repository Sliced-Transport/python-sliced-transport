# SPDX-License-Identifier: MIT
"""Runs the example basic_plan."""

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
spec = importlib.util.spec_from_file_location("basic_plan_script", Path(__file__).with_name("plan.py"))
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_run(tmp_path):
    res = script.main(tmp_path)
    assert (tmp_path / "plan.png").exists()
    assert res["pairs"] == 40 and res["total mass"] == 1
