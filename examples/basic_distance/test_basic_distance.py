# SPDX-License-Identifier: MIT
"""Runs the example basic_distance."""

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
spec = importlib.util.spec_from_file_location("basic_distance_script", Path(__file__).with_name("distance.py"))
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_run(tmp_path):
    res = script.main(tmp_path)
    assert (tmp_path / "distance.png").exists()
    assert 2 < res["SW"] < 3 and res["directions"][0] > res["directions"][2]
