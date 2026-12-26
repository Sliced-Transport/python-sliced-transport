# SPDX-License-Identifier: MIT
"""Runs the example basic_many_clouds."""

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
spec = importlib.util.spec_from_file_location("basic_many_clouds_script", Path(__file__).with_name("many_clouds.py"))
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_run(tmp_path):
    res = script.main(tmp_path)
    assert (tmp_path / "clouds.png").exists()
    within, between = res.values()
    assert within < between
