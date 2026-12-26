# SPDX-License-Identifier: MIT
"""Checks of the example cloud_summaries (quick settings)."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("summaries_script", Path(__file__).with_name("summaries.py"))
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_quick_run(tmp_path):
    res = script.main(["--quick", "--out", str(tmp_path)])
    assert (tmp_path / "summaries.png").exists() and (tmp_path / "results.json").exists()
    _, small, large = res["sketches"]
    assert small["inside"] == large["inside"] == 1.0
    assert large["error"] < small["error"] and large["width"] < small["width"]
    assert 0 <= small["excluded"] <= large["excluded"] <= 1
    few, many = res["hospitals"]["relative_error"]
    assert many < few and many < 0.1
