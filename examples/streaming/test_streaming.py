# SPDX-License-Identifier: MIT
"""Checks of the example streaming (quick settings)."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("streaming_streaming", Path(__file__).with_name("streaming.py"))
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_quick_run(tmp_path):
    res = script.main(["--quick", "--out", str(tmp_path)])
    assert list(tmp_path.glob("*.png"))
    error = {k: v["relative_error"] for k, v in res["accuracy"].items()}
    assert error["KLL(100)"] < error["KLL(25)"]
    assert res["monitor"]["detected"] > res["monitor"]["false_alarms"] + 0.2
    plan = res["plan"]
    assert plan["map_error"]["streams"] < plan["map_error"]["last batches"]
    exact = plan["upper_blob"]["all points"]
    assert abs(plan["upper_blob"]["streams"] - exact) < abs(plan["upper_blob"]["last batches"] - exact)
