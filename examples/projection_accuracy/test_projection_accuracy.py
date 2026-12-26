# SPDX-License-Identifier: MIT
"""Checks of the example projection_accuracy (quick settings)."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("projection_accuracy_accuracy", Path(__file__).with_name("accuracy.py"))
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_quick_run(tmp_path):
    res = script.main(["--quick", "--out", str(tmp_path)])
    assert list(tmp_path.glob("*.png"))
    assert (tmp_path / "projection_accuracy.png").exists()
    for row in res["independent_or_orthogonal"]:
        used = row["orthogonal"]["mean_slices_used"]
        assert used >= 10 * row["d"]
