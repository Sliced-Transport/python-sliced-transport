# SPDX-License-Identifier: MIT
"""Checks of the example image_convolution (quick settings)."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("sklearn")

spec = importlib.util.spec_from_file_location("image_convolution_convolution", Path(__file__).with_name("convolution.py"))
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_quick_run(tmp_path):
    res = script.main(["--quick", "--out", str(tmp_path)])
    assert list(tmp_path.glob("*.png"))
    start = res["flow"]["start"]["exact_W2_to_the_patches"]
    for loss in ("linear projections", "convolution, stride", "convolution, dilation"):
        for case in ("equal_steps", "equal_time"):
            row = res["flow"][loss][case]
            assert row["exact_W2_to_the_patches"] == min(row["exact_W2_for_each_rate"].values()) < start
