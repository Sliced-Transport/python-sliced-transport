# SPDX-License-Identifier: MIT
"""Checks of the example learned_slicer (quick settings)."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("ot")
pytest.importorskip("torch")

spec = importlib.util.spec_from_file_location("learned_slicer_script", Path(__file__).with_name("learned_slicer.py"))
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)


def test_quick_run():
    results = example.main(["--quick"])
    exact = results["new pairs"]["exact OT"]
    assert all(r[n]["cost"] >= exact[n]["cost"] for r in results["new pairs"].values() for n in r)
    assert results["one pair"]["exact OT"] <= results["one pair"]["learned network"]
