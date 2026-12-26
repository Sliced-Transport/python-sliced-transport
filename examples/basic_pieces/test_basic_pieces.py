# SPDX-License-Identifier: MIT
"""Runs the example basic_pieces."""

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
spec = importlib.util.spec_from_file_location("basic_pieces_script", Path(__file__).with_name("pieces.py"))
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_run(tmp_path):
    res = script.main(tmp_path)
    assert (tmp_path / "pieces.png").exists()
    plain, largest, _, trimmed, partial = res.values()
    assert largest > plain > trimmed and partial < plain
