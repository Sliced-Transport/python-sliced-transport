# SPDX-License-Identifier: MIT
"""The script that compares the examples with the numbers of the documentation."""

import importlib.util
import json
import math
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "reproduce.py"
if not PATH.exists():
    pytest.skip("needs a checkout of the repository", allow_module_level=True)
spec = importlib.util.spec_from_file_location("reproduce", PATH)
reproduce = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reproduce)


def test_numbers_leave_out_times_and_text():
    result = {"seconds": 3.0, "error": [0.5, {"L=10": 2, "ms per step": 7}], "name": "a", "ok": True, "gap": math.nan,
              "runtime_s": 1.0, "atoms_per_slice": 4, "milliseconds": {"32": 9.1}, "milliseconds_per_step": 5, "plan (seconds)": 2}
    assert reproduce.numbers(result) == {"/error/0": 0.5, "/error/1/L=10": 2.0, "/atoms_per_slice": 4.0}


def test_nested_is_the_inverse_of_numbers():
    flat = {"/a/0": 1.0, "/a/1/b": 2.0, "/cost / exact/x": 3.0, "/seconds": 4.0}
    assert reproduce.numbers(json.loads(json.dumps(reproduce.nested(flat))), times=True) == flat


def test_printed_numbers():
    text = "d = 2: error 1.5e-03 and -4\nit took 3.2 s\n{'W2': 5.059}"
    assert list(reproduce.printed(text).values()) == [2.0, 1.5e-3, -4.0, 5.059]


def test_compare():
    expected = {"/a": 1.0, "/b": 200.0, "/c": 1e-6}
    assert reproduce.compare(expected, {"/a": 1.001, "/b": 200.0, "/c": 3e-6}, 0.01)[:2] == (3, 3)
    same, total, gap, place = reproduce.compare(expected, {"/a": 1.0, "/b": 100.0, "/c": 1e-6}, 0.01)
    assert (same, total, gap, place) == (2, 3, 0.5, "/b")
    assert reproduce.compare(expected, {"/a": 1.0}, 0.01)[2] == math.inf


def test_every_script_has_expected_numbers():
    expected = json.loads(reproduce.EXPECTED.read_text(encoding="utf-8"))["scripts"]
    assert set(reproduce.scripts()) == set(expected)
    assert all(reproduce.numbers(r["numbers"], times=True) for r in expected.values())


def test_only_new_result_files_count(tmp_path):
    (tmp_path / "first.json").write_text('{"a": 1.5}')
    before = set(reproduce.written(tmp_path).items())
    (tmp_path / "second.json").write_text('{"b": 2.5, "seconds": 3}')
    assert reproduce.collect(tmp_path, "7", before) == {"/second.json/b": 2.5}
    assert reproduce.collect(tmp_path, "7", set(reproduce.written(tmp_path).items())) == {"/0/0": 7.0}
    assert reproduce.collect(tmp_path, "7") == {"/first.json/a": 1.5, "/second.json/b": 2.5}


def test_scripts_that_need_a_gpu():
    assert reproduce.needs_gpu("examples/sw_generative/sw_generative.py")
    assert reproduce.needs_gpu("benchmarks/summary_tables.py:speed")
    assert reproduce.needs_gpu("benchmarks/bench_memory.py")
    assert not reproduce.needs_gpu("benchmarks/guide_numbers.py:line")
    assert not reproduce.needs_gpu("examples/basic_line/line.py")


def test_order_of_times():
    times = reproduce.printed_times("PST 2.0 ms, POT 6.0 ms\nno time here\nPST 1.5 ms, POT 3.0 ms")
    assert times == {"/0/0": 2.0, "/0/1": 6.0, "/1/0": 1.5, "/1/1": 3.0}
    table = "\n".join("16.1 ms (440 MB) & 99.3 ms (1440 MB)" for _ in range(4))
    assert reproduce.ratios("benchmarks/summary_tables.py:speed", reproduce.printed_times(table)) == [99.3 / 16.1] * 4
    expected = json.loads(reproduce.EXPECTED.read_text(encoding="utf-8"))["scripts"]
    for name, pairs in reproduce.FASTER.items():
        assert len(expected[name]["times faster"]) == len(pairs)
        assert min(expected[name]["times faster"]) > 1


def test_a_small_example_gives_the_same_numbers(capsys):
    pytest.importorskip("matplotlib")
    reproduce.main(["basic_line"])
    assert "All numbers agree within 1% in 1 of 1 scripts." in capsys.readouterr().out
