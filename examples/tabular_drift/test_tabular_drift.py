# SPDX-License-Identifier: MIT
"""Checks of the example tabular_drift (quick settings)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("sklearn")

spec = importlib.util.spec_from_file_location("tabular_drift_script", Path(__file__).with_name("tabular_drift.py"))
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_quick_run(tmp_path):
    res = script.main(["--quick", "--out", str(tmp_path)])
    assert (tmp_path / "tabular_drift.png").exists() and (tmp_path / "results.json").exists()
    rates = {d: {m: r["rate"] for m, r in row.items()} for d, row in res["detection"]["alarm_rates"].items()}
    assert rates["none"][script.OURS] <= 0.15
    assert rates["join, 100%"][script.OURS] >= 0.9 and rates["shift"][script.OURS] >= 0.4
    assert rates["join, 100%"]["SW, Mahalanobis"] >= 0.9
    for method in (script.ALONE, "mean difference"):
        assert rates["join, 100%"][method] == rates["none"][method]
    broken = [w for w in res["monitor"]["weeks"] if w["drift"] == "join, 100%"]
    assert all(w["alarm"] for w in broken)


def test_join_keeps_every_column():
    table, rng = script.load_table(), np.random.default_rng(0)
    batch = table[:60]
    for drift in ("join, 50%", "join, 100%"):
        moved = script.add_drift(batch, drift, table.std(0), rng)
        np.testing.assert_array_equal(np.sort(moved, axis=0), np.sort(batch, axis=0))
        assert not np.array_equal(moved, batch)


def test_scaling_decorrelates_the_reference():
    ref = script.load_table()[:300]
    mean, std, W = script.fit_scaling(ref)
    Z = (ref - mean) / std @ W
    np.testing.assert_allclose(Z.T @ Z / len(Z), np.eye(script.D), atol=1e-8)


def test_mahalanobis_is_the_distance_of_decorrelated_columns():
    table = script.load_table()
    ref, batch = table[:300], table[300:360]
    A = np.linalg.inv(np.cov(ref.T))
    values, vectors = np.linalg.eigh(A)
    root = vectors * np.sqrt(values) @ vectors.T
    theta = np.random.default_rng(0).standard_normal((20, script.D))
    theta /= np.linalg.norm(theta, axis=1, keepdims=True)
    kw = dict(projection=script.st.projections.Mahalanobis(A), theta=theta @ np.linalg.inv(root), p=1)
    np.testing.assert_allclose(script.st.sliced_wasserstein(batch, ref, **kw),
                               script.st.sliced_wasserstein(batch @ root, ref @ root, theta=theta, p=1), rtol=1e-4)


def test_batched_scores_match_single_ones():
    table, slices = script.load_table(), script.make_slices(10)
    ref, batches = table[:300], np.stack([table[300:360], table[360:420]])
    together = script.scores(batches, ref, slices)
    for i, batch in enumerate(batches):
        for method, value in script.scores(batch, ref, slices).items():
            np.testing.assert_allclose(together[method][i], value, err_msg=method)


def test_name_column():
    table = script.load_table()
    ref, batch = table[:300], script.add_drift(table[300:360], "shift", 5 * table[:300].std(0), None)
    assert script.name_column(batch, ref, limit=0.7) == ("texture", False)
