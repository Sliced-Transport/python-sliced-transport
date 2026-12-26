# SPDX-License-Identifier: MIT
"""Checks of the example points_with_normals (quick settings)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

spec = importlib.util.spec_from_file_location("points_with_normals_normals", Path(__file__).with_name("normals.py"))
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


V = np.array([[x, y, z] for x in (-1.0, 1) for y in (-1.0, 1) for z in (-1.0, 1)])
F = np.array([[0, 1, 3], [0, 3, 2], [4, 7, 5], [4, 6, 7], [0, 5, 1], [0, 4, 5], [2, 3, 7], [2, 7, 6], [0, 2, 6],
              [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def test_samples_lie_on_the_surface_with_outward_normals():
    Z = script.sample_with_normals(V, F, 2000, np.random.default_rng(0))
    np.testing.assert_allclose(np.linalg.norm(Z[:, 3:], axis=1), 1)
    np.testing.assert_allclose(np.abs(Z[:, :3]).max(1), 1)
    assert ((Z[:, :3] * Z[:, 3:]).sum(1) > 0).all()


def test_quick_run(monkeypatch, tmp_path):
    monkeypatch.setattr(script, "load_mesh", lambda name, folder: (0.1 * V, F))
    results = script.main(["--quick", "--out", str(tmp_path)])
    assert len(list(tmp_path.glob("*.png"))) == 2 and len(results) == 6
    for L in (10, 100):
        last = {name: results[f"L = {L}, {name}"][-1] for name in script.METHODS}
        assert last["hybrid projections"] < last["SW of the positions only"] < results[f"L = {L}, hybrid projections"][0]
