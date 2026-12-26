# SPDX-License-Identifier: MIT
"""Checks of the example matching_2d (quick settings)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("torch")


def load(name):
    spec = importlib.util.spec_from_file_location(f"matching_2d_{name}", Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


script, minimal, plans, pp = load("matching"), load("minimal_plans"), load("plans"), load("plot_plans")


def test_quick_run(tmp_path):
    res = script.main(["--quick", "--out", str(tmp_path)])
    assert (tmp_path / "matching.png").exists()
    assert min(res["cost_over_exact"].values()) > 1 - 1e-6
    for row in res["cheapest_slice_random_or_descent"]:
        assert row["slices"] == row["n_projections"] + 21 * row["n_steps"]
        assert row["descent"] > 1 - 1e-6 and row["random"] > 1 - 1e-6
    assert res["cost_over_exact"]["sparse SROT, eps = 0.005"] < res["cost_over_exact"]["all projections"]


def test_minimal_script(tmp_path):
    cost = minimal.main(quick=True, out=tmp_path)
    assert cost["exact plan"] < cost["cheapest projection (Min-SWGG)"] < cost["average of the projections"]
    assert (tmp_path / "minimal.png").exists()


def test_pictures_of_plans(tmp_path):
    res = plans.main(["--quick", "--out", str(tmp_path)])
    for name in ("anatomy", "srot_sinkhorn", "sphere"):
        assert (tmp_path / f"{name}.png").exists()
    assert res["anatomy"]["exact plan"] <= min(res["anatomy"]["slices"])
    assert res["anatomy"]["average of the three projections"] == pytest.approx(np.mean(res["anatomy"]["slices"]))
    assert res["sphere"]["exact plan"] <= res["sphere"]["one projection"]


@pytest.mark.parametrize("form", ["dense", "coo", "tuple"])
def test_draw_plan_keeps_the_marginals(form):
    X, Y, a, b = plans.few_points(0)
    plan = plans.st.sliced_plan(X, Y, a, b, n_projections=20, rng=0)
    plan = {"dense": plan.to_dense(), "coo": plan, "tuple": (plan.i, plan.j, plan.w)}[form]
    fig, ax = plans.plt.subplots()
    drawn = pp.draw_plan(ax, X, Y, plan, a, b, min_mass=0.0)
    np.testing.assert_allclose(np.bincount(drawn.i, drawn.w, minlength=len(X)), a, atol=1e-12)
    np.testing.assert_allclose(np.bincount(drawn.j, drawn.w, minlength=len(Y)), b, atol=1e-12)
    assert len(set(zip(drawn.i, drawn.j))) == len(drawn.i)
    some = pp.draw_plan(ax, X, Y, plan, min_mass=0.2)
    assert some.w.sum() + some.dropped_mass == pytest.approx(1.0)
    plans.plt.close(fig)


def test_draw_projection_draws_the_plan_of_the_slice():
    X, Y, a, b = plans.few_points(0)
    theta = np.array([[0.6, 0.8]])
    plan = plans.st.solve_line(theta @ X.T, theta @ Y.T, a, b, return_plan=True).plan
    fig, ax = plans.plt.subplots()
    drawn = pp.draw_projection(ax, X, Y, theta[0], pp.select_slice(plan, 0), a, b)
    np.testing.assert_allclose(pp.plan_dense((drawn.i, drawn.j, drawn.w), len(X), len(Y)), plan.to_dense()[0], atol=1e-15)
    plans.plt.close(fig)


def test_plan_stats():
    P = np.full((2, 2), 0.25)
    stats = pp.plan_stats(P, np.array([[0.0, 1.0], [1.0, 0.0]]), P)
    assert stats["cost"] == 0.5 and stats["support99"] == 4 and stats["l1_to_exact"] == 0
