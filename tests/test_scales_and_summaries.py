# SPDX-License-Identifier: MIT
"""Streams, sketches, partial and unbalanced OT for unusual scales, masses and orders of the points."""

import warnings

import numpy as np
import pytest

import sliced_transport as st
from sliced_transport.solvers.kmeans import line_clusters


@pytest.mark.parametrize("mass, scale", [(1e-14, 1.0), (1.0, 1e-8)])
def test_unbalanced_with_a_tiny_mass_or_tiny_points(mass, scale):
    u, v = np.array([[0.0], [1.0], [3.0]]), np.array([[0.5], [1.0], [9.0]])
    a = np.full(3, 1 / 3)
    for f in (st.sliced_unbalanced_ot, st.unbalanced_sliced_ot):
        one = f(u, v, a, a, reg_m=1.0, rng=0, rtol=1e-6)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            value = f(scale * u, scale * v, mass * a, mass * a, reg_m=scale**2, rng=0, rtol=1e-6)
        np.testing.assert_allclose(value / (mass * scale**2), one, rtol=1e-5)


@pytest.mark.filterwarnings("ignore:unbalanced OT stopped")
def test_unbalanced_is_at_most_the_balanced_cost():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    Y = X + 1e-6 * rng.normal(size=X.shape)
    options = dict(rng=0, n_projections=10)
    balanced = st.sliced_cost(X, Y, split_mean=False, **options)
    assert st.sliced_unbalanced_ot(X, Y, reg_m=0.1, **options) <= balanced * (1 + 1e-6)


@pytest.mark.parametrize("rule", [st.LinearQuantile(), st.SplineQuantile()], ids=repr)
def test_estimators_do_not_depend_on_the_order_of_the_rows(rule):
    X, a, rows = np.array([[0.0], [0.0], [1.0]]), np.array([0.1, 0.6, 0.3]), [1, 0, 2]
    np.testing.assert_allclose(st.sliced_wasserstein(X, X[rows], a, a[rows], quantile=rule, rng=0), 0, atol=1e-7)


def test_twins_round_independently_and_streams_own_their_arrays():
    X = np.random.default_rng(0).normal(size=(3000, 2))
    theta = np.array([[1.0, 0.0], [0.6, 0.8]])
    mu = st.SlicedStream(2, st.KLL(20), theta=theta, rng=0)
    nu = mu.twin()
    theta[:] = 0
    np.testing.assert_array_equal(mu.theta, [[1.0, 0.0], [0.6, 0.8]])
    atoms = mu.update(X).distribution()[0]
    assert np.abs(np.sort(atoms) - np.sort(nu.update(X).distribution()[0])).max() > 0
    for stream in (mu, st.SlicedStream(2, st.StoreAll(), theta=mu.theta).update(X)):
        before = stream.distribution()[0].copy()
        stream.distribution()[0][:] = 7
        np.testing.assert_array_equal(stream.distribution()[0], before)


def test_cdf_points_without_mass_do_not_change_the_estimate():
    rng = np.random.default_rng(0)
    X, Y, a = rng.normal(size=(20, 2)), rng.normal(size=(15, 2)), rng.random(20)
    far, zero = np.r_[X, [[1e4, 0.0]]], np.r_[a, 0.0]
    for p in (1, 2):
        value = st.cdf_sliced_wasserstein(X, Y, a, p=p, rng=0)
        np.testing.assert_allclose(st.cdf_sliced_wasserstein(far, Y, zero, p=p, rng=0), value, rtol=1e-9)


def test_cdf_stream_of_weighted_batches_is_the_stream_of_the_whole_cloud():
    rng = np.random.default_rng(1)
    X, Y, a = rng.normal(size=(20, 2)), rng.normal(size=(15, 2)), rng.random(20)
    whole = st.CDFStream(2, 8.0, rng=0)
    parts = whole.twin().update(X[:4], a[:4]).update(X[4:], a[4:])
    whole.update(X, a)
    np.testing.assert_allclose(parts.mass, a.sum())
    np.testing.assert_allclose(st.cdf_sliced_wasserstein(parts, Y), st.cdf_sliced_wasserstein(whole, Y), rtol=1e-8)


def test_spline_reproduces_a_parabola_between_uneven_levels():
    w = np.random.default_rng(0).dirichlet(np.ones(9))
    knots = np.cumsum(w) - w / 2
    t = (np.arange(200) + 0.5) / 200
    atoms = st.SplineQuantile(200).distribution(knots[None] ** 2, w[None])[0][0]
    inner = (t > knots[1]) & (t < knots[-2])
    np.testing.assert_allclose(atoms[inner], t[inner] ** 2, rtol=1e-8)


def test_partial_scales_with_the_points():
    rng = np.random.default_rng(0)
    u, v = rng.normal(size=9), rng.normal(size=7)
    small, large = (st.PartialLineSolver(5).solve(s * u, s * v).cost for s in (1.0, 1e9))
    np.testing.assert_allclose(large, 1e18 * small, rtol=1e-9)


def test_unbalanced_relative_accuracy_for_small_costs():
    rng = np.random.default_rng(0)
    u, v = rng.normal(size=12), rng.normal(size=9) + 1
    one = st.UnbalancedLineSolver(1.0).solve(u, v).cost
    np.testing.assert_allclose(st.UnbalancedLineSolver(1e-8).solve(1e-4 * u, 1e-4 * v).cost, 1e-8 * one, rtol=3e-5)


def test_price_of_a_point_that_is_removed():
    solver = st.UnbalancedLineSolver(2.0)
    plan = st.Plan1D(np.array([0]), np.array([0]), np.array([0.5]), 2, 1)
    np.testing.assert_allclose(solver.mass_price(plan, np.array([0.5, 0.25]), np.array([0.5])), 2 * 0.25)


def test_unbalanced_warning_and_tolerance_reach_every_function():
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(15, 2)), rng.normal(size=(12, 2)) + 1
    with pytest.warns(UserWarning, match="of the mass is left"):
        st.unbalanced_sliced_ot(X, Y + 5, 1e3 * np.ones(15), 1e3 * np.ones(12), reg_m=1.0, rng=0, return_weights=True)
    options = dict(reg_m=0.5, n_projections=5, rng=0, rtol=1e-8)
    A = st.unbalanced_sliced_ot(X, Y, return_weights=True, **options)[1]
    plan = st.lifted_unbalanced_ot(X, Y, reweight="once", **options)[1]
    np.testing.assert_allclose(plan.to_dense().sum(1), A, rtol=1e-9)


def test_gromov_search_does_not_depend_on_the_scale():
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(30, 3)), rng.normal(size=(20, 2)) * [1, 3] + 1
    one = st.sliced_gromov_wasserstein(X, Y, rng=0, n_projections=20)
    for s in (1e-6, 1e6):
        np.testing.assert_allclose(st.sliced_gromov_wasserstein(s * X, s * Y, rng=0, n_projections=20), s**2 * one)


def test_sketch_clusters_far_from_the_origin():
    x = np.sort(np.random.default_rng(0).normal(size=(2, 40)), axis=1)
    w = np.full((2, 40), 1 / 40)
    np.testing.assert_array_equal(line_clusters(x + 2.0**30, w, 5), line_clusters(x, w, 5))


def test_partial_refuses_an_infinite_penalty():
    with pytest.raises(ValueError, match="positive and finite"):
        st.PartialLineSolver(penalty=np.inf)


def test_no_warning_for_clouds_of_unequal_masses():
    X = np.random.default_rng(0).normal(size=(20, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        A = st.unbalanced_sliced_ot(X, X, np.full(20, 5e3), reg_m=1e6, rng=0, return_weights=True)[1]
    np.testing.assert_allclose(A.sum(), 1e5 ** 0.5, rtol=1e-3)


def test_large_reservoirs_are_merged_in_proportion():
    share = []
    for seed in range(20):
        one, other = (st.Reservoir(200).start(1, rng=np.random.default_rng([seed, i])) for i in range(2))
        for summary, value, count in ((one, 0.0, 3 * 10 ** 9), (other, 1.0, 10 ** 9)):
            summary.update(np.full((1, 200), value))
            summary.n = count
        one.merge(other)
        assert one.n == 4 * 10 ** 9 and one.points.shape == (1, 200)
        share.append(one.points.mean())
    np.testing.assert_allclose(np.mean(share), 0.25, atol=0.03)


@pytest.mark.parametrize("seed", range(5))
def test_sketch_upper_bound_is_tight_and_valid(seed):
    rng = np.random.default_rng(seed)
    X, Y = rng.normal(size=(60, 1)), rng.normal(size=(50, 1)) * rng.uniform(0.5, 2)
    options = dict(theta=np.ones((1, 1)), n_atoms=4)
    mu, nu = st.sliced_sketch(X, **options), st.sliced_sketch(Y, **options)
    value, lower, upper = st.sketch_sliced_wasserstein(mu, nu, return_bounds=True)
    assert lower <= st.solve_line(X[:, 0], Y[:, 0]).cost ** 0.5 <= upper
    np.testing.assert_allclose(upper ** 2, value ** 2 + mu.energies.sum() + nu.energies.sum())
