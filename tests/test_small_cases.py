# SPDX-License-Identifier: MIT
"""Rare paths: merging streams of very different sizes, other powers of the ground costs, integer tensors, larger groups."""

import numpy as np
import pytest

import sliced_transport as st

gen = np.random.default_rng(0)
X, Y = gen.normal(size=(3000, 3)), gen.normal(size=(500, 3)) + 1.0


def _stream(points, estimator):
    mu = st.SlicedStream(3, estimator, n_projections=8, rng=0)
    if len(points):
        mu.update(points)
    return mu


@pytest.mark.parametrize("estimator", [st.KLL(50), st.Reservoir(200), st.StoreAll()], ids=lambda e: type(e).__name__)
@pytest.mark.parametrize("first, second", [(0, 3000), (3000, 0), (20, 2980)])
def test_merge_of_unequal_streams(estimator, first, second):
    """An empty or a short stream merged with a long one stands for all the points."""
    mu, nu = _stream(X[:first], estimator), _stream(X[3000 - second:], estimator)
    mu.merge(nu)
    assert mu.n == first + second
    exact = st.sliced_wasserstein(X[np.r_[:first, 3000 - second:3000]], Y, theta=mu.theta)
    np.testing.assert_allclose(st.stream_sliced_wasserstein(mu, Y), exact, rtol=0.15)


def test_ground_cost_of_order_three():
    value, plan = st.Lifted(st.Linear(), st.Min(), st.lifted.Euclidean(3), p=3)(X[:40], Y[:40], rng=0, return_plan=True)
    C = np.linalg.norm(X[:40, None] - Y[None, :40], axis=2) ** 3
    np.testing.assert_allclose(value ** 3, (plan.to_dense() * C).sum(), rtol=1e-12)


def test_integer_tensors():
    torch = pytest.importorskip("torch")
    x, y = gen.integers(0, 9, (2, 30, 3))
    theta = st.SphereIID().sample(20, 3, rng=0, like=X)
    out = st.sliced_wasserstein(torch.as_tensor(x), torch.as_tensor(y), theta=theta)
    assert out.dtype == torch.get_default_dtype()
    np.testing.assert_allclose(out.item(), st.sliced_wasserstein(x, y, theta=theta), rtol=1e-6)


def test_groupsort_of_four():
    torch = pytest.importorskip("torch")
    from sliced_transport.nonlinear import GroupSort

    x = torch.tensor([[3.0, 1.0, 2.0, 0.0, 5.0, 7.0, 6.0, 4.0]])
    assert GroupSort(4)(x).tolist() == [[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]]


@pytest.mark.parametrize("f", [st.max_sliced_wasserstein, st.optimal_sliced_wasserstein], ids=["max", "osw"])
def test_optimized_distances_do_not_depend_on_the_unit(f):
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(60, 3)), rng.normal(size=(50, 3)) * [1, 2, 1]
    want = f(X, Y, rng=0)
    for unit in (1e-80, 1e80, 1e150):
        np.testing.assert_allclose(f(unit * X, unit * Y, rng=0) / unit, want, rtol=1e-6)


def test_few_orthogonal_directions_in_high_dimension():
    like = np.zeros(1)
    theta = st.SphereOrthogonal().sample(4, 3000, rng=0, like=like)
    np.testing.assert_allclose(theta @ theta.T, np.eye(4), atol=1e-12)
    draws = np.concatenate([st.SphereOrthogonal().sample(2, 3, rng=r, like=like) for r in range(4000)])
    np.testing.assert_allclose(draws.T @ draws / len(draws), np.eye(3) / 3, atol=0.02)
    np.testing.assert_allclose(draws.mean(0), 0, atol=0.03)


def test_store_all_joins_its_small_batches():
    X = np.random.default_rng(0).normal(size=(200, 2))
    mu = st.SlicedStream(2, st.StoreAll(), n_projections=5, rng=0)
    for x in X:
        mu.update(x[None])
    np.testing.assert_allclose(st.stream_sliced_wasserstein(mu, X), 0, atol=1e-12)
    summary = st.StoreAll().start(5)
    for x in X:
        summary.update(np.repeat(x[:1], 5)[:, None])
    assert len(summary.parts) <= 8
    np.testing.assert_array_equal(summary.distribution()[0][0], X[:, 0])


def test_an_empty_cloud_on_the_circle_is_a_clear_error():
    with pytest.raises(ValueError, match="u must not be empty"):
        st.semidiscrete_w2_uniform_circle(np.zeros(0))
