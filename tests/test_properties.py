# SPDX-License-Identifier: MIT
"""Properties that hold for every input: bounds, prices of a pair, ties and the number of sorts."""

import numpy as np
import pytest

import sliced_transport as st


def test_sliced_wasserstein_is_at_most_w2_over_sqrt_d():
    """Whole blocks of orthogonal directions give the bound for every draw, not only on average."""
    ot = pytest.importorskip("ot")
    rng = np.random.default_rng(0)
    for d in (2, 5):
        X, Y = rng.normal(size=(30, d)), rng.normal(size=(25, d)) * 1.5 + 1
        a, b = rng.dirichlet(np.ones(30)), rng.dirichlet(np.ones(25))
        exact = np.sqrt(ot.emd2(a, b, ot.dist(X, Y)) / d)
        for split_mean in (False, True):
            value = st.sliced_wasserstein(X, Y, a, b, sampler=st.SphereOrthogonal(), n_projections=3 * d, rng=0,
                                          split_mean=split_mean)
            assert 0.2 * exact < value <= exact * (1 + 1e-12)


@pytest.mark.parametrize("p, lam", [(1, 0.3), (2, 0.3), (2, 0.05)])
def test_penalty_never_matches_pairs_that_cost_more_than_twice_the_penalty(p, lam):
    rng = np.random.default_rng(0)
    u, v = rng.normal(size=40), rng.normal(size=30) * 2
    plan = st.PartialLineSolver(penalty=lam, cost=p).solve(u, v, return_plan=True).plan
    P = plan.to_dense()
    pairs = np.abs(u[:, None] - v) ** p
    assert 0 < (P > 0).sum() < 30
    assert pairs[P > 0].max() <= 2 * lam


def test_max_and_min_select_the_first_projection_in_a_tie():
    torch = pytest.importorskip("torch")
    costs = np.array([1.0, 3.0, 3.0, 0.5, 0.5])
    for reducer, first in ((st.Max(), 1), (st.Min(), 3)):
        np.testing.assert_array_equal(reducer.weights(costs), np.eye(5)[first])
        c = torch.tensor(costs, requires_grad=True)
        reducer(c).backward()
        np.testing.assert_array_equal(c.grad.numpy(), np.eye(5)[first])


@pytest.mark.parametrize("weighted", [False, True])
def test_pairwise_distances_sort_each_cloud_once(monkeypatch, weighted):
    from sliced_transport.backends._numpy import NumpyBackend
    rng, calls = np.random.default_rng(0), []
    Xs = [rng.normal(size=(20 + k, 3)) for k in range(6)]
    weights = [rng.dirichlet(np.ones(len(X))) for X in Xs] if weighted else None

    def counted(f):
        return staticmethod(lambda x: calls.append(np.shape(x)) or f(x))

    for name in ("sort", "sort_values", "argsort"):
        monkeypatch.setattr(NumpyBackend, name, counted(getattr(NumpyBackend, name)))
    D = st.pairwise_sliced_wasserstein(Xs, a=weights, n_projections=7, rng=0)
    assert D.shape == (6, 6) and 1 <= len(calls) <= 6, calls
