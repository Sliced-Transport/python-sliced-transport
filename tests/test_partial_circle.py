# SPDX-License-Identifier: MIT
"""Partial OT on the circle: exact costs against assignment problems, plans, gradients and the sphere."""

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

import sliced_transport as st


def geodesic(u, v):
    gap = np.abs(u[:, None] - v[None])
    return np.minimum(gap, 1 - gap)


def partial_cost(M, k):
    """Cheapest matching of k rows with k columns: dummy points take the others."""
    n, m = M.shape
    padded = np.zeros((n + m - k, n + m - k))
    padded[:n, :m] = M
    padded[n:, m:] = 1e6
    i, j = linear_sum_assignment(padded)
    return padded[i, j].sum()


DRAWS = {
    "uniform": lambda rng, n: rng.random((3, n)),
    "around zero": lambda rng, n: (0.03 * rng.normal(size=(3, n))) % 1,
    "ties": lambda rng, n: rng.integers(0, 8, (3, n)) / 8,
    "two poles": lambda rng, n: (rng.choice([0, 0.5], (3, n)) + 0.02 * rng.normal(size=(3, n))) % 1,
}


@pytest.mark.parametrize("draw", DRAWS)
def test_matches_the_assignment_problem_for_every_number_of_pairs(draw):
    rng = np.random.default_rng(0)
    for n, m in ((1, 1), (1, 6), (7, 7), (9, 5), (4, 11)):
        u, v = DRAWS[draw](rng, n), DRAWS[draw](rng, m)
        size = max(n, m)
        exact = np.array([[partial_cost(geodesic(x, y), k) / size for k in range(min(n, m) + 1)]
                          for x, y in zip(u, v)])
        for k in range(1, min(n, m) + 1):
            res = st.PartialCircleSolver(k).solve(u, v, return_plan=True)
            np.testing.assert_allclose(res.cost, exact[:, k], atol=1e-12)
            dense = res.plan.to_dense()
            np.testing.assert_allclose(dense.sum((1, 2)), k / size)
            assert max(dense.sum(1).max(), dense.sum(2).max()) <= 1 / size + 1e-12
            costs = [(P * geodesic(x, y)).sum() for P, x, y in zip(dense, u, v)]
            np.testing.assert_allclose(costs, exact[:, k], atol=1e-12)
        for penalty in (0.01, 0.1, 0.6):
            unmatched = (n + m - 2 * np.arange(min(n, m) + 1)) / size
            np.testing.assert_allclose(st.PartialCircleSolver(penalty=penalty).solve(u, v).cost,
                                       (exact + penalty * unmatched).min(1), atol=1e-12)


def test_all_points_give_circle_ot_and_turns_change_nothing():
    rng = np.random.default_rng(1)
    u, v = rng.random((4, 40)), rng.random((4, 40))
    np.testing.assert_allclose(st.PartialCircleSolver(40).solve(u, v).cost, st.solve_circle(u, v, cost=1).cost)
    solver = st.PartialCircleSolver(25)
    np.testing.assert_allclose(solver.solve(u + 0.37, v + 3.37).cost, solver.solve(u, v).cost)


def sphere(rng, n):
    X = rng.normal(size=(n, 3))
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def test_sphere_sliced_and_lifted():
    rng = np.random.default_rng(2)
    X = sphere(rng, 40)
    Y = X.copy()
    Y[:5] = -Y[:5]
    kw = {"p": 1, "projection": st.SphereToCircle(), "rng": 0}
    assert st.sliced_partial_ot(X, Y, n_matched=35, **kw) < 1e-15 < st.sliced_partial_ot(X, Y, n_matched=40, **kw)
    value, plan = st.lifted_partial_ot(X, Y, n_matched=35, **kw)
    assert value < 1e-12
    np.testing.assert_allclose(plan.to_dense()[5:, 5:], np.eye(35) / 40, atol=1e-12)


def test_gradients_and_backends():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(3)
    X, Y = torch.tensor(sphere(rng, 15), requires_grad=True), torch.tensor(sphere(rng, 12))
    theta = st.StiefelIID(2).sample(6, 3, rng=0, like=Y)

    def loss(X):
        return st.sliced_partial_ot(X, Y, n_matched=8, p=1, projection=st.SphereToCircle(), theta=theta)

    assert torch.autograd.gradcheck(loss, X)
    expected = st.sliced_partial_ot(X.detach().numpy(), Y.numpy(), n_matched=8, p=1, projection=st.SphereToCircle(),
                                    theta=theta.numpy())
    np.testing.assert_allclose(loss(X).item(), expected)


def test_errors():
    X = sphere(np.random.default_rng(4), 6)
    with pytest.raises(ValueError, match="needs p=1"):
        st.sliced_partial_ot(X, X, n_matched=3, projection=st.SphereToCircle())
    with pytest.raises(ValueError, match="exactly one"):
        st.PartialCircleSolver()
    with pytest.raises(ValueError, match="circle"):
        st.sliced_cost(X, X, solver=st.PartialCircleSolver(3))
