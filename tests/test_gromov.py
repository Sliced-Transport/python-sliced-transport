# SPDX-License-Identifier: MIT
"""Sliced inner product Gromov-Wasserstein: brute force, linear programs, closed forms, gradients, errors."""

import itertools

import numpy as np
import pytest
from scipy.optimize import linprog

import sliced_transport as st

try:
    import jax

    jax.config.update("jax_enable_x64", True)
except ImportError:
    pass


def test_line_matches_all_permutations():
    rng = np.random.default_rng(0)
    P = np.array(list(itertools.permutations(range(6))))
    for _ in range(50):
        u, v = rng.normal(size=6) + rng.normal(), rng.normal(size=6) * 2 + rng.normal()
        exact = np.mean(u**2) ** 2 + np.mean(v**2) ** 2 - 2 * np.max(np.mean(u * v[P], 1) ** 2)
        np.testing.assert_allclose(st.solve_gromov_line(u, v), exact, atol=1e-12)
        np.testing.assert_allclose(st.solve_gromov_line(u, -v), exact, atol=1e-12)


def test_line_with_weights_matches_linear_programs():
    rng = np.random.default_rng(1)
    for _ in range(10):
        n, m = 5, 7
        u, v = rng.normal(size=n) + 0.5, rng.normal(size=m)
        a, b = rng.dirichlet(np.ones(n)), rng.dirichlet(np.ones(m))
        A = np.vstack([np.kron(np.eye(n), np.ones(m)), np.kron(np.ones(n), np.eye(m))])
        best = max(linprog(s * np.outer(u, v).ravel(), A_eq=A, b_eq=np.r_[a, b]).fun ** 2 for s in (1, -1))
        exact = (a @ u**2) ** 2 + (b @ v**2) ** 2 - 2 * best
        np.testing.assert_allclose(st.solve_gromov_line(u, v, a, b), exact, atol=1e-10)


def test_a_rotated_copy_in_a_larger_space_is_at_distance_zero():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 3)) * [3, 2, 1] + [1, 0, 0.5]
    Q = np.linalg.qr(rng.normal(size=(5, 5)))[0][:, :3]
    res = st.sliced_gromov_wasserstein(X, X @ Q.T, n_projections=30, rng=0, return_details=True)
    np.testing.assert_allclose(res.value, 0, atol=1e-6)
    np.testing.assert_allclose(res.rotation * np.sign(np.sum(res.rotation * Q)), Q, atol=1e-6)
    assert res.converged


def test_gaussian_closed_form():
    """Gong, Rioux and Goldfeld, Example 4.3, at the optimal map."""
    rng = np.random.default_rng(3)
    lx, ly, d = np.array([3.0, 1.0]), np.array([2.0, 1.5, 0.5, 0.2]), 4
    exact = ((lx.sum() - ly.sum()) ** 2 + 2 * np.sum((np.r_[lx, 0, 0] - ly) ** 2)) / (d * (d + 2))
    X, Y = rng.normal(size=(4000, 2)) * np.sqrt(lx), rng.normal(size=(4000, 4)) * np.sqrt(ly)
    res = st.sliced_gromov_wasserstein(X, Y, n_projections=1000, rng=0, init=np.eye(4, 2), max_iter=0,
                                       return_details=True)
    np.testing.assert_allclose(np.mean(res.costs), exact, atol=4 * np.std(res.costs) / 1000**0.5 + 0.01)


def test_symmetry_scale_and_weights():
    rng = np.random.default_rng(4)
    X, Y = rng.normal(size=(30, 2)), rng.gamma(1, size=(20, 3))
    kw = dict(n_projections=15, rng=0)
    value = st.sliced_gromov_wasserstein(X, Y, **kw)
    np.testing.assert_allclose(st.sliced_gromov_wasserstein(Y, X, **kw), value, rtol=1e-9)
    np.testing.assert_allclose(st.sliced_gromov_wasserstein(1e3 * X, 1e3 * Y, **kw), 1e6 * value, rtol=1e-4)
    twice = st.sliced_gromov_wasserstein(X, Y, np.r_[np.full(29, 1 / 31), 2 / 31], **kw)
    np.testing.assert_allclose(st.sliced_gromov_wasserstein(np.r_[X, X[-1:]], Y, **kw), twice, rtol=1e-6)


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_gradient(backend):
    rng = np.random.default_rng(5)
    X, Y = rng.normal(size=(20, 2)), rng.gamma(1, size=(15, 3))
    kw = dict(theta=st.SphereIID().sample(8, 3, rng=0, like=X), rtol=1e-13, max_iter=4000)
    rotation = st.sliced_gromov_wasserstein(X, Y, n_starts=1, return_details=True, **kw).rotation

    def loss(X):
        return st.sliced_gromov_wasserstein(X, Y, init=rotation, **kw)

    if backend == "torch":
        torch = pytest.importorskip("torch")
        Z = torch.tensor(X, requires_grad=True)
        grad = torch.autograd.grad(st.sliced_gromov_wasserstein(Z, torch.tensor(Y), init=rotation, **kw), Z)[0].numpy()
    else:
        jax = pytest.importorskip("jax")
        grad = np.asarray(jax.grad(loss)(jax.numpy.asarray(X)))
    E = rng.normal(size=X.shape)
    np.testing.assert_allclose(np.sum(grad * E), (loss(X + 1e-4 * E) - loss(X - 1e-4 * E)) / 2e-4, rtol=1e-2)


def gromov_objective(X, Y, P, ground_cost):
    """The double sum from its definition."""
    if ground_cost == "inner":
        S, T = X @ X.T, Y @ Y.T
    else:
        S, T = (((Z[:, None] - Z) ** 2).sum(-1) for Z in (X, Y))
    return np.einsum("ikjl,ij,kl->", (S[:, :, None, None] - T) ** 2, P, P)


@pytest.mark.parametrize("ground_cost", ["inner", "sqeuclidean"])
@pytest.mark.parametrize("dims", [(2, 4), (4, 2)])
def test_lifted_value_is_the_objective_of_its_plan(ground_cost, dims):
    rng = np.random.default_rng(6)
    X, Y = rng.normal(size=(14, dims[0])) + 1, rng.gamma(1, size=(11, dims[1]))
    a, b = rng.dirichlet(np.ones(14)), rng.dirichlet(np.ones(11))
    value, plan = st.lifted_gromov_wasserstein(X, Y, a, b, ground_cost=ground_cost, n_projections=10, rng=0)
    P = plan.to_dense()
    np.testing.assert_allclose(P.sum(1), a, atol=1e-12)
    np.testing.assert_allclose(P.sum(0), b, atol=1e-12)
    np.testing.assert_allclose(value**2, gromov_objective(X, Y, P, ground_cost), rtol=1e-9)
    np.testing.assert_allclose(value**2, np.min(plan.costs), rtol=1e-9)


@pytest.mark.parametrize("ground_cost", ["inner", "sqeuclidean"])
def test_lifted_recovers_a_rotated_copy(ground_cost):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(40, 3)) * [3, 2, 1]
    Q = np.linalg.qr(rng.normal(size=(5, 5)))[0][:, :3]
    order = rng.permutation(40)
    Y = X[order] @ Q.T + (0 if ground_cost == "inner" else 4)
    value, plan = st.lifted_gromov_wasserstein(X, Y, ground_cost=ground_cost, n_projections=30, rng=0)
    np.testing.assert_allclose(value, 0, atol=1e-4)
    np.testing.assert_array_equal(plan.to_dense().argmax(0), order)


def test_lifted_is_exact_on_the_line_and_an_upper_bound():
    rng = np.random.default_rng(8)
    u, v = rng.normal(size=(12, 1)) + 1, rng.gamma(1, size=(12, 1))
    np.testing.assert_allclose(st.lifted_gromov_wasserstein(u, v, rng=0)[0] ** 2, st.solve_gromov_line(u[:, 0], v[:, 0]),
                               rtol=1e-9)
    X, Y = rng.normal(size=(6, 2)), rng.gamma(1, size=(6, 3))
    best = min(gromov_objective(X, Y, np.eye(6)[list(s)] / 6, "inner") for s in itertools.permutations(range(6)))
    assert st.lifted_gromov_wasserstein(X, Y, rng=0)[0] ** 2 >= best * (1 - 1e-9)


@pytest.mark.parametrize("ground_cost", ["inner", "sqeuclidean"])
@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_lifted_gradient(backend, ground_cost):
    rng = np.random.default_rng(9)
    X, Y, E = rng.normal(size=(12, 2)), rng.gamma(1, size=(10, 3)), rng.normal(size=(12, 2))
    kw = dict(ground_cost=ground_cost, theta=st.SphereIID().sample(5, 3, rng=0, like=X), rng=0)
    P = st.lifted_gromov_wasserstein(X, Y, **kw)[1].to_dense()
    if backend == "torch":
        torch = pytest.importorskip("torch")
        Z = torch.tensor(X, requires_grad=True)
        grad = torch.autograd.grad(st.lifted_gromov_wasserstein(Z, torch.tensor(Y), **kw)[0], Z)[0].numpy()
    else:
        jax = pytest.importorskip("jax")
        grad = np.asarray(jax.grad(lambda X: st.lifted_gromov_wasserstein(X, Y, **kw)[0])(jax.numpy.asarray(X)))
    plus, minus = (gromov_objective(X + s * 1e-5 * E, Y, P, ground_cost) ** 0.5 for s in (1, -1))
    np.testing.assert_allclose(np.sum(grad * E), (plus - minus) / 2e-5, rtol=1e-5)


def test_errors():
    with pytest.raises(ValueError, match="ground_cost"):
        st.lifted_gromov_wasserstein(np.ones((4, 2)), np.ones((4, 3)), ground_cost="euclidean")
    X, Y = np.ones((4, 2)), np.ones((4, 3))
    with pytest.raises(ValueError, match="must have shape"):
        st.sliced_gromov_wasserstein(X, Y, theta=np.eye(2))
    with pytest.raises(ValueError, match="init has shape"):
        st.sliced_gromov_wasserstein(X, Y, init=np.eye(2))
    with pytest.raises(ValueError, match="init must be"):
        st.sliced_gromov_wasserstein(X, Y, init="best")
    with pytest.raises(ValueError, match="shapes"):
        st.sliced_gromov_wasserstein(X[0], Y)


@pytest.mark.filterwarnings("ignore:overflow")
@pytest.mark.parametrize("ground_cost", [None, "inner", "sqeuclidean"])
@pytest.mark.parametrize("c", [1e-12, 1e9])
def test_large_and_small_units_in_float32(c, ground_cost):
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(20, 3)).astype(np.float32), 2 * rng.normal(size=(17, 3)).astype(np.float32)


    def value(X, Y):
        if ground_cost is None:
            return st.sliced_gromov_wasserstein(X, Y, rng=0)
        return st.lifted_gromov_wasserstein(X, Y, ground_cost=ground_cost, rng=0)[0]

    assert np.isclose(value(X * np.float32(c), Y * np.float32(c)) / c**2, value(X, Y), rtol=1e-4)
