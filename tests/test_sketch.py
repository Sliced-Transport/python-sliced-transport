# SPDX-License-Identifier: MIT
"""Sketches of clouds: optimal clusters, value and bounds of the distance."""

import numpy as np
import pytest

import sliced_transport as st
from sliced_transport.solvers.kmeans import line_clusters

torch = pytest.importorskip("torch")
rng = np.random.default_rng(0)
X, Y = rng.normal(size=(300, 3)), rng.normal(size=(200, 3)) * 0.8 + [1, 0.3, 0]
b = rng.random(200)


def energy(x, w):
    return 0.0 if x.size == 0 or w.sum() == 0 else float(np.sum(w * (x - np.average(x, weights=w)) ** 2))


def brute_force(x, w, k):
    n = len(x)
    cost = [[energy(x[i:j], w[i:j]) for j in range(n + 1)] for i in range(n + 1)]
    best = list(cost[0])
    for _ in range(k - 1):
        best = [min(best[i] + cost[i][j] for i in range(j + 1)) for j in range(n + 1)]
    return best[n]


@pytest.mark.parametrize("seed", range(40))
def test_clusters_are_optimal(seed):
    r = np.random.default_rng(seed)
    n, k = r.integers(1, 26), r.integers(1, 8)
    x = np.sort(r.normal(size=(3, n)) if seed % 2 else np.round(r.normal(size=(3, n)), 1))
    w = r.random((3, n)) * (r.random((3, n)) > 0.2) + 1e-12
    ends = line_clusters(x, w, k)
    assert ends.shape == (3, k + 1) and (np.diff(ends) >= 0).all() and (ends[:, 0] == 0).all() and (ends[:, -1] == n).all()
    for row in range(3):
        value = sum(energy(x[row, i:j], w[row, i:j]) for i, j in zip(ends[row], ends[row, 1:]))
        assert value <= brute_force(x[row], w[row], k) + 1e-12


def test_atoms_keep_the_mean_and_know_their_error():
    u, a = X.T, np.broadcast_to(rng.random(300), (3, 300))
    rule = st.KMeansQuantile(6)
    atoms, weights, energies, mass = rule.cells(u, a)
    np.testing.assert_allclose((atoms * weights).sum(-1), (u * a).sum(-1) / a.sum(-1))
    exact = st.solve_line(u, atoms, a / a.sum(-1, keepdims=True), weights, cost=2.0).cost
    np.testing.assert_allclose(energies.sum(-1), exact, rtol=1e-6)
    np.testing.assert_allclose(rule.distribution(u, a)[1].sum(-1), a.sum(-1))


def test_enough_atoms_are_exact_and_zero_weights_do_not_count():
    a = np.r_[np.full(8, 1 / 8), np.zeros(4)]
    want = st.sliced_wasserstein(X[:8], Y[:9], rng=0, split_mean=False)
    np.testing.assert_allclose(st.sliced_wasserstein(X[:12], Y[:9], a, np.full(9, 1 / 9), rng=0,
                                                     quantile=st.KMeansQuantile(12)), want)


@pytest.mark.parametrize("seed", range(30))
def test_bounds_hold(seed):
    r = np.random.default_rng(seed)
    A, B = r.normal(size=(r.integers(2, 60), 2)) ** 3, r.normal(size=(r.integers(2, 60), 2))
    wa = r.random(len(A)) if seed % 2 else None
    mu = st.sliced_sketch(A, wa, n_atoms=int(r.integers(1, 9)), n_projections=10, rng=seed)
    nu = st.sliced_sketch(B, n_atoms=int(r.integers(1, 9)), theta=mu.theta)
    value, lower, upper = st.sketch_sliced_wasserstein(mu, nu, return_bounds=True)
    wa = np.ones(len(A)) if wa is None else wa
    exact = st.sliced_wasserstein(A, B, wa / wa.sum(), np.full(len(B), 1 / len(B)), theta=mu.theta, split_mean=False)
    assert lower <= exact + 1e-9 and exact <= upper + 1e-9 and lower <= value + 1e-9 and value <= upper + 1e-9


def test_bounds_shrink_with_more_atoms_and_error_is_the_distance_to_the_sketch():
    gaps = []
    for n_atoms in (4, 16, 64):
        mu = st.sliced_sketch(X, n_atoms=n_atoms, rng=0)
        nu = st.sliced_sketch(Y, b, n_atoms=n_atoms, theta=mu.theta)
        _, lower, upper = st.sketch_sliced_wasserstein(mu, nu, return_bounds=True)
        gaps.append(upper - lower)
    assert gaps[0] > 3 * gaps[1] > 9 * gaps[2] > 0
    np.testing.assert_allclose(mu.error ** 2, np.mean(mu.energies.sum(-1)))


def test_backends_agree_and_gradient():
    jnp = pytest.importorskip("jax.numpy")
    want = st.sketch_sliced_wasserstein(*(lambda m: (m, st.sliced_sketch(Y, b, theta=m.theta)))(
        st.sliced_sketch(X, rng=0)), return_bounds=True)
    theta = st.sliced_sketch(X, rng=0).theta
    for convert in (torch.tensor, jnp.asarray):
        mu, nu = (st.sliced_sketch(convert(Z), w, theta=convert(theta)) for Z, w in ((X, None), (Y, convert(b))))
        got = st.sketch_sliced_wasserstein(mu, nu, return_bounds=True)
        np.testing.assert_allclose([float(z) for z in got], want, rtol=2e-3)
    x = torch.tensor(X[:40], requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: st.sliced_cost(x, torch.tensor(Y), n_projections=5, rng=0,
                                                             quantile=st.KMeansQuantile(4)), x, atol=1e-4)


def test_works_in_pairwise_distances_and_plans():
    D = st.pairwise_sliced_wasserstein([X, Y], rng=0, quantile=st.KMeansQuantile(40))
    np.testing.assert_allclose(D[0, 1], st.pairwise_sliced_wasserstein([X, Y], rng=0, split_mean=False)[0, 1],
                               rtol=0.01)
    assert st.sliced_plan(X, Y, rng=0, quantile=st.KMeansQuantile(40)).to_dense().shape == (300, 200)


def test_errors():
    mu = st.sliced_sketch(X, rng=0)
    with pytest.raises(ValueError, match="projections are different"):
        st.sketch_sliced_wasserstein(mu, st.sliced_sketch(Y, rng=1))
    with pytest.raises(TypeError, match="sliced_sketch"):
        st.sketch_sliced_wasserstein(X, Y)
    with pytest.raises(ValueError, match="n_atoms"):
        st.KMeansQuantile(0)
    with pytest.raises(ValueError, match="on the line"):
        st.sliced_sketch(X, projection=st.SphereToCircle())
    with pytest.raises(ValueError, match="nonnegative"):
        st.sliced_sketch(X, -np.ones(300))
    jax = pytest.importorskip("jax")
    with pytest.raises(ValueError, match="jax.jit"):
        jax.jit(lambda x: st.sliced_cost(x, x + 1, rng=0, quantile=st.KMeansQuantile(4)))(jax.numpy.asarray(X))


def test_bounds_have_finite_gradients():
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(0)
    X, Y = torch.randn(64, 3, generator=gen, requires_grad=True), torch.randn(64, 3, generator=gen) + 1
    for n_atoms in (8, 100):
        mu, nu = (st.sliced_sketch(Z, n_atoms=n_atoms, n_projections=10, rng=0) for Z in (X, Y))
        for bound in st.sketch_sliced_wasserstein(mu, nu, return_bounds=True):
            assert torch.isfinite(torch.autograd.grad(bound, X, retain_graph=True)[0]).all()
