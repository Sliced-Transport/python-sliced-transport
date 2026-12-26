# SPDX-License-Identifier: MIT
"""Exact mean term for p = 2 (split_mean), pairwise sliced Wasserstein matrices, kernels and embeddings."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from _arrays import BACKENDS, jax, jnp, needs_torch, to_b, to_np, torch

import sliced_transport as st


def clouds(seed=0, n=40, m=30, d=5):
    rng = np.random.default_rng(seed)
    a, b = rng.random(n), rng.random(m)
    return rng.normal(size=(n, d)), rng.normal(size=(m, d)) * 1.5 + 0.7, a / a.sum(), b / b.sum()


@pytest.mark.parametrize("backend", BACKENDS)
def test_split_is_centred_cost_plus_mean_term(backend):
    X, Y, a, b = clouds()
    theta = st.SphereIID().sample(20, 5, rng=0, like=X)
    B = lambda z: to_b(z, backend)
    for wa, wb in ((None, None), (a, b), (3 * a, 3 * b)):
        mass = 1.0 if wa is None else wa.sum()
        mx, my = np.average(X, 0, wa), np.average(Y, 0, wb)
        want = st.sliced_cost(X - mx, Y - my, wa, wb, theta=theta) + mass * ((mx - my) ** 2).sum() / 5
        got = st.sliced_cost(B(X), B(Y), B(wa), B(wb), theta=B(theta), split_mean=True)
        np.testing.assert_allclose(to_np(got), want, rtol=1e-12)
        chunk = st.sliced_cost(B(X), B(Y), B(wa), B(wb), theta=B(theta), split_mean=True, chunk_size=3)
        np.testing.assert_allclose(to_np(chunk), want, rtol=1e-12)
    batch = st.sliced_cost(B(np.stack([X, 2 * X])), B(Y), B(np.stack([a, a[::-1]])), B(b), theta=B(theta),
                           split_mean=True)
    one = st.sliced_cost(2 * X, Y, a[::-1].copy(), b, theta=theta, split_mean=True)
    np.testing.assert_allclose(to_np(batch)[1], one, rtol=1e-12)


def test_split_default_unbiased_and_less_variance():
    X, Y, a, b = clouds(1)
    kw = dict(n_projections=100_000, chunk_size=20_000, rng=0)
    plain = st.sliced_cost_details(X, Y, a, b, split_mean=False, **kw)
    split = st.sliced_cost_details(X, Y, a, b, **kw)
    se = (plain.costs - split.costs).std() / 100_000 ** 0.5
    assert abs(plain.value - split.value) < 4 * se
    assert split.costs.var() < 0.5 * plain.costs.var()
    t = np.arange(5.0)
    np.testing.assert_allclose(st.sliced_wasserstein(X, X + t, n_projections=1, rng=0), np.sqrt(t @ t / 5), rtol=1e-12)
    orth = dict(n_projections=10, sampler=st.SphereOrthogonal(), rng=0)
    np.testing.assert_allclose(st.sliced_cost(X, Y, **orth), st.sliced_cost(X, Y, split_mean=False, **orth), rtol=1e-12)
    n = [st.estimate_n_projections(X, Y + 2, p=2, rtol=0.01, rng=0, split_mean=s).n_projections for s in (True, False)]
    assert n[0] < 0.2 * n[1]


def test_split_applies_only_where_it_is_exact():
    X, Y, _, _ = clouds(2)
    theta = st.SphereIID().sample(10, 5, rng=0, like=X)
    same = dict(n_projections=10, rng=0)
    np.testing.assert_allclose(st.sliced_cost(X, Y, cost=1, **same), st.sliced_cost(X, Y, cost=1, theta=theta))
    np.testing.assert_allclose(st.sliced_cost(X, Y, reduce="max", **same), st.sliced_cost(X, Y, reduce="max", theta=theta))
    np.testing.assert_allclose(st.sliced_cost(X, Y, split_mean=False, **same), st.sliced_cost(X, Y, theta=theta))
    assert abs(st.sliced_cost(X, Y, **same) - st.sliced_cost(X, Y, theta=theta)) > 1e-6
    for bad in (dict(cost=1), dict(reduce="max"), dict(ground_cost="euclidean"), dict(solver=st.LineSolver(2))):
        with pytest.raises(ValueError, match="split_mean"):
            st.sliced_cost(X, Y, split_mean=True, **bad)
    with pytest.raises(ValueError):
        st.sliced_cost(X, Y, split_mean="yes")


def opposed_clouds(seed=0, n=300):
    """Clouds whose mean term and centred term are negatively correlated over the sphere: the split is worse."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 2)), rng.normal(size=(n, 2)) * [1, 3] + [2, 0]


def test_estimated_split_is_close_to_the_better_estimate():
    X, Y, _, _ = clouds(1)
    for P, Q in ((X, Y + 0.5), opposed_clouds()):
        plain, full = (st.sliced_cost_details(P, Q, n_projections=20_000, rng=0, split_mean=s) for s in (False, True))
        default = st.sliced_cost_details(P, Q, n_projections=20_000, rng=0)
        assert default.costs.var() <= min(plain.costs.var(), full.costs.var()) * (1 + 1e-9)
        assert min(plain.value, full.value) <= default.value <= max(plain.value, full.value)
    assert plain.costs.var() < 0.2 * full.costs.var()


@pytest.mark.parametrize("backend", BACKENDS)
def test_estimated_split_edge_cases(backend):
    B = lambda z: to_b(z, backend)
    X, Y = opposed_clouds(n=20)
    theta = st.SphereIID().sample(12, 2, rng=0, like=X)
    f = lambda P, Q, th=theta, **kw: to_np(st.sliced_cost(B(P), B(Q), theta=B(th), split_mean="estimated", **kw))
    want = f(X, Y)
    np.testing.assert_allclose(f(X, Y, chunk_size=5), want, rtol=1e-12)
    np.testing.assert_allclose(f(np.stack([X, 2 * X]), np.stack([Y, 2 * Y])), [want, 4 * want], rtol=1e-12)
    np.testing.assert_allclose(f(X, X), 0, atol=1e-14)
    np.testing.assert_allclose(f(X, X + 1), 1, rtol=1e-12)
    one = to_np(st.sliced_cost(B(X), B(Y), theta=B(theta[:1]), split_mean=True))
    np.testing.assert_allclose(f(X, Y, theta[:1]), one, rtol=1e-12)
    for scale in (1e-15, 1e15):
        x, y = (np.float32(scale) * z.astype(np.float32) for z in (X, Y))
        np.testing.assert_allclose(f(x, y, theta.astype(np.float32)) / scale**2, want, rtol=1e-4)


@needs_torch
@pytest.mark.parametrize("data", ["between the two estimates", "at the limit"])
def test_estimated_split_gradient_has_a_constant_weight(data):
    rng = np.random.default_rng(0)
    clouds_ = opposed_clouds(n=30) if data == "at the limit" else (rng.normal(size=(30, 2)) * [1, 2],
                                                                   rng.normal(size=(30, 2)) + 0.5)
    X, Y = (torch.tensor(z) for z in clouds_)
    X.requires_grad_(True)
    theta = st.SphereIID().sample(8, 2, rng=0, like=X)
    value = {s: st.sliced_cost(X, Y, theta=theta, split_mean=s) for s in (False, True, "estimated")}
    grad = {s: torch.autograd.grad(v, X)[0] for s, v in value.items()}
    w = ((value["estimated"] - value[True]) / (value[False] - value[True])).item()
    assert w == pytest.approx(1, abs=1e-10) if data == "at the limit" else 0.1 < w < 0.9
    torch.testing.assert_close(grad["estimated"], w * grad[False] + (1 - w) * grad[True])


@needs_torch
def test_split_gradient():
    X, Y, a, b = (torch.tensor(z) for z in clouds(3, n=9, m=7, d=3))
    theta = st.SphereIID().sample(4, 3, rng=0, like=X)
    f = lambda X, la: st.sliced_cost(X, Y, torch.softmax(la, 0), b, theta=theta, split_mean=True)
    assert torch.autograd.gradcheck(f, (X.requires_grad_(True), torch.log(a).requires_grad_(True)))


def measures(seed=0, sizes=(20, 30, 30, 15), d=3):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(n, d)) * (1 + i / 3) + i / 2 for i, n in enumerate(sizes)]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("p", [1, 2, 3])
def test_pairwise_matches_sliced_cost(backend, p):
    Xs, Ys = measures(), measures(1, (10, 25))
    w = [np.random.default_rng(i).dirichlet(np.ones(len(x))) for i, x in enumerate(Xs)]
    rng = jax.random.key(0) if backend == "jax" else 0
    B = lambda zs: [to_b(z, backend) for z in zs]
    D = to_np(st.pairwise_sliced_wasserstein(B(Xs), B(Ys), B(w), p=p, n_projections=16, rng=rng))
    assert D.shape == (4, 2)
    for i in range(4):
        for j in range(2):
            want = st.sliced_cost(to_b(Xs[i], backend), to_b(Ys[j], backend), to_b(w[i], backend), None, cost=p,
                                  n_projections=16, rng=rng, split_mean=p == 2)
            np.testing.assert_allclose(D[i, j] ** p, to_np(want), rtol=1e-10)
    S = to_np(st.pairwise_sliced_wasserstein(B(Xs), p=p, n_projections=16, rng=rng))
    np.testing.assert_array_equal(S, S.T)
    np.testing.assert_array_equal(np.diag(S), 0)


@pytest.mark.parametrize("p", [1, 2])
def test_kernel_is_positive_semidefinite(p):
    Xs = np.random.default_rng(0).normal(size=(25, 12, 3)) + np.random.default_rng(1).normal(size=(25, 1, 3))
    K = st.sliced_wasserstein_kernel(Xs, gamma=0.7, p=p, n_projections=5, rng=0)
    np.testing.assert_allclose(np.diag(K), 1)
    assert np.linalg.eigvalsh(K).min() > -1e-12
    cross = st.sliced_wasserstein_kernel(Xs[:3], Xs, gamma=0.7, p=p, n_projections=5, rng=0)
    np.testing.assert_allclose(cross, K[:3], rtol=1e-12)
    with pytest.raises(ValueError):
        st.sliced_wasserstein_kernel(Xs, p=3)
    with pytest.raises(ValueError):
        st.sliced_wasserstein_kernel(Xs, gamma=0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("p", [1, 2, 3])
def test_embedding_distances(backend, p):
    Xs = measures()
    rng = jax.random.key(0) if backend == "jax" else 0
    zs = [to_b(x, backend) for x in Xs]
    E = to_np(st.sliced_wasserstein_embedding(zs, p=p, n_projections=8, n_quantiles=60, rng=rng))
    assert E.shape == (4, 8 * 60 + (3 if p == 2 else 0))
    D = to_np(st.pairwise_sliced_wasserstein(zs, p=p, n_projections=8, rng=rng))
    np.testing.assert_allclose((np.abs(E[:, None] - E[None]) ** p).sum(-1), D**p, rtol=1e-9, atol=1e-12)


def test_embedding_weights_convergence_and_errors():
    Xs = measures(2)
    w = [np.random.default_rng(i).dirichlet(np.ones(len(x))) for i, x in enumerate(Xs)]
    D = st.pairwise_sliced_wasserstein(Xs, a=w, n_projections=8, rng=0) ** 2
    err = []
    for Q in (20, 2000):
        E = st.sliced_wasserstein_embedding(Xs, w, n_projections=8, n_quantiles=Q, rng=0)
        err.append(np.abs(((E[:, None] - E[None]) ** 2).sum(-1) - D).max() / D.max())
    assert err[1] < 0.01 and err[1] < err[0]
    with pytest.raises(ValueError):
        st.sliced_wasserstein_embedding([])
    with pytest.raises(ValueError):
        st.pairwise_sliced_wasserstein(Xs, a=w[:2])
    with pytest.raises(ValueError):
        st.pairwise_sliced_wasserstein(Xs, [x[:, :2] for x in Xs])


@needs_torch
def test_embedding_and_kernel_gradients():
    Xs = torch.tensor(np.random.default_rng(0).normal(size=(3, 6, 2)), requires_grad=True)
    theta = st.SphereIID().sample(3, 2, rng=0, like=Xs)
    assert torch.autograd.gradcheck(lambda X: st.sliced_wasserstein_embedding(X, theta=theta, n_quantiles=6), (Xs,))
    assert torch.autograd.gradcheck(lambda X: st.sliced_wasserstein_kernel(X, theta=theta), (Xs,))


def test_pairwise_matrices_do_not_estimate_the_split():
    with pytest.raises(ValueError, match="share one formula"):
        st.pairwise_sliced_wasserstein(measures(), rng=0, split_mean="estimated")


@pytest.mark.parametrize("bad", [np.zeros(5), np.array([1.0, -1, 1, 1, 1]), np.array([1.0, np.nan, 1, 1, 1])])
def test_invalid_weights_are_refused(bad):
    Xs = np.random.default_rng(0).normal(size=(2, 5, 2))
    for f in (st.pairwise_sliced_wasserstein, st.sliced_wasserstein_embedding):
        with pytest.raises(ValueError, match="nonnegative numbers with a positive sum"):
            f(Xs, a=[bad, np.ones(5)], rng=0)


@pytest.mark.parametrize("backend", BACKENDS[1:])
def test_clouds_of_different_sizes_are_compared_many_at_a_time(backend):
    """PyTorch and JAX compute many pairs in one call, NumPy one pair after another: the values are the same."""
    convert = torch.as_tensor if backend == "torch" else jnp.asarray
    rng = np.random.default_rng(0)
    Xs = [rng.normal(size=(n, 3)) for n in (7, 1, 12, 7, 30)]
    some = [None, np.ones(1), rng.uniform(size=12), None, rng.integers(0, 3, 30) + (np.arange(30) == 0.0)]
    some = [w if w is None else w / w.sum() for w in some]
    theta = st.SphereIID().sample(6, 3, rng=1, like=Xs[0])

    def matrix(first, second, weights, f):
        def every(zs):
            return zs and [z if z is None else f(z) for z in zs]
        return np.asarray(st.pairwise_sliced_wasserstein(
            every(Xs[first]), every(second and Xs[second]), every(weights and weights[first]),
            every(second and weights and weights[second]), p=1, theta=f(theta)))

    for weights in (None, some):
        for first, second in ((slice(5), None), (slice(5), slice(1, 3)), (slice(1), None)):
            np.testing.assert_allclose(matrix(first, second, weights, convert),
                                       matrix(first, second, weights, lambda z: z), atol=1e-14)


@pytest.mark.skipif(torch is None, reason="needs PyTorch")
def test_clouds_of_different_sizes_in_transformations():
    Xs = [torch.randn(n, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(n)) for n in (5, 3, 4)]
    theta = st.SphereIID().sample(4, 2, rng=0, like=Xs[0])

    def matrix(*clouds):
        return st.pairwise_sliced_wasserstein(list(clouds), p=1, theta=theta)

    if not torch.__version__.startswith("2.1."):
        torch.testing.assert_close(torch.compile(matrix, fullgraph=True, backend="eager")(*Xs), matrix(*Xs))
    batch = [torch.stack([X, 2 * X]) for X in Xs]
    torch.testing.assert_close(torch.func.vmap(matrix)(*batch), torch.stack([matrix(*Xs), 2 * matrix(*Xs)]))


def test_first_call_does_not_import_sympy():
    """torch.broadcast_shapes imports sympy, which takes about a second."""
    pytest.importorskip("torch")
    code = ("import sys, torch, sliced_transport as st; X = torch.randn(9, 2); "
            "st.sliced_wasserstein(X, torch.randn(7, 2), torch.ones(9) / 9, rng=0); sys.exit('sympy' in sys.modules)")
    env = {**os.environ, "PYTHONPATH": str(Path(st.__file__).parents[1])}
    if subprocess.run([sys.executable, "-c", "import sys, torch; sys.exit('sympy' in sys.modules)"]).returncode:
        pytest.skip("this version of PyTorch imports sympy by itself")
    assert subprocess.run([sys.executable, "-c", code], env=env).returncode == 0
