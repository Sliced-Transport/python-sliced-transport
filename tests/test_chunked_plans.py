# SPDX-License-Identifier: MIT
"""chunk_size of the plans and of the functions for many measures: same results, less memory."""

import numpy as np
import pytest
from _arrays import BACKENDS, HAS_CUDA, jax, needs_jax, needs_torch, to_b, to_np, torch
from test_chunked import L, problem

import sliced_transport as st

PLANS = [dict(), dict(reduce="max"), dict(reduce="min", ground_cost="euclidean"), dict(reduce="softmin"),
         dict(reduce=st.SmallestK(3), ground_cost="euclidean"), dict(weighted=False), dict(frames=2, reduce="min"),
         dict(frames=2), dict(sphere=True, ground_cost="sphere_geodesic", reduce="min"),
         dict(weighted=False, solver=st.PartialLineSolver(n_matched=9), ground_cost="euclidean", reduce="min"),
         dict(quantile=st.KernelQuantile(0.1))]


def clouds(case, seed=0):
    case = dict(case)
    data = {k: case.pop(k) for k in ("weighted", "frames", "sphere") if k in case}
    if data.get("sphere"):
        case["projection"] = st.SphereToCircle()
    return problem(seed, **data), case


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", range(len(PLANS)))
def test_plans_in_chunks_are_the_same(backend, case):
    data, kw = clouds(PLANS[case])
    X, Y, a, b, theta = (to_b(z, backend) for z in data)
    ref = st.sliced_plan(X, Y, a, b, theta=theta, **kw)
    for chunk in (1, 7, 100):
        plan = st.sliced_plan(X, Y, a, b, theta=theta, chunk_size=chunk, **kw)
        np.testing.assert_allclose(to_np(plan.to_dense()), to_np(ref.to_dense()), atol=1e-12)
        np.testing.assert_allclose(to_np(plan.costs), to_np(ref.costs), rtol=1e-10)
        np.testing.assert_allclose(to_np(plan.slice_weights), to_np(ref.slice_weights), rtol=1e-10)
        dense = st.sliced_plan(X, Y, a, b, theta=theta, chunk_size=chunk, output="dense", **kw)
        np.testing.assert_allclose(to_np(dense), to_np(ref.to_dense()), atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_only_the_projections_of_the_plan_are_kept(backend):
    X, Y, _, _, theta = (to_b(z, backend) for z in problem(1, weighted=False))
    plan = st.sliced_plan(X, Y, theta=theta, reduce="min", ground_cost="euclidean", chunk_size=5)
    assert plan.w.shape[0] == 20 + 15 and plan.costs.shape[0] == L


@pytest.mark.parametrize("backend", BACKENDS)
def test_lifted_distances_return_the_plan_in_chunks(backend):
    X, Y, a, b, _ = (to_b(z, backend) for z in problem(2))
    for name in ("min_swgg", "expected_sliced_transport"):
        f = getattr(st, name)
        rng = np.random.default_rng(0).normal(size=(L, 4))
        theta = to_b(rng / np.linalg.norm(rng, axis=1, keepdims=True), backend)
        value, plan = f(X, Y, a, b, theta=theta, return_plan=True)
        chunked, same = f(X, Y, a, b, theta=theta, return_plan=True, chunk_size=6)
        np.testing.assert_allclose(to_np(chunked), to_np(value), rtol=1e-10)
        np.testing.assert_allclose(to_np(same.to_dense()), to_np(plan.to_dense()), atol=1e-12)


@needs_torch
def test_gradient_of_the_lifted_cost_in_chunks():
    X, Y, a, b, theta = (to_b(z, "torch") for z in problem(3))
    grads = []
    for chunk in (None, 4):
        x = X.clone().requires_grad_(True)
        value, _ = st.lifted_sliced_ot(x, Y, a, b, ground_cost="euclidean", theta=theta, chunk_size=chunk)
        grads.append(torch.autograd.grad(value, x)[0])
    np.testing.assert_allclose(to_np(grads[1]), to_np(grads[0]), rtol=1e-10)


@needs_jax
@pytest.mark.parametrize("kw", [dict(), dict(reduce="min", ground_cost="euclidean")])
def test_plans_in_chunks_inside_jit(kw):
    X, Y, a, b, theta = (to_b(z, "jax") for z in problem(4))
    f = jax.jit(lambda x, t: st.sliced_plan(x, Y, a, b, theta=t, chunk_size=6, **kw).to_dense())
    np.testing.assert_allclose(to_np(f(X, theta)), to_np(st.sliced_plan(X, Y, a, b, theta=theta, **kw).to_dense()), atol=1e-12)


def many(backend, weighted):
    r = np.random.default_rng(5)
    sizes = (20, 12, 20, 15) if weighted else (20, 20, 20, 20)
    Xs = [to_b(r.normal(size=(n, 4)) + 0.3 * i, backend) for i, n in enumerate(sizes)]
    a = [to_b(r.random(n) + 0.1, backend) for n in sizes] if weighted else None
    return Xs, a, to_b(problem(6)[4], backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("kw", [dict(), dict(p=1), dict(split_mean=True), dict(quantile=st.TrimmedQuantile(0.1))])
def test_many_measures_in_chunks(backend, weighted, kw):
    Xs, a, theta = many(backend, weighted)
    for f in (st.pairwise_sliced_wasserstein, st.sliced_wasserstein_kernel):
        other = (Xs[:3], None if a is None else a[:3])
        for Ys, args in ((None, (a,)), (other[0], (a, other[1]))):
            ref = to_np(f(Xs, Ys, *args, theta=theta, **kw))
            for chunk in (1, 7, 100):
                np.testing.assert_allclose(to_np(f(Xs, Ys, *args, theta=theta, chunk_size=chunk, **kw)), ref, atol=1e-7)
    ref = to_np(st.sliced_wasserstein_embedding(Xs, a, theta=theta, n_quantiles=20, **kw))
    for chunk in (1, 7, 100):
        out = st.sliced_wasserstein_embedding(Xs, a, theta=theta, n_quantiles=20, chunk_size=chunk, **kw)
        np.testing.assert_allclose(to_np(out), ref, atol=1e-12)


@needs_torch
def test_gradients_of_many_measures_in_chunks():
    Xs, a, theta = many("torch", True)
    for f in (lambda xs, c: st.sliced_wasserstein_kernel(xs, None, a, theta=theta, chunk_size=c).sum(),
              lambda xs, c: (st.sliced_wasserstein_embedding(xs, a, theta=theta, chunk_size=c) ** 2).sum()):
        grads = []
        for chunk in (None, 5):
            x = Xs[0].clone().requires_grad_(True)
            grads.append(to_np(torch.autograd.grad(f([x, *Xs[1:]], chunk), x)[0]))
        np.testing.assert_allclose(grads[1], grads[0], rtol=1e-9, atol=1e-12)


@needs_jax
def test_many_measures_in_chunks_inside_jit():
    Xs, a, theta = many("jax", True)
    for f in (st.sliced_wasserstein_kernel, st.sliced_wasserstein_embedding):
        args = (Xs, None, a) if f is st.sliced_wasserstein_kernel else (Xs, a)
        ref = to_np(f(*args, theta=theta))
        np.testing.assert_allclose(to_np(jax.jit(lambda t: f(*args, theta=t, chunk_size=6))(theta)), ref, atol=1e-10)
        g = [to_np(jax.grad(lambda t: f(*args, theta=t, chunk_size=c).sum())(theta)) for c in (None, 6)]
        np.testing.assert_allclose(g[1], g[0], atol=1e-10)


def test_errors():
    X, Y, a, b, theta = problem(7)
    with pytest.raises(ValueError, match="chunk_size"):
        st.sliced_plan(X, Y, theta=theta, return_slices=True, chunk_size=4)
    for f in (lambda: st.sliced_plan(X, Y, chunk_size=0), lambda: st.pairwise_sliced_wasserstein([X, Y], chunk_size=0),
              lambda: st.sliced_wasserstein_embedding([X, Y], chunk_size=1.5)):
        with pytest.raises(ValueError, match="chunk_size"):
            f()


@pytest.mark.skipif(not HAS_CUDA, reason="no CUDA")
def test_chunks_need_less_memory_on_the_gpu():
    if torch.cuda.mem_get_info()[0] < 3e9:
        pytest.skip("other programs use the GPU memory")
    r = torch.Generator(device="cuda").manual_seed(0)
    X, Y = (torch.randn(20_000, 8, device="cuda", generator=r) for _ in range(2))
    calls = [lambda c: st.min_swgg(X, Y, n_projections=400, rng=0, return_plan=True, chunk_size=c),
             lambda c: st.pairwise_sliced_wasserstein([X, Y, X + 1], n_projections=400, rng=0, chunk_size=c)]
    for f in calls:
        peaks = []
        for chunk in (None, 25):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            start = torch.cuda.memory_allocated()
            f(chunk)
            peaks.append(torch.cuda.max_memory_allocated() - start)
        assert peaks[1] < 0.3 * peaks[0]


@pytest.mark.parametrize("name", ["SPDLogEuclidean", "SPDLogCholesky"])
def test_matrix_coordinates_are_computed_once_for_all_the_chunks(name, monkeypatch):
    import sliced_transport.projections.manifold as manifold

    A = np.random.default_rng(0).normal(size=(3, 20, 3, 3))
    X, Y, Z = (A @ A.transpose(0, 1, 3, 2) + np.eye(3)).reshape(3, 20, 9)
    P, calls = getattr(st.projections, name)(), []
    options = dict(projection=P, n_projections=12, rng=0)
    want = (st.sliced_cost(X, Y, **options), st.pairwise_sliced_wasserstein([X, Y, Z], **options),
            st.sliced_plan(X, Y, output="dense", **options))
    for function in ("_matrix_function", "_log_cholesky"):
        original = getattr(manifold, function)
        monkeypatch.setattr(manifold, function, lambda *z, f=original: calls.append(1) or f(*z))
    got, counts = [], []
    for call in (lambda: st.sliced_cost(X, Y, chunk_size=3, **options),
                 lambda: st.pairwise_sliced_wasserstein([X, Y, Z], chunk_size=3, **options),
                 lambda: st.sliced_plan(X, Y, output="dense", chunk_size=3, **options)):
        calls.clear()
        got.append(call())
        counts.append(len(calls))
    assert counts == [2, 3, 2]
    for value, expected in zip(got, want):
        np.testing.assert_allclose(value, expected, rtol=1e-10, atol=1e-14)
