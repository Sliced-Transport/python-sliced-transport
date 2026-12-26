# SPDX-License-Identifier: MIT
"""chunk_size: sliced costs computed chunk by chunk of theta.

Chunked results equal the unchunked ones (to the rounding of the projection
matmul) for every reducer, lifted costs, circle projections, frames and
batches; gradients agree (torch checkpointing, jax.checkpoint inside
lax.map); a CUDA smoke test checks that the peak memory is bounded.
"""

import numpy as np
import pytest
from _arrays import BACKENDS, jax, jnp, needs_cuda, needs_jax, needs_torch, to_b, to_np, torch

import sliced_transport as st
from sliced_transport import SphereIID, SphereToCircle, StiefelIID

L = 23


def problem(seed, batch=(), n=20, m=15, d=4, weighted=True, sphere=False, frames=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=batch + (n, d))
    Y = rng.normal(size=batch + (m, d)) * 0.8 + 0.3
    if sphere:
        X /= np.linalg.norm(X, axis=-1, keepdims=True)
        Y /= np.linalg.norm(Y, axis=-1, keepdims=True)
    a = b = None
    if weighted:
        a, b = rng.random(batch + (n,)) + 0.1, rng.random(batch + (m,)) + 0.1
        a, b = a / a.sum(-1, keepdims=True), b / b.sum(-1, keepdims=True)
    if sphere:
        theta = StiefelIID(2).sample(L, d, rng=seed, like=X)
    elif frames:
        theta = StiefelIID(frames).sample(L, d, rng=seed, like=X)
    else:
        theta = SphereIID().sample(L, d, rng=seed, like=X)
    return X, Y, a, b, theta


CASES = [dict(), dict(reduce="max"), dict(reduce="min"), dict(reduce="softmax"), dict(reduce=st.Softmin(0.3)),
         dict(ground_cost="euclidean"), dict(ground_cost="euclidean", reduce="max"), dict(ground_cost="euclidean", reduce="softmax"),
         dict(sphere=True), dict(sphere=True, ground_cost="sphere_geodesic", reduce="min"), dict(frames=2),
         dict(batch=(3,)), dict(batch=(2, 1), reduce="softmax", ground_cost="euclidean"), dict(weighted=False)]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", range(len(CASES)))
def test_chunked_equals_unchunked(backend, case):
    kw = dict(CASES[case])
    pk = {k: kw.pop(k) for k in ["batch", "sphere", "frames", "weighted"] if k in kw}
    X, Y, a, b, theta = problem(case, **pk)
    if pk.get("sphere"):
        kw["projection"] = SphereToCircle()
    B = lambda z: to_b(z, backend)
    ref = st.sliced_cost_details(B(X), B(Y), B(a), B(b), theta=B(theta), **kw)
    for chunk in [1, 4, 7, L, 100]:
        out = st.sliced_cost_details(B(X), B(Y), B(a), B(b), theta=B(theta), chunk_size=chunk, **kw)
        for field in ["value", "costs", "slice_weights"]:
            np.testing.assert_allclose(to_np(getattr(out, field)), to_np(getattr(ref, field)), rtol=1e-12, atol=1e-15,
                                       err_msg=f"{field} chunk={chunk}")
        assert to_np(out.theta).shape == theta.shape
    sw = st.sliced_wasserstein(B(X), B(Y), B(a), B(b), theta=B(theta), chunk_size=5,
                               **{k: v for k, v in kw.items() if k != "ground_cost"})
    np.testing.assert_allclose(to_np(sw), to_np(st.sliced_wasserstein(
        B(X), B(Y), B(a), B(b), theta=B(theta), **{k: v for k, v in kw.items() if k != "ground_cost"})), rtol=1e-12)


def test_chunked_sampling_uses_the_same_theta():
    X, Y, a, b, _ = problem(30)
    r1 = st.sliced_cost_details(X, Y, a, b, n_projections=50, rng=4)
    r2 = st.sliced_cost_details(X, Y, a, b, n_projections=50, rng=4, chunk_size=8)
    np.testing.assert_array_equal(r1.theta, r2.theta)
    np.testing.assert_allclose(r1.costs, r2.costs, rtol=1e-13)
    np.testing.assert_allclose(r1.value, r2.value, rtol=1e-13)


def test_chunk_size_validation():
    X, Y, _, _, theta = problem(31)
    for bad in [0, -3, 2.5, True, "4"]:
        with pytest.raises(ValueError, match="chunk_size"):
            st.sliced_cost(X, Y, theta=theta, chunk_size=bad)
    np.testing.assert_allclose(st.sliced_cost(X, Y, theta=theta, chunk_size=np.int64(4)),
                               st.sliced_cost(X, Y, theta=theta), rtol=1e-13)


@needs_torch
@pytest.mark.parametrize("kw", [dict(), dict(reduce="softmax"), dict(ground_cost="euclidean", reduce="max"),
                                dict(sphere=True)])
def test_torch_chunked_gradients(kw):
    kw = dict(kw)
    sphere = kw.pop("sphere", False)
    if sphere:
        kw["projection"] = SphereToCircle()
    X, Y, a, b, theta = problem(32, batch=(2,), sphere=sphere)
    grads = []
    for chunk in [None, 6]:
        Xt, Tt = torch.as_tensor(X).requires_grad_(), torch.as_tensor(theta).requires_grad_()
        at = torch.as_tensor(a).requires_grad_()
        out = st.sliced_cost(Xt, torch.as_tensor(Y), at, torch.as_tensor(b), theta=Tt, chunk_size=chunk, **kw)
        grads.append(torch.autograd.grad(out.sum(), (Xt, Tt, at), allow_unused=True))
    for g0, g1 in zip(*grads):
        if g0 is None:
            assert g1 is None
            continue
        np.testing.assert_allclose(to_np(g1), to_np(g0), rtol=1e-11, atol=1e-14)


@needs_torch
def test_torch_chunked_gradcheck_and_func_transforms():
    X, Y, a, b, theta = problem(33, n=7, m=5, d=3)
    Y_, a_, b_, T_ = (torch.as_tensor(z) for z in (Y, a, b, theta[:5, :3]))
    torch.autograd.gradcheck(lambda x: st.sliced_cost(x, Y_, a_, b_, theta=T_, chunk_size=2, reduce="softmax"),
                             (torch.as_tensor(X).requires_grad_(),))
    Xs = torch.as_tensor(np.random.default_rng(0).normal(size=(3, 7, 3)))
    vm = torch.func.vmap(lambda x: st.sliced_cost(x, Y_, theta=T_, chunk_size=2))(Xs)
    np.testing.assert_allclose(to_np(vm), to_np(st.sliced_cost(Xs, Y_, theta=T_)), rtol=1e-13)
    g = torch.func.grad(lambda x: st.sliced_cost(x, Y_, theta=T_, chunk_size=2))(Xs[0])
    x0 = Xs[0].clone().requires_grad_()
    g_ref, = torch.autograd.grad(st.sliced_cost(x0, Y_, theta=T_), x0)
    np.testing.assert_allclose(to_np(g), to_np(g_ref), rtol=1e-12, atol=1e-15)


@needs_jax
@pytest.mark.parametrize("kw", [dict(), dict(reduce="max"), dict(ground_cost="euclidean", reduce="softmax"),
                                dict(sphere=True)])
def test_jax_chunked_jit_grad_vmap(kw):
    kw = dict(kw)
    sphere = kw.pop("sphere", False)
    if sphere:
        kw["projection"] = SphereToCircle()
    X, Y, a, b, theta = problem(34, batch=(2,), sphere=sphere)
    J = jnp.asarray

    def f(x, t, chunk):
        return st.sliced_cost(x, J(Y), J(a), J(b), theta=t, chunk_size=chunk, **kw).sum()

    ref = f(J(X), J(theta), None)
    for chunk in [4, 23]:
        np.testing.assert_allclose(jax.jit(f, static_argnums=2)(J(X), J(theta), chunk), ref, rtol=1e-12)
        g = jax.jit(jax.grad(f, argnums=(0, 1)), static_argnums=2)(J(X), J(theta), chunk)
        g0 = jax.grad(f, argnums=(0, 1))(J(X), J(theta), None)
        for u, v in zip(g, g0):
            np.testing.assert_allclose(u, v, rtol=1e-11, atol=1e-14)
    vm = jax.vmap(lambda x, y: st.sliced_cost(x, y, theta=J(theta), chunk_size=5, **kw))(J(X), J(Y))
    np.testing.assert_allclose(vm, st.sliced_cost(J(X), J(Y), theta=J(theta), **kw), rtol=1e-12)
    k = jax.random.key(0)
    r = jax.jit(lambda x, key: st.sliced_cost_details(x, J(Y), n_projections=10, rng=key, chunk_size=3,
                                                      projection=kw.get("projection")))(J(X), k)
    assert r.costs.shape == (2, 10)


@needs_cuda
@pytest.mark.parametrize("backward", [False, True])
def test_cuda_chunked_peak_memory_is_bounded(backward):
    """Smoke test: chunking lowers the peak memory by about L / chunk_size."""
    if torch.cuda.mem_get_info()[0] < 3e9:
        pytest.skip("other programs use the GPU memory")
    rng = np.random.default_rng(35)
    n, m, d, Lbig = 20000, 15000, 3, 512
    X = torch.as_tensor(rng.normal(size=(n, d)), device="cuda")
    Y = torch.as_tensor(rng.normal(size=(m, d)), device="cuda")
    theta = SphereIID().sample(Lbig, d, rng=0, like=X)
    values, peaks = [], []
    for chunk in [None, 32]:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        Xg = X.clone().requires_grad_(backward)
        with torch.set_grad_enabled(backward):
            out = st.sliced_cost(Xg, Y, theta=theta, chunk_size=chunk)
            if backward:
                out.backward()
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated() - base)
        values.append(out.item())
        del Xg, out
    np.testing.assert_allclose(values[1], values[0], rtol=1e-12)
    projected = Lbig * (n + m) * 8
    assert peaks[0] > projected
    assert peaks[1] < peaks[0] / 4, peaks


@pytest.mark.parametrize("call", [
    lambda X, Y, **kw: st.sliced_partial_ot(X, Y, n_matched=2, **kw),
    lambda X, Y, **kw: st.sliced_unbalanced_ot(X, Y, reg_m=1.0, **kw),
    lambda X, Y, **kw: st.lifted_partial_ot(X, Y, n_matched=2, **kw)[0],
    lambda X, Y, **kw: st.sliced_cost(X, Y, quantile=st.KMeansQuantile(2), **kw),
    lambda X, Y, **kw: st.pairwise_sliced_wasserstein([X, Y], quantile=st.KMeansQuantile(2), **kw)[0, 1],
], ids=["partial", "unbalanced", "lifted partial", "k-means", "pairwise"])
def test_chunks_in_jax_with_a_solver_that_reads_the_values(call):
    """The chunks of JAX run in jax.lax.map, which hides the values: these solvers need another loop."""
    jnp = pytest.importorskip("jax.numpy")
    X, Y = np.random.default_rng(0).normal(size=(2, 5, 2))
    theta = st.SphereIID().sample(5, 2, rng=0, like=X)
    chunks = call(jnp.asarray(X), jnp.asarray(Y[:4]), theta=jnp.asarray(theta), chunk_size=2)
    np.testing.assert_allclose(float(chunks), float(call(X, Y[:4], theta=theta)), rtol=1e-5)


@pytest.mark.parametrize("changed", ["points", "weights"])
def test_a_change_in_place_before_backward_gives_no_wrong_gradient(changed):
    torch = pytest.importorskip("torch")
    X, Y = torch.randn(30, 3, requires_grad=True), torch.randn(20, 3)
    a, b = torch.rand(30), torch.rand(20)
    a, b, options = a / a.sum(), b / b.sum(), dict(n_projections=8, chunk_size=4, rng=0)
    errors = 0
    for call in (lambda: st.sliced_cost(X, Y, a, b, **options),
                 lambda: st.sliced_cost(X, Y, a, b, cost=1, **options),
                 lambda: st.expected_sliced_transport(X, Y, a, b, **options),
                 lambda: st.pairwise_sliced_wasserstein([X, Y], a=[a, b], p=1, **options).sum()):
        want, = torch.autograd.grad(call(), X)
        buffer = Y if changed == "points" else b
        old, loss = buffer.clone(), call()
        buffer.copy_(buffer.flip(0))
        try:
            got, = torch.autograd.grad(loss, X)
            torch.testing.assert_close(got, want)
        except RuntimeError as error:
            assert "changed in place before backward" in str(error)
            errors += 1
        buffer.copy_(old)
    assert errors >= 2
