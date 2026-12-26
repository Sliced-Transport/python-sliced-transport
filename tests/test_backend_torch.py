# SPDX-License-Identifier: MIT
"""Torch backend: correctness vs POT and numpy, autograd, devices, batching, compile/vmap."""

import os
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ot = pytest.importorskip("ot")

from _arrays import needs_cuda
from _arrays import to_np as np_

import sliced_transport as st
from sliced_transport import Convex, Power, quantile, solve_line
from sliced_transport.backends._torch import TorchBackend

HAS_CUDA = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda"] if HAS_CUDA else [])

TORCH_HS = {
    "logcosh": lambda z: torch.log(torch.cosh(z)),
    "softplus_sym": lambda z: torch.nn.functional.softplus(z) + torch.nn.functional.softplus(-z),
    "huber": lambda z: torch.where(z.abs() < 0.5, 0.5 * z * z, 0.5 * (z.abs() - 0.25)),
}


def t64(x, device="cpu"):
    return None if x is None else torch.as_tensor(np.asarray(x, dtype=np.float64), device=device)


def random_problem(rng, n, m, weighted, ties=False, zeros=False):
    x, y = rng.normal(size=n), rng.normal(size=m) + 0.3 * rng.normal()
    if ties:
        x, y = np.round(x, 1), np.round(y, 1)
    a, b = rng.random(n) + 0.05, rng.random(m) + 0.05
    if zeros:
        a[rng.random(n) < 0.3] = 0.0
        b[rng.random(m) < 0.3] = 0.0
        a[rng.integers(n)] += 0.5
        b[rng.integers(m)] += 0.5
    if not weighted:
        a, b = np.ones(n), np.ones(m)
    return x, y, a / a.sum(), b / b.sum()


def check_plan(res, x, y, a, b, M):
    G = np_(res.plan.to_dense())
    assert G.shape == (len(x), len(y))
    assert (G >= -1e-14).all()
    np.testing.assert_allclose(G.sum(1), a, atol=1e-12)
    np.testing.assert_allclose(G.sum(0), b, atol=1e-12)
    np.testing.assert_allclose((G * M).sum(), np_(res.cost), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cost", [1.0, 1.5, 2.0, 3.0] + list(TORCH_HS))
def test_random_sweep_matches_emd2(device, cost):
    rng = np.random.default_rng([40, sum(map(ord, str(cost)))])
    h = Power(cost) if isinstance(cost, float) else Convex(TORCH_HS[cost], cost)
    for trial in range(40):
        n, m = rng.integers(1, 51, size=2)
        weighted = trial % 4 != 0
        if not weighted and trial % 8 == 0:
            m = n
        x, y, a, b = random_problem(rng, n, m, weighted, ties=trial % 3 == 0, zeros=weighted and trial % 5 == 0)
        M = np_(h(t64(x)[:, None] - t64(y)[None, :]))
        ref = ot.emd2(a, b, M)
        aa, bb = (t64(a, device), t64(b, device)) if weighted else (None, None)
        res = solve_line(t64(x, device), t64(y, device), aa, bb, cost=h, return_plan=True)
        assert res.cost.device.type == device and res.plan.i.device.type == device
        np.testing.assert_allclose(np_(res.cost), ref, rtol=1e-10, atol=1e-12, err_msg=f"trial {trial}")
        check_plan(res, x, y, a, b, M)


def assert_same_plan(res, ref, strict):
    """Plans equal as dense couplings; COO indices identical (``strict``) or on non-negligible entries.

    Non-strict: when cumulative weights tie exactly in exact arithmetic, the
    CUDA parallel cumsum may round them differently from a sequential sum,
    which reorders ulp-mass (~1e-16) entries around the tie.
    """
    i, j, w = np_(res.plan.i), np_(res.plan.j), np_(res.plan.w)
    ri, rj, rw = np_(ref.plan.i), np_(ref.plan.j), np_(ref.plan.w)
    atol = 1e-15 if strict else 1e-14
    np.testing.assert_allclose(np_(res.plan.to_dense()), np_(ref.plan.to_dense()), atol=atol)
    keep = slice(None) if strict else (w > 1e-12) & (rw > 1e-12)
    np.testing.assert_allclose(w[keep], rw[keep], atol=atol)
    np.testing.assert_array_equal(i[keep], ri[keep])
    np.testing.assert_array_equal(j[keep], rj[keep])


@pytest.mark.parametrize("device", DEVICES)
def test_random_sweep_equals_numpy_backend(device):
    rng = np.random.default_rng(20)
    for trial in range(60):
        n, m = rng.integers(1, 51, size=2)
        weighted = trial % 3 != 0
        x, y, a, b = random_problem(rng, n, m, weighted, ties=trial % 2 == 0, zeros=trial % 5 == 0)
        p = [1.0, 1.5, 2.0, 3.0][trial % 4]
        aa, bb = (a, b) if weighted else (None, None)
        ref = solve_line(x, y, aa, bb, cost=p, return_plan=True)
        res = solve_line(t64(x, device), t64(y, device), t64(aa, device), t64(bb, device),
                         cost=p, return_plan=True)
        np.testing.assert_allclose(np_(res.cost), ref.cost, rtol=1e-12, atol=1e-15)
        assert_same_plan(res, ref, strict=device == "cpu")


@needs_cuda
def test_cuda_uniform_unequal_sizes_plan_identical_to_numpy():
    rng = np.random.default_rng(32)
    for n, m in [(45, 15), (47, 13), (24, 33), (22, 33), (49, 7)]:
        x, y = rng.normal(size=n), rng.normal(size=m)
        ref = solve_line(x, y, cost=2.0, return_plan=True)
        res = solve_line(t64(x, "cuda"), t64(y, "cuda"), cost=2.0, return_plan=True)
        assert_same_plan(res, ref, strict=True)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("p", [1, 1.5, 2, 3])
@pytest.mark.parametrize("uniform", [False, True])
def test_value_and_grads_match_pot_torch(device, p, uniform):
    rng = np.random.default_rng(21)
    L, n, m = 7, 15, (15 if uniform else 11)
    U = t64(rng.normal(size=(L, n)), device).requires_grad_()
    V = t64(rng.normal(size=(L, m)) + 0.2, device).requires_grad_()
    if uniform:
        ours = solve_line(U, V, cost=float(p)).cost
        ref = ot.wasserstein_1d(U.T, V.T, p=p)
        inputs = (U, V)
    else:
        a = t64(rng.random(n) + 0.1, device)
        b = t64(rng.random(m) + 0.1, device)
        a = (a / a.sum()).requires_grad_()
        b = (b / b.sum()).requires_grad_()
        ours = solve_line(U, V, a, b, cost=float(p)).cost
        ref = ot.wasserstein_1d(U.T, V.T, a, b, p=p)
        inputs = (U, V, a, b)
    torch.testing.assert_close(ours, ref, rtol=1e-10, atol=1e-12)
    w = t64(rng.random(L), device)
    g_ours = torch.autograd.grad((ours * w).sum(), inputs)
    g_ref = torch.autograd.grad((ref * w).sum(), inputs)
    for k, (go, gr) in enumerate(zip(g_ours, g_ref)):
        assert go.device.type == device
        if k >= 2:
            go, gr = go - go.mean(), gr - gr.mean()
        torch.testing.assert_close(go, gr, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("p", [1.5, 2.0, 3.0])
def test_gradcheck_positions_and_weights(p):
    rng = np.random.default_rng(22)
    U = t64(rng.normal(size=(3, 6))).requires_grad_()
    V = t64(rng.normal(size=(3, 4))).requires_grad_()
    wa = t64(rng.random(6) + 0.2).requires_grad_()
    wb = t64(rng.random(4) + 0.2).requires_grad_()
    WA = t64(rng.random((3, 6)) + 0.2).requires_grad_()

    def f(u, v, wa, wb, cost=p):
        return solve_line(u, v, wa / wa.sum(-1, keepdim=True), wb / wb.sum(-1, keepdim=True), cost=cost).cost

    assert torch.autograd.gradcheck(f, (U, V, wa, wb))
    assert torch.autograd.gradcheck(f, (U, V, WA, wb))
    assert torch.autograd.gradcheck(lambda u, v, wa, wb: f(u, v, wa, wb, TORCH_HS["logcosh"]), (U, V, wa, wb))
    V6 = t64(rng.normal(size=(3, 6))).requires_grad_()
    assert torch.autograd.gradcheck(lambda u, v: solve_line(u, v, cost=p).cost, (U, V6))
    assert torch.autograd.gradcheck(lambda u, v: solve_line(u, v, cost=p).cost, (U, V))


def test_plan_weights_carry_no_grad():
    rng = np.random.default_rng(23)
    U = t64(rng.normal(size=(2, 5))).requires_grad_()
    V = t64(rng.normal(size=(2, 7))).requires_grad_()
    b = t64(np.full(7, 1 / 7)).requires_grad_()
    for res in (solve_line(U, V, None, b, return_plan=True), solve_line(U, V[:, :5], return_plan=True)):
        assert res.cost.requires_grad
        assert not res.plan.w.requires_grad
        assert not res.plan.i.is_floating_point() and not res.plan.j.is_floating_point()
        assert not res.plan.to_dense().requires_grad


@needs_cuda
@pytest.mark.parametrize("weighted", [False, True])
def test_cuda_matches_cpu_cost_and_plan(weighted):
    rng = np.random.default_rng(24)
    L, n = 16, 300
    m = n if not weighted else 211
    U, V = np.round(rng.normal(size=(L, n)), 2), np.round(rng.normal(size=(L, m)), 2)
    a, b = (rng.random(n), rng.random(m)) if weighted else (None, None)
    if weighted:
        a, b = a / a.sum(), b / b.sum()
    out = {}
    for dev in ("cpu", "cuda"):
        out[dev] = solve_line(t64(U, dev), t64(V, dev), t64(a, dev), t64(b, dev), cost=2.5, return_plan=True)
    cpu, gpu = out["cpu"], out["cuda"]
    torch.testing.assert_close(gpu.cost.cpu(), cpu.cost, rtol=1e-12, atol=1e-12)
    assert_same_plan(gpu, cpu, strict=not weighted)


@needs_cuda
def test_float32_on_gpu():
    rng = np.random.default_rng(25)
    L, n, m = 32, 5000, 3000
    U, V = rng.normal(size=(L, n)), rng.normal(size=(L, m)) + 0.5
    b = rng.random(m) + 0.1
    b /= b.sum()
    ref = ot.wasserstein_1d(U.T, V.T, None, b, p=2)
    Ut = torch.tensor(U, dtype=torch.float32, device="cuda").requires_grad_()
    Vt = torch.tensor(V, dtype=torch.float32, device="cuda")
    for bb in (torch.tensor(b, dtype=torch.float32, device="cuda"), b):
        nx = TorchBackend()
        res = solve_line(Ut, Vt, None, nx.asarray(bb, like=Ut), cost=2.0, return_plan=True)
        assert res.cost.dtype == torch.float32 and res.cost.device.type == "cuda"
        assert res.plan.w.dtype == torch.float32
        np.testing.assert_allclose(np_(res.cost), ref, rtol=1e-4)
    g, = torch.autograd.grad(res.cost.sum(), Ut)
    assert g.dtype == torch.float32 and torch.isfinite(g).all()
    ref_u = ot.wasserstein_1d(U[:, :m].T, V.T, p=2)
    np.testing.assert_allclose(np_(solve_line(Ut[:, :m], Vt).cost), ref_u, rtol=1e-5)


@needs_cuda
def test_no_host_sync_on_cuda():
    rng = np.random.default_rng(26)
    U = torch.tensor(rng.normal(size=(8, 50)), device="cuda", requires_grad=True)
    V = torch.tensor(rng.normal(size=(8, 40)), device="cuda", requires_grad=True)
    b = torch.full((40,), 1 / 40, dtype=torch.float64, device="cuda")
    solve_line(U, V, None, b)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for args in ((U, V, None, b), (U, U.detach() + 1, None, None)):
            res = solve_line(*args, return_plan=True)
            res.cost.sum().backward()
            res.plan.to_dense()
    finally:
        torch.cuda.set_sync_debug_mode(0)


@needs_cuda
def test_weights_moved_to_input_device():
    U = torch.randn(4, 6, dtype=torch.float64, device="cuda")
    V = torch.randn(4, 5, dtype=torch.float64, device="cuda")
    b_cpu = torch.tensor([0.1, 0.2, 0.3, 0.2, 0.2], dtype=torch.float64)
    ref = solve_line(U.cpu(), V.cpu(), None, b_cpu).cost
    res = solve_line(U, V, None, b_cpu).cost
    assert res.device.type == "cuda"
    torch.testing.assert_close(res.cpu(), ref, rtol=1e-12, atol=1e-14)
    nx = TorchBackend()
    for w in ([0.1, 0.2, 0.3, 0.2, 0.2], np.array([0.1, 0.2, 0.3, 0.2, 0.2])):
        wt = nx.asarray(w, like=U)
        assert wt.device == U.device and wt.dtype == torch.float64


def test_asarray_keeps_list_precision():
    nx = TorchBackend()
    w = nx.asarray([0.1, 0.7], like=torch.zeros(1, dtype=torch.float64))
    assert w.dtype == torch.float64 and w[0].item() == 0.1


@pytest.mark.parametrize("device", DEVICES)
def test_numpy_weights_with_torch_points(device):
    U = torch.randn(3, 5, dtype=torch.float64, device=device)
    V = torch.randn(3, 4, dtype=torch.float64, device=device)
    b = [0.1, 0.2, 0.3, 0.4]
    res = solve_line(U, V, np.full(5, 0.2), b).cost
    assert res.device.type == device
    ref = solve_line(np_(U), np_(V), np.full(5, 0.2), b).cost
    np.testing.assert_allclose(np_(res), ref, rtol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("wshape", ["shared", "per_slice", "mixed"])
def test_batched_weights_match_per_slice_loop(device, wshape):
    rng = np.random.default_rng(27)
    L, n, m = 6, 9, 13
    U, V = rng.normal(size=(L, n)), rng.normal(size=(L, m))
    A, B = rng.random((L, n)) + 0.1, rng.random((L, m)) + 0.1
    A, B = A / A.sum(-1, keepdims=True), B / B.sum(-1, keepdims=True)
    if wshape == "shared":
        A, B = A[0], B[0]
    elif wshape == "mixed":
        A = A[0]
    res = solve_line(t64(U, device), t64(V, device), t64(A, device), t64(B, device), cost=1.5, return_plan=True)
    assert res.cost.shape == (L,)
    G = np_(res.plan.to_dense())
    assert G.shape == (L, n, m)
    for l in range(L):
        al, bl = np.broadcast_to(A, (L, n))[l], np.broadcast_to(B, (L, m))[l]
        M = np.abs(U[l][:, None] - V[l][None, :]) ** 1.5
        np.testing.assert_allclose(np_(res.cost[l]), ot.emd2(al, bl, M), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(G[l].sum(1), al, atol=1e-12)
        np.testing.assert_allclose(G[l].sum(0), bl, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_broadcast_batch_axes_and_dense_plans(device):
    rng = np.random.default_rng(28)
    u = t64(rng.normal(size=(1, 3, 8)), device)
    v = t64(rng.normal(size=(2, 1, 8)), device)
    for b in (None, t64(np.full(8, 1 / 8), device)):
        res = solve_line(u, v, None, b, cost=2.0, return_plan=True)
        assert res.cost.shape == (2, 3)
        G = res.plan.to_dense()
        assert G.shape == (2, 3, 8, 8) and G.device.type == device
        ref = ot.wasserstein_1d(np_(u.expand(2, 3, 8)).reshape(6, 8).T, np_(v.expand(2, 3, 8)).reshape(6, 8).T, p=2)
        np.testing.assert_allclose(np_(res.cost).ravel(), ref, rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(G.sum(-1), torch.full((2, 3, 8), 1 / 8, dtype=G.dtype, device=G.device))


@needs_cuda
def test_quantile_cuda_matches_numpy():
    rng = np.random.default_rng(29)
    x, w, t = rng.normal(size=(4, 20)), rng.random(20), np.sort(rng.random(30))
    w /= w.sum()
    for xx, tt in ((x, t), (x[0], t)):
        ref = quantile(xx, tt, w)
        got = quantile(t64(xx, "cuda"), t64(tt, "cuda"), t64(w, "cuda"))
        assert got.device.type == "cuda"
        np.testing.assert_array_equal(np_(got), ref)


@pytest.mark.parametrize("device", DEVICES)
def test_merge_ranks_equals_stable_merge(device):
    rng = np.random.default_rng(30)
    nx = TorchBackend()
    for _ in range(20):
        n, m = rng.integers(1, 30, size=2)
        ca = np.sort(np.round(rng.random((3, n)), 1), -1)
        cb = np.sort(np.round(rng.random((3, m)), 1), -1)
        kb_a, ka_b = nx.merge_ranks(t64(ca, device), t64(cb, device))
        order = np.argsort(np.concatenate([ca, cb], -1), -1, kind="stable")
        pos = np.argsort(order, -1)
        np.testing.assert_array_equal(np_(kb_a), pos[:, :n] - np.arange(n))
        np.testing.assert_array_equal(np_(ka_b), pos[:, n:] - np.arange(m))


def test_vmap_smoke():
    rng = np.random.default_rng(31)
    U, V = t64(rng.normal(size=(5, 9))), t64(rng.normal(size=(5, 7)))
    b = t64(rng.random(7) + 0.1)
    b = b / b.sum()
    for f, args in ((lambda u, v: solve_line(u, v, cost=2.0).cost, (U, V[:, :7].repeat(1, 2)[:, :9])),
                    (lambda u, v: solve_line(u, v, None, b, cost=3.0).cost, (U, V))):
        torch.testing.assert_close(torch.func.vmap(f)(*args), f(*args), rtol=1e-12, atol=1e-14)
    g = torch.func.vmap(torch.func.grad(lambda u, v: solve_line(u, v, None, b).cost))(U, V)
    Ur = U.clone().requires_grad_()
    g_ref, = torch.autograd.grad(solve_line(Ur, V, None, b).cost.sum(), Ur)
    torch.testing.assert_close(g, g_ref, rtol=1e-12, atol=1e-14)


def _dynamo_supported():
    try:
        torch._dynamo.eval_frame.check_if_dynamo_supported()
    except RuntimeError:
        return False
    return True


needs_compile = pytest.mark.skipif(not _dynamo_supported(), reason="torch.compile is not supported here")
needs_fullgraph = pytest.mark.skipif(torch.__version__.startswith("2.1."),
                                     reason="the compiler of PyTorch 2.1 breaks the graph")


def _compile_or_skip(run, backend):
    """``run()``, or a skip if this machine lacks the compiler of the backend."""
    try:
        return run()
    except Exception as e:
        msg = str(e)
        no_headers = "CppCompileError" in msg and "file not found" in msg
        if no_headers or any(s in msg for s in ("triton", "Compiler: cl", "not supported on Windows", "C++ compiler")):
            pytest.skip(f"torch.compile backend {backend!r} unavailable: {msg.splitlines()[0][:120]}")
        raise


@needs_compile
@needs_fullgraph
@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("path", [
    "uniform",
    "weighted",
])
def test_compile_smoke(backend, path):
    torch._dynamo.reset()
    device = "cuda" if HAS_CUDA else "cpu"
    U = torch.randn(4, 16, dtype=torch.float64, device=device)
    V = torch.randn(4, 16 if path == "uniform" else 12, dtype=torch.float64, device=device)
    b = None if path == "uniform" else torch.full((12,), 1 / 12, dtype=torch.float64, device=device)
    f = lambda u, v: solve_line(u, v, None, b, cost=2.0).cost
    compiled = torch.compile(f, backend=backend, fullgraph=True)
    torch.testing.assert_close(_compile_or_skip(lambda: compiled(U, V), backend), f(U, V), rtol=1e-12, atol=1e-14)


@needs_compile
@needs_fullgraph
def test_dense_plans_can_be_compiled():
    """The dense plan is filled in place, except where torch.compile traces the call."""
    x, y = torch.randn(2, 9, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    theta = torch.eye(3, dtype=torch.float64)

    def f(x, y):
        return st.sliced_plan(x, y, theta=theta).to_dense() + st.sliced_plan(x, y, theta=theta, output="dense")

    torch.testing.assert_close(torch.compile(f, backend="eager", fullgraph=True)(x, y), f(x, y))


def test_line_solver_class_uses_torch():
    s = st.LineSolver(cost=2.0)
    u, v = torch.randn(3, 5, dtype=torch.float64), torch.randn(3, 5, dtype=torch.float64)
    np.testing.assert_allclose(np_(s.solve(u, v).cost), ot.wasserstein_1d(np_(u).T, np_(v).T, p=2), rtol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("side", ["left", "right"])
def test_searchsorted_side_matches_numpy(device, side):
    rng = np.random.default_rng(90)
    nx = TorchBackend()
    for s_batch, v_batch in [((5,), (5,)), ((), (4,)), ((3, 1), (1, 2)), ((3,), ())]:
        s = np.sort(np.round(rng.random(s_batch + (30,)), 1), axis=-1)
        v = np.round(rng.random(v_batch + (20,)), 1)
        out = nx.searchsorted(t64(s, device), t64(v, device), side=side)
        assert out.device.type == device and out.dtype == torch.int64
        batch = np.broadcast_shapes(s.shape[:-1], v.shape[:-1])
        S = np.broadcast_to(s, batch + (30,)).reshape(-1, 30)
        V = np.broadcast_to(v, batch + (20,)).reshape(-1, 20)
        ref = np.stack([np.searchsorted(S[r], V[r], side=side) for r in range(len(S))])
        np.testing.assert_array_equal(np_(out).reshape(-1, 20), ref)


@pytest.mark.parametrize("device", DEVICES)
def test_where_floor_fori_loop_finfo_eps(device):
    nx = TorchBackend()
    x = t64([[-1.5, -0.0, 0.3, 2.0]], device)
    np.testing.assert_array_equal(np_(nx.where(x > 0, x, -x)), np.abs(np_(x)))
    np.testing.assert_array_equal(np_(nx.where(x > 0, 1.0, x)), [[-1.5, -0.0, 1.0, 1.0]])
    np.testing.assert_array_equal(np_(nx.floor(x)), [[-2.0, -0.0, 0.0, 2.0]])
    lo, hi = nx.fori_loop(3, lambda i, s: (s[0] + i, s[1] * 2), (x, x))
    np.testing.assert_array_equal(np_(lo), np_(x) + 3)
    np.testing.assert_array_equal(np_(hi), np_(x) * 8)
    assert nx.finfo_eps(x) == 2.0 ** -52 and nx.finfo_eps(x.float()) == 2.0 ** -23
    y = x.clone().requires_grad_()
    g, = torch.autograd.grad(nx.fori_loop(2, lambda i, s: nx.where(s > 0, s * 3, s), y).sum(), y)
    np.testing.assert_array_equal(np_(g), [[1.0, 1.0, 9.0, 9.0]])


@pytest.mark.parametrize("device", DEVICES)
def test_rng_normal_seeds_devices_dtype(device):
    nx = TorchBackend()
    like = torch.zeros(1, dtype=torch.float64, device=device)
    a = nx.rng_normal(3, (4, 5), like)
    assert a.shape == (4, 5) and a.dtype == torch.float64 and a.device.type == device
    np.testing.assert_array_equal(np_(a), np_(nx.rng_normal(3, (4, 5), like.cpu())))
    g = torch.Generator(device=device).manual_seed(7)
    b = nx.rng_normal(g, (3,), like)
    assert b.device.type == device
    np.testing.assert_array_equal(np_(b), np_(nx.rng_normal(torch.Generator(device=device).manual_seed(7), (3,), like)))
    assert nx.rng_normal(None, (2,), like.float()).dtype == torch.float32
    with pytest.raises(TypeError):
        nx.rng_normal("seed", (2,), like)


@pytest.mark.parametrize("device", DEVICES)
def test_qr_ops_match_numpy(device):
    from sliced_transport.backends._numpy import NumpyBackend

    nx, nnx = TorchBackend(), NumpyBackend()
    rng = np.random.default_rng(5)
    Z = rng.normal(size=(7, 6, 3))
    np.testing.assert_allclose(np_(nx.qr(t64(Z, device))), nnx.qr(Z), atol=1e-13)
    x = rng.normal(size=(2, 5))
    for op in ["atan2", "exp", "argmax", "arccos", "softmax"]:
        args = (x, -x) if op == "atan2" else (np.tanh(x),) if op == "arccos" else (x,)
        out = getattr(nx, op)(*[t64(z, device) for z in args])
        np.testing.assert_allclose(np_(out), getattr(nnx, op)(*args), rtol=1e-15, err_msg=op)
    X = rng.normal(size=(4, 3))
    idx = np.array([[3, 0], [1, 1]])
    Xt = t64(X, device).requires_grad_()
    rows = nx.take_rows(Xt, torch.as_tensor(idx, device=device))
    np.testing.assert_array_equal(np_(rows), X[idx])
    g, = torch.autograd.grad(rows.sum(), Xt)
    np.testing.assert_array_equal(np_(g)[:, 0], [1, 2, 0, 1])
    key, w = nx.coalesce(torch.tensor([5, 2, 5, 9, 2], device=device),
                         t64([1.0, 2.0, 3.0, 4.0, 0.5], device))
    np.testing.assert_array_equal(np_(key), [2, 5, 9])
    np.testing.assert_array_equal(np_(w), [2.5, 4.0, 4.0])


@pytest.mark.parametrize("device", DEVICES)
def test_log_logsumexp_amax_finfo_tiny(device):
    from sliced_transport.backends._numpy import NumpyBackend

    nx, nnx = TorchBackend(), NumpyBackend()
    x = np.array([[0.5, -1.0, 2.0], [-np.inf, 3.0, -np.inf], [-np.inf, -np.inf, -np.inf]])
    xt = t64(x, device)
    for op in ["logsumexp", "amax"]:
        out = getattr(nx, op)(xt)
        assert out.device.type == device
        np.testing.assert_allclose(np_(out), getattr(nnx, op)(x), rtol=1e-15, err_msg=op)
    np.testing.assert_array_equal(np_(nx.log(t64([0.0, 1.0], device))), [-np.inf, 0.0])
    assert nx.finfo_tiny(xt) == np.finfo(np.float64).tiny
    assert nx.finfo_tiny(xt.float()) == float(np.finfo(np.float32).tiny)
    y = t64(x[:2], device).requires_grad_()
    g, = torch.autograd.grad(nx.logsumexp(y).sum(), y)
    np.testing.assert_allclose(np_(g), nnx.softmax(x[:2]), rtol=1e-15)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_scatter_add_rows_matches_numpy(device, idx_dtype):
    from sliced_transport.backends._numpy import NumpyBackend

    nx, nnx = TorchBackend(), NumpyBackend()
    rng = np.random.default_rng(51)
    idx = rng.integers(0, 6, 40)
    for vals in (rng.normal(size=40), rng.normal(size=(40, 3))):
        Vt = t64(vals, device).requires_grad_()
        out = nx.scatter_add_rows(7, torch.as_tensor(idx, device=device, dtype=idx_dtype), Vt)
        assert out.device.type == device and out.shape == (7,) + vals.shape[1:]
        np.testing.assert_allclose(np_(out), nnx.scatter_add_rows(7, idx, vals), rtol=1e-14, atol=1e-15)
        g, = torch.autograd.grad((out * torch.arange(7.0, dtype=out.dtype, device=device).reshape(
            (7,) + (1,) * (out.dim() - 1))).sum(), Vt)
        np.testing.assert_array_equal(np_(g), np.broadcast_to(idx.reshape((40,) + (1,) * (vals.ndim - 1)), vals.shape))


@pytest.mark.parametrize("device", DEVICES)
def test_int_dtype_and_int32_indices(device):
    nx = TorchBackend()
    assert nx.int_dtype(32) == torch.int32 and nx.int_dtype(64) == torch.int64
    x = t64(np.arange(10.0).reshape(2, 5), device)
    i32 = torch.tensor([[4, 0], [1, 1]], dtype=torch.int32, device=device)
    np.testing.assert_array_equal(np_(nx.take(x, i32)), [[4.0, 0.0], [6.0, 6.0]])
    np.testing.assert_array_equal(np_(nx.take(x, i32[:1])), [[4.0, 0.0], [9.0, 5.0]])
    from sliced_transport.backends._numpy import NumpyBackend

    i = np.array([[2, 0, 2], [1, 1, 0]])
    j = np.array([[3, 3, 3], [0, 2, 0]])
    w = np.arange(6.0).reshape(2, 3)
    out = nx.scatter_add_2d((2, 3, 4), torch.as_tensor(i, dtype=torch.int32, device=device),
                            torch.as_tensor(j, dtype=torch.int32, device=device), t64(w, device))
    np.testing.assert_array_equal(np_(out), NumpyBackend().scatter_add_2d((2, 3, 4), i, j, w))


@pytest.mark.parametrize("device", DEVICES)
def test_uniform_plans_do_not_materialize_weights(device):
    U = torch.randn(6, 50, dtype=torch.float64, device=device)
    for V in (torch.randn(6, 50, dtype=torch.float64, device=device),
              torch.randn(6, 30, dtype=torch.float64, device=device)):
        plan = solve_line(U, V, return_plan=True).plan
        assert plan.w.stride(0) == 0
        assert plan.i.dtype == torch.int64 and plan.j.dtype == torch.int64
        G = plan.to_dense()
        torch.testing.assert_close(G.sum(-1), torch.full((6, 50), 1 / 50, dtype=torch.float64, device=device))
        torch.testing.assert_close(G.sum(-2), torch.full((6, V.shape[1]), 1 / V.shape[1], dtype=torch.float64,
                                                         device=device))


@needs_compile
@needs_fullgraph
def test_first_call_can_be_compiled():
    """The torch backend is set up while torch.compile traces the call."""
    code = ("import torch, sliced_transport as st\n"
            "x, y, theta = torch.rand(9, 3), torch.rand(9, 3), torch.eye(3)\n"
            "f = lambda x, y: st.sliced_wasserstein(x, y, theta=theta)\n"
            "value = torch.compile(f, backend='aot_eager', fullgraph=True)(x, y)\n"
            "assert torch.isclose(value, f(x, y))")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    run = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-2000:]


@needs_compile
@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("name", ["sliced_wasserstein", "min_swgg", "spherical_sliced_wasserstein"])
def test_compiled_distances(name, backend):
    """Forward and backward of torch.compile agree with eager mode."""
    x, y = torch.as_tensor(np.random.default_rng(0).normal(size=(2, 40, 3)), dtype=torch.float32)
    x, y = torch.nn.functional.normalize(x), torch.nn.functional.normalize(y)
    frames = name.startswith("spherical")
    sampler = st.SphereToCircle().default_sampler() if frames else st.SphereIID()
    theta = sampler.sample(8, 3, rng=0, like=x)
    f = lambda x, y: getattr(st, name)(x, y, theta=theta)

    def value_and_gradient(g):
        z = x.clone().requires_grad_()
        value = g(z, y)
        value.backward()
        return value.detach(), z.grad

    compiled = torch.compile(f, backend=backend)
    out = _compile_or_skip(lambda: value_and_gradient(compiled), backend)
    torch.testing.assert_close(out, value_and_gradient(f), rtol=1e-5, atol=1e-6)


def test_autocast_keeps_the_precision():
    X, Y = (torch.randn(200, 8, generator=torch.Generator().manual_seed(i)) + 100 for i in range(2))
    images = X[:4, :].reshape(4, 1, 2, 4), Y[:4, :].reshape(4, 1, 2, 4)
    calls = [lambda: st.sliced_wasserstein(X, Y, rng=0), lambda: st.optimal_sliced_wasserstein(X, Y, rng=0),
             lambda: st.convolution_sliced_wasserstein(*images, rng=0),
             lambda: st.nonlinear.nonlinear_osw(X, Y, max_iter=5, rng=0).value]
    for call in calls:
        expected = call()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert torch.equal(call(), expected)


def test_the_nonlinear_map_keeps_the_precision_in_autocast():
    """The network of a result, or one trained alone, has the same outputs, also for points in half precision."""
    X, Y = torch.randn(60, 5), torch.randn(50, 5) + 1
    maps = [st.nonlinear.nonlinear_osw(X, Y, model=model, max_iter=5, rng=0).model for model in ("net", "dist")]
    maps += [st.nonlinear.LipschitzNet(5, 3), st.nonlinear.DistanceToPoint(5, 3)]
    for f in maps:
        with torch.no_grad():
            expected, half = f(X), f(X.bfloat16().float())
            with torch.autocast("cpu", dtype=torch.bfloat16):
                assert torch.equal(f(X), expected) and torch.equal(f(X.bfloat16()), half)


class Cloud(torch.Tensor):
    """A tensor class of a user."""


@pytest.mark.parametrize("grad", [False, True])
@pytest.mark.parametrize("name", ["sliced_wasserstein", "min_swgg", "energy_based_sliced_wasserstein", "sliced_plan",
                                  "sliced_partial_ot", "unbalanced_sliced_ot", "sliced_gromov_wasserstein"])
def test_subclasses_of_tensors(name, grad):
    options = {"sliced_partial_ot": {"n_matched": 10}, "unbalanced_sliced_ot": {"reg_m": 1.0}}.get(name, {})
    X, Y = (torch.randn(20, 3, generator=torch.Generator().manual_seed(i)) for i in range(2))
    results = []
    for kind in (torch.Tensor, Cloud):
        x, y = X.clone().as_subclass(kind).requires_grad_(grad), Y.clone().as_subclass(kind)
        value = getattr(st, name)(x, y, rng=0, **options)
        value = value.to_dense() if name == "sliced_plan" else value
        assert isinstance(value, torch.Tensor)
        if grad and value.requires_grad:
            value.sum().backward()
        results += [(value.detach().as_subclass(torch.Tensor), x.grad)]
    (value, gradient), (expected, usual) = results
    assert torch.equal(value, expected) and (gradient is None) == (usual is None)
    assert usual is None or torch.equal(torch.as_tensor(gradient), torch.as_tensor(usual))


@needs_fullgraph
def test_chunks_with_gradients_can_be_compiled():
    x, y = torch.randn(30, 3, dtype=torch.float64), torch.randn(25, 3, dtype=torch.float64)
    theta = st.SphereIID().sample(20, 3, rng=0, like=x)
    f = lambda x: st.sliced_cost(x, y, theta=theta, chunk_size=8)
    grads = []
    for g in (f, torch.compile(f, backend="aot_eager", fullgraph=True)):
        z = x.clone().requires_grad_()
        grads += torch.autograd.grad(g(z), z)
    torch.testing.assert_close(*grads)


def test_half_precision_points():
    X, Y = torch.randn(40, 3), torch.randn(30, 3) + 1
    value = st.nonlinear.nonlinear_osw(X.half(), Y.half(), max_iter=5).value
    assert value.dtype == torch.float32 and value > 0
    mixture = st.GaussianMixture(torch.full((3,), 1 / 3).half(), X[:3].half(), torch.eye(3).expand(3, 3, 3).half())
    assert mixture.means.dtype == torch.float32


def test_tensors_made_in_inference_mode_can_be_used_in_a_loss():
    """A stream, a map or projection parameters prepared in inference mode have no gradient but may meet one."""
    X, Y = torch.randn(30, 3, dtype=torch.float64), torch.randn(25, 3, dtype=torch.float64) + 1
    with torch.inference_mode():
        theta = st.SphereIID().sample(10, 3, rng=0, like=Y)
        stream = st.SlicedStream(3, rng=0, like=Y).update(Y)
    for loss in (lambda x, t: st.sliced_cost(x, Y, theta=t), lambda x, t: st.stream_sliced_cost(x, stream)):
        x = X.clone().requires_grad_()
        loss(x, theta).backward()
        assert x.grad.abs().sum() > 0
    x, z = X.clone().requires_grad_(), X.clone().requires_grad_()
    st.sliced_cost(x, Y, theta=theta).backward()
    st.sliced_cost(z, Y, theta=theta.clone()).backward()
    assert torch.equal(x.grad, z.grad)


@needs_fullgraph
def test_compiled_functions_do_not_share_their_limit():
    """torch.compile keeps 8 versions per code object: the wrappers of two functions must not count together."""
    x, y = torch.randn(2, 9, 3, dtype=torch.float64)
    theta = torch.nn.functional.normalize(torch.randn(6, 3, dtype=torch.float64), dim=1)
    for f in (st.sliced_wasserstein, st.sliced_cost):
        for reduce in ("mean", "max", "min", "softmax", "softmin"):
            value = torch.compile(f, backend="eager", fullgraph=True)(x, y, reduce=reduce, theta=theta)
            torch.testing.assert_close(value, f(x, y, reduce=reduce, theta=theta))
