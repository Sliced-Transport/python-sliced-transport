# SPDX-License-Identifier: MIT
"""Correctness of the 1D line solver against POT (exact LP and 1D solvers)."""

import numpy as np
import ot
import pytest
from _arrays import BACKENDS, jax, jnp, random_measure, to_np, torch

import sliced_transport as st
from sliced_transport import Convex, Power, quantile, solve_line
from sliced_transport.backends import get_backend
from sliced_transport.solvers.line import _general


def to_backend(x, backend):
    if x is None:
        return None
    if backend == "torch":
        return torch.as_tensor(np.asarray(x), dtype=torch.float64)
    if backend == "jax":
        return jnp.asarray(np.asarray(x, dtype=np.float64))
    return np.asarray(x, dtype=np.float64)


def lp_cost(x, y, a, b, h):
    M = h(x[:, None] - y[None, :])
    return ot.emd2(a, b, M)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("p", [1.0, 1.5, 2.0, 3.0])
@pytest.mark.parametrize("n,m,weighted", [(7, 7, False), (7, 7, True), (5, 9, False), (12, 4, True), (1, 6, True)])
def test_cost_matches_lp(backend, p, n, m, weighted):
    rng = np.random.default_rng(0)
    x, a = random_measure(rng, n, weighted)
    y, b = random_measure(rng, m, weighted)
    ref = lp_cost(x, y, a, b, Power(p))
    aa, bb = (a, b) if weighted else (None, None)
    res = solve_line(to_backend(x, backend), to_backend(y, backend),
                     to_backend(aa, backend), to_backend(bb, backend), cost=p)
    np.testing.assert_allclose(to_np(res.cost), ref, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_general_convex_cost_matches_lp(backend):
    rng = np.random.default_rng(1)
    hs = {
        "pseudo_huber": lambda z: (1 + z * z) ** 0.5 - 1,
        "quartic_plus_abs": lambda z: z ** 4 + abs(z),
        "asymmetric": lambda z: (z * z) * (1.0 + 0.5 * (z > 0)),
    }
    for name, h in hs.items():
        for n, m in [(6, 6), (8, 5)]:
            x, a = random_measure(rng, n, True)
            y, b = random_measure(rng, m, True)
            ref = lp_cost(x, y, a, b, h)
            res = solve_line(to_backend(x, backend), to_backend(y, backend),
                             to_backend(a, backend), to_backend(b, backend), cost=Convex(h, name))
            np.testing.assert_allclose(to_np(res.cost), ref, rtol=1e-10, atol=1e-12, err_msg=name)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("n,m,weighted,ties", [(6, 6, False, False), (6, 6, True, False),
                                               (5, 8, True, False), (9, 9, True, True), (10, 7, False, True)])
def test_plan_is_optimal_coupling(backend, n, m, weighted, ties):
    rng = np.random.default_rng(2)
    x, a = random_measure(rng, n, weighted, ties)
    y, b = random_measure(rng, m, weighted, ties)
    aa, bb = (a, b) if weighted else (None, None)
    res = solve_line(to_backend(x, backend), to_backend(y, backend),
                     to_backend(aa, backend), to_backend(bb, backend), cost=2.0, return_plan=True)
    G = to_np(res.plan.to_dense())
    assert G.shape == (n, m)
    assert (G >= -1e-15).all()
    np.testing.assert_allclose(G.sum(1), a, atol=1e-12)
    np.testing.assert_allclose(G.sum(0), b, atol=1e-12)
    M = (x[:, None] - y[None, :]) ** 2
    np.testing.assert_allclose((G * M).sum(), to_np(res.cost), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose((G * M).sum(), ot.emd2(a, b, M), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_plan_equals_pot_emd_1d(backend):
    rng = np.random.default_rng(3)
    for n, m in [(6, 6), (7, 11)]:
        x, a = random_measure(rng, n, True)
        y, b = random_measure(rng, m, True)
        G_ref = ot.emd_1d(x, y, a, b, metric="sqeuclidean")
        res = solve_line(to_backend(x, backend), to_backend(y, backend),
                         to_backend(a, backend), to_backend(b, backend), cost=2.0, return_plan=True)
        np.testing.assert_allclose(to_np(res.plan.to_dense()), G_ref, atol=1e-12)


def test_uniform_plan_is_permutation():
    rng = np.random.default_rng(4)
    x, y = rng.normal(size=8), rng.normal(size=8)
    res = solve_line(x, y, return_plan=True)
    G = res.plan.to_dense()
    np.testing.assert_allclose(G * 8, ot.emd_1d(x, y) * 8, atol=1e-12)
    assert res.plan.i.shape[-1] == 8


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("p", [1, 2, 3])
def test_batched_matches_pot_wasserstein_1d(backend, p):
    rng = np.random.default_rng(5)
    L, n, m = 13, 20, 31
    U, V = rng.normal(size=(L, n)), rng.normal(size=(L, m)) + 0.3
    a = rng.random(n) + 0.1
    b = rng.random(m) + 0.1
    a, b = a / a.sum(), b / b.sum()
    ref = ot.wasserstein_1d(U.T, V.T, a, b, p=p)
    res = solve_line(to_backend(U, backend), to_backend(V, backend),
                     to_backend(a, backend), to_backend(b, backend), cost=float(p))
    assert to_np(res.cost).shape == (L,)
    np.testing.assert_allclose(to_np(res.cost), ref, rtol=1e-10, atol=1e-12)

    ref_u = ot.wasserstein_1d(U.T, V[:, :n].T, p=p)
    res_u = solve_line(to_backend(U, backend), to_backend(V[:, :n], backend), cost=float(p))
    np.testing.assert_allclose(to_np(res_u.cost), ref_u, rtol=1e-10, atol=1e-12)


def test_batched_plans_have_valid_marginals():
    rng = np.random.default_rng(6)
    L, n, m = 5, 9, 6
    U, V = rng.normal(size=(L, n)), rng.normal(size=(L, m))
    b = rng.random(m) + 0.1
    b /= b.sum()
    res = solve_line(U, V, None, b, return_plan=True)
    G = res.plan.to_dense()
    assert G.shape == (L, n, m)
    np.testing.assert_allclose(G.sum(-1), np.full((L, n), 1 / n), atol=1e-12)
    np.testing.assert_allclose(G.sum(-2), np.broadcast_to(b, (L, m)), atol=1e-12)


def test_fast_path_equals_general_path():
    rng = np.random.default_rng(7)
    U, V = rng.normal(size=(4, 50)), rng.normal(size=(4, 50))
    w = np.full(50, 1 / 50)
    for p in [1, 2, 3.5]:
        fast = solve_line(U, V, cost=p).cost
        general = solve_line(U, V, w, w, cost=p).cost
        np.testing.assert_allclose(fast, general, rtol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("weighted", [False, True])
def test_plan_indexing_selects_batch_rows(backend, weighted):
    rng = np.random.default_rng(8)
    L, n = 5, 9
    m = 7 if weighted else n
    U, V = rng.normal(size=(L, n)), rng.normal(size=(L, m))
    b = rng.random(m) + 0.1 if weighted else None
    B = lambda z: to_backend(z, backend)
    plan = solve_line(B(U), B(V), None, None if b is None else B(b / b.sum()), return_plan=True).plan
    G = to_np(plan.to_dense())
    assert plan.batch_shape == (L,) and len(plan) == L
    for l in range(L):
        assert plan[l].batch_shape == () and plan[l].i.shape == plan.i.shape[1:]
        np.testing.assert_array_equal(to_np(plan[l].to_dense()), G[l])
    np.testing.assert_array_equal(to_np(plan[1:4].to_dense()), G[1:4])
    np.testing.assert_array_equal(to_np(plan[-1].to_dense()), G[-1])
    np.testing.assert_array_equal(np.stack([to_np(p.to_dense()) for p in plan]), G)
    idx = to_backend(np.array([0, 3]), backend)
    idx = idx.long() if backend == "torch" else (idx.astype(int) if backend != "numpy" else idx.astype(int))
    np.testing.assert_array_equal(to_np(plan[idx].to_dense()), G[[0, 3]])
    with pytest.raises(TypeError, match="unbatched"):
        len(plan[0])
    with pytest.raises(IndexError, match="too many indices"):
        plan[0, 0]
    with pytest.raises(IndexError, match="batch rows only"):
        plan[..., 0]


def test_plan_indexing_multi_axis_and_broadcast_weights():
    rng = np.random.default_rng(9)
    U, V = rng.normal(size=(2, 3, 6)), rng.normal(size=(1, 3, 6))
    plan = solve_line(U, V, return_plan=True).plan
    assert plan.batch_shape == (2, 3)
    G = plan.to_dense()
    np.testing.assert_array_equal(plan[1, 2].to_dense(), G[1, 2])
    np.testing.assert_array_equal(plan[:, 1].to_dense(), G[:, 1])
    single = st.Plan1D(plan.i[0], plan.j[0], plan.w[0, 0], 6, 6)
    np.testing.assert_array_equal(single[2].to_dense(), G[0, 2])


@pytest.mark.parametrize("weighted", [False, True])
def test_plan_layout(weighted):
    """Documented COO layout: K = n (uniform, n == m) or n + m, entries in sorted order of u then v."""
    rng = np.random.default_rng(10)
    n, m = 8, (6 if weighted else 8)
    u, v = rng.normal(size=n), rng.normal(size=m)
    b = None
    if weighted:
        b = rng.random(m) + 0.1
        b /= b.sum()
    plan = solve_line(u, v, None, b, return_plan=True).plan
    order_u, order_v = np.argsort(u, kind="stable"), np.argsort(v, kind="stable")
    if not weighted:
        assert plan.i.shape == (n,)
        np.testing.assert_array_equal(plan.i, order_u)
        np.testing.assert_array_equal(plan.j, order_v)
        np.testing.assert_allclose(plan.w, 1 / n)
    else:
        assert plan.i.shape == (n + m,)
        np.testing.assert_array_equal(plan.i[:n], order_u)
        np.testing.assert_array_equal(plan.j[n:], order_v)
        assert (plan.w >= 0).all() and (plan.i < n).all() and (plan.j < m).all()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("n,m", [(45, 15), (15, 45), (7, 5), (1, 6), (6, 1), (12, 8)])
def test_uniform_unequal_path_matches_general(backend, n, m):
    """Uniform n != m uses integer merge ranks; it must equal the float-level merge with explicit weights."""
    rng = np.random.default_rng(n * 100 + m)
    L = 3
    U, V = np.round(rng.normal(size=(L, n)), 1), np.round(rng.normal(size=(L, m)), 1)
    B = lambda z: to_backend(z, backend)
    for p in [1.0, 2.0, 3.0]:
        fast = solve_line(B(U), B(V), cost=p, return_plan=True)
        gen = solve_line(B(U), B(V), B(np.full(n, 1 / n)), B(np.full(m, 1 / m)), cost=p, return_plan=True)
        np.testing.assert_allclose(to_np(fast.cost), to_np(gen.cost), rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(to_np(fast.plan.to_dense()), to_np(gen.plan.to_dense()), atol=1e-15)
        nx = get_backend(U)
        old = _general(nx, U, V, None, None, Power(p), True, nx.int_dtype(32))
        np.testing.assert_array_equal(to_np(fast.plan.i), to_np(old.plan.i))
        np.testing.assert_array_equal(to_np(fast.plan.j), to_np(old.plan.j))
        np.testing.assert_allclose(to_np(fast.plan.w), to_np(old.plan.w), atol=1e-16)
        assert tuple(fast.plan.w.shape) == (L, n + m)
        lp = np.mean([lp_cost(U[l], V[l], np.full(n, 1 / n), np.full(m, 1 / m), Power(p)) for l in range(L)])
        np.testing.assert_allclose(to_np(fast.cost).mean(), lp, rtol=1e-9)
    res = solve_line(B(U[0]), B(V), return_plan=True)
    ref = solve_line(B(np.broadcast_to(U[0], (L, n)).copy()), B(V), return_plan=True)
    np.testing.assert_allclose(to_np(res.plan.to_dense()), to_np(ref.plan.to_dense()), atol=1e-15)


def test_uniform_merge_falls_back_without_wide_ints():
    """Backends without int64 (jax without x64) use the float merge when n m does not fit in int32."""
    from sliced_transport.backends._numpy import NumpyBackend
    from sliced_transport.solvers._common import _integer_levels_fit, _uniform_merge

    class Narrow(NumpyBackend):
        @staticmethod
        def int_dtype(bits):
            if bits == 64:
                raise ValueError("no int64")
            return np.int32

    nx = Narrow()
    assert not _integer_levels_fit(nx, 50000, 50001) and _integer_levels_fit(NumpyBackend(), 50000, 50001)
    assert _integer_levels_fit(nx, 45, 15)
    kb_a, ka_b, da, db = _uniform_merge(nx, 45, 15, np.zeros(1))
    np.testing.assert_array_equal(kb_a, np.minimum((np.arange(1, 46) * 15 - 1) // 45, 14))
    np.testing.assert_allclose(da.sum() + db.sum(), 1.0, rtol=1e-15)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("weighted,m", [(False, 9), (False, 6), (True, 6)])
def test_plan_index_dtype(backend, weighted, m):
    rng = np.random.default_rng(11)
    n = 9
    U, V = rng.normal(size=(3, n)), rng.normal(size=(3, m))
    b = None if not weighted else to_backend(np.full(m, 1 / m), backend)
    B = lambda z: to_backend(z, backend)
    p32 = solve_line(B(U), B(V), None, b, return_plan=True, index_dtype="int32").plan
    p64 = solve_line(B(U), B(V), None, b, return_plan=True).plan
    assert str(p32.i.dtype).endswith("int32") and str(p32.j.dtype).endswith("int32")
    assert str(p64.i.dtype).endswith("int64") and str(p64.j.dtype).endswith("int64")
    np.testing.assert_array_equal(to_np(p32.i), to_np(p64.i))
    np.testing.assert_array_equal(to_np(p32.to_dense()), to_np(p64.to_dense()))
    assert str(st.LineSolver(index_dtype="int64").solve(B(U), B(V), return_plan=True).plan.i.dtype).endswith("int64")
    with pytest.raises(ValueError, match="index_dtype"):
        solve_line(B(U), B(V), return_plan=True, index_dtype="int16")


def test_index_dtype_policy_for_huge_sizes():
    from sliced_transport.backends._numpy import NumpyBackend
    from sliced_transport.solvers._common import _index_dtype

    nx = NumpyBackend()
    assert _index_dtype(nx, None, 5, 5) == np.int64
    assert _index_dtype(nx, None, 5, 2 ** 31) == np.int64
    assert _index_dtype(nx, "int32", 2 ** 31 - 1, 5) == np.int32
    with pytest.raises(ValueError, match="cannot index"):
        _index_dtype(nx, "int32", 2 ** 31, 5)


def test_edge_cases():
    x = np.array([0.3, -1.0, 2.0, 0.3])
    assert solve_line(x, x).cost == 0
    y = np.array([0.0, 1.0, 3.0])
    np.testing.assert_allclose(solve_line([1.0], y, [1.0], [0.2, 0.5, 0.3], cost=1).cost,
                               0.2 * 1 + 0 + 0.3 * 2)
    r1 = solve_line([0.0, 5.0, 1.0], [2.0], [0.5, 0.0, 0.5], [1.0], cost=2).cost
    np.testing.assert_allclose(r1, 0.5 * 4 + 0.5 * 1)
    np.testing.assert_allclose(solve_line([0, 1], [1, 2]).cost, 1.0)
    with pytest.raises(ValueError, match="masses differ"):
        solve_line([0.0, 1.0], [0.0, 1.0], [0.5, 0.5], [0.5, 0.6])
    rng = np.random.default_rng(8)
    u, v = rng.normal(size=10), rng.normal(size=7)
    c = solve_line(u, v).cost
    np.testing.assert_allclose(solve_line(u + 3.0, v + 3.0).cost, c, rtol=1e-12)
    np.testing.assert_allclose(solve_line(v, u).cost, c, rtol=1e-12)


def test_quantile_matches_pot():
    rng = np.random.default_rng(9)
    x = rng.normal(size=15)
    w = rng.random(15)
    w /= w.sum()
    t = np.sort(rng.random(40))
    xs = np.sort(x)
    ref = ot.lp.solver_1d.quantile_function(t, np.cumsum(w[np.argsort(x)]), xs)
    np.testing.assert_allclose(quantile(x, t, w), ref)
    np.testing.assert_allclose(quantile(x, t), ot.lp.solver_1d.quantile_function(t, np.arange(1, 16) / 15, xs))


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_torch_gradients_match_pot():
    rng = np.random.default_rng(10)
    L, n, m = 6, 12, 9
    U = torch.tensor(rng.normal(size=(L, n)), requires_grad=True)
    V = torch.tensor(rng.normal(size=(L, m)), requires_grad=True)
    a = torch.tensor(rng.random(n) + 0.1); a = (a / a.sum()).requires_grad_()
    b = torch.tensor(rng.random(m) + 0.1); b = (b / b.sum()).requires_grad_()
    for p in [1, 2, 3]:
        ours = solve_line(U, V, a, b, cost=float(p)).cost.sum()
        g_ours = torch.autograd.grad(ours, (U, V, a, b))
        ref = ot.wasserstein_1d(U.T, V.T, a, b, p=p).sum()
        g_ref = torch.autograd.grad(ref, (U, V, a, b))
        for go, gr in zip(g_ours, g_ref):
            torch.testing.assert_close(go, gr, rtol=1e-9, atol=1e-12)


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_torch_gradcheck():
    rng = np.random.default_rng(11)
    U = torch.tensor(rng.normal(size=(3, 7)), requires_grad=True)
    V = torch.tensor(rng.normal(size=(3, 5)), requires_grad=True)
    b = torch.tensor(rng.random(5) + 0.1)
    b = b / b.sum()
    for p in [1.5, 2.0, 3.0]:
        assert torch.autograd.gradcheck(lambda u, v: solve_line(u, v, None, b, cost=p).cost, (U, V))
        assert torch.autograd.gradcheck(lambda u, v: solve_line(u, v[:, :5], cost=p).cost,
                                        (U[:, :5].detach().requires_grad_(), V))


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_float32_weighted_precision():
    rng = np.random.default_rng(12)
    n, m = 200_000, 150_000
    x, y = rng.normal(size=n), rng.normal(size=m) + 0.5
    ref = ot.wasserstein_1d(x, y, p=2)
    ours = solve_line(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)).cost
    np.testing.assert_allclose(ours.item(), ref, rtol=1e-4)


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_jax_grad_and_jit():
    rng = np.random.default_rng(13)
    U, V = jnp.asarray(rng.normal(size=(4, 8))), jnp.asarray(rng.normal(size=(4, 6)))
    f = jax.jit(lambda u, v: solve_line(u, v, check_mass=False).cost.sum())
    g = jax.grad(f)(U, V)
    _t = pytest.importorskip("torch")
    Ut = _t.tensor(np.asarray(U), requires_grad=True)
    gt, = _t.autograd.grad(solve_line(Ut, _t.tensor(np.asarray(V))).cost.sum(), Ut)
    np.testing.assert_allclose(np.asarray(g), gt.numpy(), rtol=1e-10)


@pytest.mark.parametrize("backend", [b for b in BACKENDS if b != "numpy"])
def test_backends_agree_with_numpy(backend):
    rng = np.random.default_rng(14)
    U, V = rng.normal(size=(5, 11)), rng.normal(size=(5, 8))
    a = rng.random(11); a /= a.sum()
    b = rng.random(8); b /= b.sum()
    ref = solve_line(U, V, a, b, cost=2.5, return_plan=True)
    res = solve_line(to_backend(U, backend), to_backend(V, backend),
                     to_backend(a, backend), to_backend(b, backend), cost=2.5, return_plan=True)
    np.testing.assert_allclose(to_np(res.cost), ref.cost, rtol=1e-12)
    np.testing.assert_allclose(to_np(res.plan.to_dense()), ref.plan.to_dense(), atol=2e-15)


@pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason="no CUDA")
def test_cuda_matches_cpu():
    rng = np.random.default_rng(15)
    U, V = rng.normal(size=(64, 300)), rng.normal(size=(64, 200))
    b = rng.random(200); b /= b.sum()
    cpu = solve_line(torch.tensor(U), torch.tensor(V), None, torch.tensor(b)).cost
    gpu = solve_line(torch.tensor(U).cuda(), torch.tensor(V).cuda(), None, torch.tensor(b).cuda()).cost
    torch.testing.assert_close(gpu.cpu(), cpu, rtol=1e-12, atol=1e-14)


def test_quantile_refuses_negative_weights():
    with pytest.raises(ValueError, match="nonnegative"):
        quantile(np.arange(3.0), np.array([0.5]), np.array([-0.5, 0.5, 1.0]))
