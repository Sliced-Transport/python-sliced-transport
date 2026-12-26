# SPDX-License-Identifier: MIT
"""NumPy backend: vectorized ops, correctness vs POT, input handling, torch agreement."""

import numpy as np
import ot
import pytest
from _arrays import random_measure, torch

from sliced_transport import Convex, Power, quantile, solve_line
from sliced_transport.backends._numpy import NumpyBackend as nx

P_VALUES = [1.0, 1.5, 2.0, 3.0]
CONVEX_H = {
    "pseudo_huber": lambda z: np.sqrt(1 + z * z) - 1,
    "logcosh": lambda z: np.log(np.cosh(z)),
    "asymmetric": lambda z: z * z * (1.0 + 0.5 * (z > 0)),
}


def random_case(seed):
    """One random problem: sizes 1..50, weighted/uniform, ties, zero weights."""
    rng = np.random.default_rng(seed)
    n, m = rng.integers(1, 51, size=2)
    weighted = bool(rng.random() < 0.6)
    ties = bool(rng.random() < 0.3)
    zeros = weighted and bool(rng.random() < 0.3)
    x, a = random_measure(rng, n, weighted, ties, zeros)
    y, b = random_measure(rng, m, weighted, ties, zeros)
    return x, y, a, b, weighted


def lp(x, y, a, b, h):
    return ot.emd2(a, b, h(x[:, None] - y[None, :]), numItermax=10**7)


@pytest.mark.parametrize("case", ["continuous", "rounded", "few_values", "int", "float32_strided", "nan_zero", "n1"])
def test_sort_is_exactly_stable(case):
    rng = np.random.default_rng(11)
    x = {
        "continuous": lambda: rng.normal(size=(50, 300)),
        "rounded": lambda: np.round(rng.normal(size=(50, 300)), 1),
        "few_values": lambda: rng.integers(0, 3, size=(4, 5, 70)).astype(float),
        "int": lambda: rng.integers(0, 4, size=(6, 90)),
        "float32_strided": lambda: np.round(rng.normal(size=(3, 200)), 0).astype(np.float32)[:, ::-2],
        "nan_zero": lambda: np.array([[0.0, -0.0, np.nan, 1.0, np.nan, -0.0, 0.0, np.nan],
                                      [np.nan, 2.0, 0.0, np.nan, -0.0, 2.0, 1.0, 1.0]]),
        "n1": lambda: rng.normal(size=(7, 1)),
    }[case]()
    xs, idx = nx.sort(x)
    ref = np.argsort(x, axis=-1, kind="stable")
    np.testing.assert_array_equal(idx, ref)
    xs_ref = np.take_along_axis(x, ref, axis=-1)
    np.testing.assert_array_equal(xs, xs_ref)
    np.testing.assert_array_equal(np.signbit(xs), np.signbit(xs_ref))
    assert xs.dtype == x.dtype


def test_searchsorted_matches_row_loop():
    rng = np.random.default_rng(0)
    for s_batch, v_batch in [((), (7,)), ((4, 3), (4, 3)), ((4, 1), (1, 5)), ((1,), (6,)), ((3,), ())]:
        s = np.sort(np.round(rng.normal(size=s_batch + (20,)), 1), axis=-1)
        v = np.round(rng.normal(size=v_batch + (9,)), 1)
        v[..., :3] = s[(0,) * len(s_batch)][[0, 5, 19]]
        out = nx.searchsorted(s, v)
        batch = np.broadcast_shapes(s.shape[:-1], v.shape[:-1])
        S = np.broadcast_to(s, batch + (20,)).reshape(-1, 20)
        V = np.broadcast_to(v, batch + (9,)).reshape(-1, 9)
        ref = np.stack([np.searchsorted(S[r], V[r], side="left") for r in range(len(S))])
        assert out.shape == batch + (9,) and out.dtype == np.int64
        np.testing.assert_array_equal(out.reshape(-1, 9), ref)


def test_searchsorted_mixed_dtype_and_edges():
    s = np.array([[0.0, 1.0, 1.0, 2.0], [-1.0, -1.0, 3.0, 3.0]])
    v = np.array([[1.0, -5.0, 9.0], [3.0, -1.0, 0.0]], dtype=np.float32)
    np.testing.assert_array_equal(nx.searchsorted(s, v), [[1, 0, 4], [2, 0, 2]])


def test_scatter_add_2d_matches_add_at():
    rng = np.random.default_rng(1)
    L, n, m, K = 6, 5, 4, 30
    i, j = rng.integers(0, n, (L, K)), rng.integers(0, m, (L, K))
    for w in [rng.random((L, K)), rng.random(K).astype(np.float32)]:
        out = nx.scatter_add_2d((L, n, m), i, j, w)
        ref = np.zeros((L, n, m))
        wb = np.broadcast_to(w, (L, K))
        for r in range(L):
            np.add.at(ref[r], (i[r], j[r]), wb[r])
        assert out.dtype == w.dtype
        np.testing.assert_allclose(out, ref, rtol=1e-6 if w.dtype == np.float32 else 1e-15)
    with pytest.raises(IndexError):
        nx.scatter_add_2d((2, 3), np.array([3]), np.array([0]), np.array([1.0]))


@pytest.mark.parametrize("seed", range(40))
def test_cost_sweep_vs_lp_and_emd2_1d(seed):
    x, y, a, b, weighted = random_case(seed)
    aa, bb = (a, b) if weighted else (None, None)
    for p in P_VALUES:
        ours = solve_line(x, y, aa, bb, cost=p).cost
        np.testing.assert_allclose(ours, lp(x, y, a, b, Power(p)), rtol=1e-9, atol=1e-12)
        ref1d = ot.emd2_1d(x, y, a, b, metric="minkowski", p=p)
        np.testing.assert_allclose(ours, ref1d, rtol=1e-10, atol=1e-12)
    for name, h in CONVEX_H.items():
        ours = solve_line(x, y, aa, bb, cost=Convex(h, name)).cost
        np.testing.assert_allclose(ours, lp(x, y, a, b, h), rtol=1e-9, atol=1e-12, err_msg=name)


@pytest.mark.parametrize("seed", range(40))
def test_plan_sweep_marginals_and_optimality(seed):
    x, y, a, b, weighted = random_case(seed)
    aa, bb = (a, b) if weighted else (None, None)
    p = P_VALUES[seed % 4]
    res = solve_line(x, y, aa, bb, cost=p, return_plan=True)
    G = res.plan.to_dense()
    assert G.shape == (len(x), len(y))
    assert (G >= 0).all()
    np.testing.assert_allclose(G.sum(1), a, atol=1e-12)
    np.testing.assert_allclose(G.sum(0), b, atol=1e-12)
    M = np.abs(x[:, None] - y[None, :]) ** p
    np.testing.assert_allclose((G * M).sum(), res.cost, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose((G * M).sum(), ot.emd2(a, b, M, numItermax=10**7), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("seed", range(20))
def test_plan_equals_pot_emd_1d_when_unique(seed):
    rng = np.random.default_rng(100 + seed)
    n, m = rng.integers(1, 51, size=2)
    weighted = seed % 2 == 0
    x, a = random_measure(rng, n, weighted)
    y, b = random_measure(rng, m, weighted)
    aa, bb = (a, b) if weighted else (None, None)
    res = solve_line(x, y, aa, bb, cost=2.0, return_plan=True)
    np.testing.assert_allclose(res.plan.to_dense(), ot.emd_1d(x, y, a, b), atol=1e-12)


@pytest.mark.parametrize("p", [1, 2, 3])
@pytest.mark.parametrize("weights", ["shared", "per_slice", "mixed", "uniform"])
def test_batched_vs_wasserstein_1d(p, weights):
    rng = np.random.default_rng(p)
    L, n, m = 17, 23, 31
    U, V = rng.normal(size=(L, n)), rng.normal(size=(L, m)) + 0.2
    a = rng.random((L, n)) + 0.1
    b = rng.random((L, m)) + 0.1
    a /= a.sum(-1, keepdims=True)
    b /= b.sum(-1, keepdims=True)
    if weights == "shared":
        a, b = a[0], b[0]
    elif weights == "mixed":
        a = a[0]
    elif weights == "uniform":
        a = b = None
    res = solve_line(U, V, a, b, cost=float(p)).cost
    assert res.shape == (L,)
    if a is None:
        ref = ot.wasserstein_1d(U.T, V.T, p=p)
    elif a.ndim == 1 and b.ndim == 1:
        ref = ot.wasserstein_1d(U.T, V.T, a, b, p=p)
    else:
        aL, bL = np.broadcast_to(a, (L, n)), np.broadcast_to(b, (L, m))
        ref = np.array([ot.wasserstein_1d(U[l], V[l], aL[l], bL[l], p=p) for l in range(L)])
    np.testing.assert_allclose(res, ref, rtol=1e-10, atol=1e-12)


def test_batched_plans_multi_axis_and_broadcast():
    rng = np.random.default_rng(2)
    U = rng.normal(size=(2, 3, 9))
    V = rng.normal(size=(3, 6))
    b = rng.random((3, 6)) + 0.1
    b /= b.sum(-1, keepdims=True)
    res = solve_line(U, V, None, b, cost=2.0, return_plan=True)
    G = res.plan.to_dense()
    assert res.cost.shape == (2, 3) and G.shape == (2, 3, 9, 6)
    np.testing.assert_allclose(G.sum(-1), np.full((2, 3, 9), 1 / 9), atol=1e-12)
    np.testing.assert_allclose(G.sum(-2), np.broadcast_to(b, (2, 3, 6)), atol=1e-12)
    for s in range(2):
        for l in range(3):
            np.testing.assert_allclose(res.cost[s, l], ot.emd2_1d(U[s, l], V[l], None, b[l]), rtol=1e-10)


def test_batched_uniform_plan_is_batch_of_permutations():
    rng = np.random.default_rng(3)
    U, V = rng.normal(size=(4, 10)), rng.normal(size=(4, 10))
    G = solve_line(U, V, return_plan=True).plan.to_dense()
    for l in range(4):
        np.testing.assert_allclose(G[l], ot.emd_1d(U[l], V[l]), atol=1e-15)


@pytest.mark.parametrize("seed", range(10))
def test_quantile_vs_pot(seed):
    rng = np.random.default_rng(200 + seed)
    n = int(rng.integers(1, 51))
    x, w = random_measure(rng, n, True, ties=seed % 2 == 1, zeros=seed % 3 == 0)
    t = np.concatenate([[0.0, 1.0], rng.random(30), np.cumsum(w[np.argsort(x, kind="stable")])[:-1]])
    xs = np.sort(x)
    order = np.argsort(x, kind="stable")
    order = order[w[order] > 0]
    ref = ot.lp.solver_1d.quantile_function(t, np.cumsum(w[order]), x[order])
    np.testing.assert_allclose(quantile(x, t, w), ref)
    ref_u = ot.lp.solver_1d.quantile_function(t, np.arange(1, n + 1) / n, xs)
    np.testing.assert_allclose(quantile(x, t), ref_u)


@pytest.mark.parametrize("wshape", ["shared", "per_slice", "none"])
def test_batched_quantile_vs_pot(wshape):
    rng = np.random.default_rng(4)
    L, n, k = 7, 25, 40
    X = np.round(rng.normal(size=(L, n)), 1)
    W = rng.random((L, n)) + 0.1
    W /= W.sum(-1, keepdims=True)
    w = {"shared": W[0], "per_slice": W, "none": None}[wshape]
    t = np.sort(rng.random((L, k)), axis=-1)
    out = quantile(X, t, w)
    assert out.shape == (L, k)
    WL = np.full((L, n), 1 / n) if w is None else np.broadcast_to(w, (L, n))
    for l in range(L):
        o = np.argsort(X[l], kind="stable")
        ref = ot.lp.solver_1d.quantile_function(t[l], np.cumsum(WL[l][o]), X[l][o])
        np.testing.assert_allclose(out[l], ref)
    np.testing.assert_allclose(quantile(X, t[0], w), np.stack([quantile(X[l], t[0], None if w is None else WL[l])
                                                               for l in range(L)]))


def test_float32_input_keeps_dtype_and_accuracy():
    rng = np.random.default_rng(5)
    U, V = rng.normal(size=(8, 300)), rng.normal(size=(8, 200)) + 0.5
    b = rng.random(200) + 0.1
    b /= b.sum()
    U32, V32 = U.astype(np.float32), V.astype(np.float32)
    V32e = np.concatenate([V32, V32[:, :100]], axis=-1)
    for args in [(U32, V32e), (U32, V32), (U32, V32, None, b)]:
        res = solve_line(*args, return_plan=True)
        assert res.cost.dtype == np.float32 and res.plan.w.dtype == np.float32
        ref = solve_line(*(None if z is None else z.astype(np.float64) for z in args)).cost
        np.testing.assert_allclose(res.cost, ref, rtol=1e-5)
    assert quantile(U32, np.linspace(0, 1, 5)).dtype == np.float32


def test_float32_large_weighted_precision():
    rng = np.random.default_rng(6)
    n, m = 200_000, 150_000
    x, y = rng.normal(size=n), rng.normal(size=m) + 0.5
    ours = solve_line(x.astype(np.float32), y.astype(np.float32)).cost
    assert ours.dtype == np.float32
    np.testing.assert_allclose(ours, ot.wasserstein_1d(x, y, p=2), rtol=1e-4)


def test_strided_list_and_integer_inputs():
    rng = np.random.default_rng(7)
    big_u, big_v = rng.normal(size=(6, 40)), rng.normal(size=(30, 8))
    a = rng.random(40) + 0.1
    U = big_u[::2, ::2]
    V = big_v[::-2].T[:3]
    aw = a[::2] / a[::2].sum()
    assert not U.flags.c_contiguous and not V.flags.c_contiguous
    res = solve_line(U, V, aw, None, cost=1.5, return_plan=True)
    ref = solve_line(np.ascontiguousarray(U), np.ascontiguousarray(V), aw.copy(), None, cost=1.5, return_plan=True)
    np.testing.assert_array_equal(res.cost, ref.cost)
    np.testing.assert_array_equal(res.plan.i, ref.plan.i)
    np.testing.assert_array_equal(res.plan.j, ref.plan.j)
    np.testing.assert_allclose(solve_line(U.tolist(), V.tolist(), aw.tolist()).cost,
                               solve_line(U, V, aw).cost, rtol=1e-15)
    xi, yi = np.array([3, 0, 1, 7]), np.array([2, 2, 5])
    res = solve_line(xi, yi, [1, 1, 1, 1], [1, 2, 1], cost=2)
    assert res.cost.dtype == np.float64
    np.testing.assert_allclose(res.cost, lp(xi.astype(float), yi.astype(float), np.full(4, .25), np.array([.25, .5, .25]),
                                            Power(2)) * 4)
    np.testing.assert_allclose(quantile([3, 1, 2], [0.2, 0.5, 1.0]), [1.0, 2.0, 3.0])


def test_error_cases():
    with pytest.raises(ValueError, match="masses differ"):
        solve_line([0.0, 1.0], [0.0, 1.0], [0.5, 0.5], [0.5, 0.6])
    with pytest.raises(ValueError, match="masses differ"):
        solve_line([0.0, 1.0], [0.0, 1.0, 2.0], [0.7, 0.7])
    with pytest.raises(ValueError, match="masses differ"):
        solve_line(np.zeros((2, 2)), np.zeros((2, 2)), [[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.4]])
    with pytest.raises(ValueError, match="3 weights for 2 points"):
        solve_line([0.0, 1.0], [0.0, 1.0], [0.2, 0.3, 0.5])
    with pytest.raises(ValueError, match="1 weights for 3 points"):
        solve_line([0.0, 1.0], [0.0, 1.0, 2.0], None, [1.0])
    with pytest.raises(ValueError, match="p must be finite and >= 1"):
        solve_line([0.0], [1.0], cost=0.5)
    solve_line([0.0, 1.0], [0.0, 1.0], [0.5, 0.5], [0.5, 0.6], check_mass=False)


def _torch(x):
    return None if x is None else torch.as_tensor(np.asarray(x), dtype=torch.float64)


@pytest.mark.skipif(torch is None, reason="torch not installed")
@pytest.mark.parametrize("seed", range(30))
def test_torch_cpu_agreement(seed):
    x, y, a, b, weighted = random_case(seed)
    rng = np.random.default_rng(seed)
    L = int(rng.integers(1, 5))
    U = np.stack([x] + [rng.permutation(x) + rng.normal() for _ in range(L - 1)])
    V = np.stack([y] + [rng.permutation(y) for _ in range(L - 1)])
    aa, bb = (a, b) if weighted else (None, None)
    cost = P_VALUES[seed % 4] if seed % 5 else Convex(CONVEX_H["logcosh"], "logcosh")
    if seed % 5 == 0:
        cost_t = Convex(lambda z: torch.log(torch.cosh(z)), "logcosh")
    else:
        cost_t = cost
    ref = solve_line(U, V, aa, bb, cost=cost, return_plan=True)
    res = solve_line(_torch(U), _torch(V), _torch(aa), _torch(bb), cost=cost_t, return_plan=True)
    np.testing.assert_allclose(res.cost.numpy(), ref.cost, rtol=1e-12, atol=1e-14)
    np.testing.assert_array_equal(res.plan.i.numpy(), ref.plan.i)
    np.testing.assert_array_equal(res.plan.j.numpy(), ref.plan.j)
    np.testing.assert_allclose(res.plan.w.numpy(), ref.plan.w, rtol=0, atol=1e-15)
    np.testing.assert_allclose(res.plan.to_dense().numpy(), ref.plan.to_dense(), rtol=0, atol=1e-15)
    t = np.linspace(0, 1, 17)
    np.testing.assert_array_equal(quantile(_torch(U), _torch(t), _torch(aa)).numpy(), quantile(U, t, aa))


@pytest.mark.parametrize("side", ["left", "right"])
def test_searchsorted_side_matches_row_loop(side):
    rng = np.random.default_rng(90)
    for s_batch, v_batch, n, k in [((50,), (50,), 10, 7), ((6,), (6,), 200, 150), ((), (5,), 30, 40),
                                   ((4, 1), (1, 3), 12, 9), ((3,), (), 40, 60)]:
        s = np.sort(np.round(rng.random(s_batch + (n,)), 1), axis=-1)
        v = np.round(rng.random(v_batch + (k,)), 1)
        out = nx.searchsorted(s, v, side=side)
        batch = np.broadcast_shapes(s.shape[:-1], v.shape[:-1])
        S = np.broadcast_to(s, batch + (n,)).reshape(-1, n)
        V = np.broadcast_to(v, batch + (k,)).reshape(-1, k)
        ref = np.stack([np.searchsorted(S[r], V[r], side=side) for r in range(len(S))])
        assert out.shape == batch + (k,) and out.dtype == np.int64
        np.testing.assert_array_equal(out.reshape(-1, k), ref)
    with pytest.raises(ValueError, match="side"):
        nx.searchsorted(s, v, side="middle")


def test_where_floor_fori_loop_finfo_eps():
    x = np.array([[-1.5, -0.0, 0.3, 2.0]])
    np.testing.assert_array_equal(nx.where(x > 0, x, -x), np.abs(x))
    np.testing.assert_array_equal(nx.where(x > 0, 1.0, x), [[-1.5, -0.0, 1.0, 1.0]])
    np.testing.assert_array_equal(nx.floor(x), [[-2.0, -0.0, 0.0, 2.0]])
    assert nx.fori_loop(5, lambda i, s: (s[0] + i, s[1] * 2), (0, 1)) == (10, 32)
    assert nx.fori_loop(0, lambda i, s: s + 1, 7) == 7
    assert nx.finfo_eps(x) == 2.0 ** -52 and nx.finfo_eps(x.astype(np.float32)) == 2.0 ** -23


def test_rng_normal_seeds_and_dtype():
    like = np.zeros(1, dtype=np.float32)
    a = nx.rng_normal(3, (4, 5), like)
    assert a.shape == (4, 5) and a.dtype == np.float32
    np.testing.assert_array_equal(a, nx.rng_normal(3, (4, 5), like))
    drawn = nx.rng_normal(np.random.default_rng(3), (4, 5), like)
    np.testing.assert_array_equal(drawn, np.random.default_rng(3).standard_normal((4, 5)).astype(np.float32))
    assert abs(drawn - a).min() > 0
    assert nx.rng_normal(None, (2,), np.zeros(1)).dtype == np.float64
    with pytest.raises(TypeError):
        nx.rng_normal("seed", (2,), like)


def test_qr_positive_diagonal_orthonormal():
    rng = np.random.default_rng(5)
    Z = rng.normal(size=(7, 6, 3))
    Q = nx.qr(Z)
    assert Q.shape == (7, 6, 3)
    np.testing.assert_allclose(np.swapaxes(Q, -1, -2) @ Q, np.broadcast_to(np.eye(3), (7, 3, 3)), atol=1e-14)
    R = np.swapaxes(Q, -1, -2) @ Z
    assert (np.diagonal(R, axis1=-2, axis2=-1) > 0).all()
    np.testing.assert_allclose(np.tril(R, -1), 0, atol=1e-13)


def test_elementwise_argmax_take_rows_coalesce():
    x = np.array([[0.5, -1.0, 2.0], [3.0, 3.0, 0.0]])
    np.testing.assert_array_equal(nx.atan2(x, -x), np.arctan2(x, -x))
    np.testing.assert_array_equal(nx.arccos(x / 3), np.arccos(x / 3))
    np.testing.assert_array_equal(nx.exp(x), np.exp(x))
    np.testing.assert_array_equal(nx.argmax(x), [2, 0])
    sm = nx.softmax(np.array([[1000.0, 1000.0, -np.inf], [0.0, np.log(3.0), 0.0]]))
    np.testing.assert_allclose(sm, [[0.5, 0.5, 0.0], [0.2, 0.6, 0.2]], rtol=1e-15)
    X = np.arange(12.0).reshape(4, 3)
    idx = np.array([[3, 0], [1, 1]])
    np.testing.assert_array_equal(nx.take_rows(X, idx), X[idx])
    key, w = nx.coalesce(np.array([5, 2, 5, 9, 2]), np.array([1.0, 2.0, 3.0, 4.0, 0.5]))
    np.testing.assert_array_equal(key, [2, 5, 9])
    np.testing.assert_array_equal(w, [2.5, 4.0, 4.0])


def test_log_logsumexp_amax_finfo_tiny():
    x = np.array([[0.5, -1.0, 2.0], [-np.inf, 3.0, -np.inf], [-np.inf, -np.inf, -np.inf]])
    with np.errstate(divide="raise"):
        np.testing.assert_allclose(nx.log(np.array([0.0, 1.0, np.e])), [-np.inf, 0.0, 1.0], rtol=1e-14)
    ref = [np.log(np.exp(x[0]).sum()), 3.0, -np.inf]
    np.testing.assert_allclose(nx.logsumexp(x), ref, rtol=1e-14)
    np.testing.assert_allclose(nx.logsumexp(np.array([1000.0, 1000.0])), 1000.0 + np.log(2.0), rtol=1e-14)
    np.testing.assert_array_equal(nx.amax(x), [2.0, 3.0, -np.inf])
    assert nx.finfo_tiny(x) == np.finfo(np.float64).tiny
    assert nx.finfo_tiny(x.astype(np.float32)) == float(np.finfo(np.float32).tiny)


@pytest.mark.parametrize("idx_dtype", [np.int32, np.int64])
def test_scatter_add_rows(idx_dtype):
    rng = np.random.default_rng(50)
    idx = rng.integers(0, 6, 40).astype(idx_dtype)
    for vals in (rng.normal(size=40), rng.normal(size=(40, 3)), rng.normal(size=(40, 2, 2)).astype(np.float32)):
        ref = np.zeros((7,) + vals.shape[1:])
        np.add.at(ref, idx, vals.astype(np.float64))
        out = nx.scatter_add_rows(7, idx, vals)
        assert out.shape == ref.shape and out.dtype == vals.dtype
        np.testing.assert_allclose(out, ref, rtol=1e-6 if vals.dtype == np.float32 else 1e-14, atol=1e-6)
    with pytest.raises(IndexError):
        nx.scatter_add_rows(3, np.array([5]), np.array([1.0]))


def test_int_dtype():
    assert nx.int_dtype(32) == np.int32 and nx.int_dtype(64) == np.int64
    x = np.arange(5.0)
    np.testing.assert_array_equal(nx.take(x, np.array([4, 0], dtype=np.int32)), [4.0, 0.0])
