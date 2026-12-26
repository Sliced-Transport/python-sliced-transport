# SPDX-License-Identifier: MIT
"""JAX backend: correctness vs POT, autodiff, jit, vmap, x64 on/off, cross-backend agreement."""

import functools

import numpy as np
import ot
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from _arrays import random_measure, torch
from jax.test_util import check_grads

from sliced_transport import Convex, quantile, solve_line
from sliced_transport.backends import get_backend
from sliced_transport.solvers import Plan1D

P_VALUES = [1.0, 1.5, 2.0, 3.0]
JNP_COSTS = {
    "log_cosh": lambda z: jnp.log(jnp.cosh(z)),
    "pseudo_huber": lambda z: jnp.sqrt(1.0 + z * z) - 1.0,
    "asym_quad": lambda z: z * z + jnp.maximum(z, 0.0),
    "softplus_sq": lambda z: jnp.logaddexp(0.0, z) ** 2,
}


@functools.partial(jax.jit, static_argnames=("cost", "return_plan"))
def jit_solve(u, v, a=None, b=None, cost=2.0, return_plan=False):
    """Jitted solve_line returning (cost, i, j, w) (result objects are not pytrees).

    The random sweeps use many distinct shapes; eager jax compiles every
    primitive per new shape (~0.6 s per call), a jitted call ~0.1 s.
    """
    res = solve_line(u, v, a, b, cost=cost, return_plan=return_plan)
    if not return_plan:
        return res.cost, None, None, None
    return res.cost, res.plan.i, res.plan.j, res.plan.w


def lp_cost(x, y, a, b, h):
    return ot.emd2(a, b, np.asarray(h(x[:, None] - y[None, :]), dtype=np.float64))


def power(p):
    return lambda z: np.abs(z) ** p


def sweep_cases(seed, count):
    """Random (x, y, a, b, weighted) with n, m in 1..50, ties and zero weights."""
    rng = np.random.default_rng(seed)
    for _ in range(count):
        n, m = rng.integers(1, 51, size=2)
        weighted = bool(rng.random() < 0.7) or n != m and rng.random() < 0.5
        ties = bool(rng.random() < 0.3)
        zeros = weighted and bool(rng.random() < 0.3)
        x, a = random_measure(rng, n, weighted, ties, zeros)
        y, b = random_measure(rng, m, weighted, ties, zeros)
        yield x, y, a, b, weighted


@pytest.fixture
def pot_jax(monkeypatch):
    """Enable POT's jax backend for the duration of a test.

    POT 0.9.6 imports ``jax.lib.xla_bridge``, which jax >= 0.8 removed, so its
    jax backend silently disables itself. The shim supplies the missing module
    globals and registers the backend; monkeypatch undoes everything afterwards.
    It also makes device placement a no-op (see below). Newer POT (master)
    imports ``jax.extend.backend`` instead.
    """
    import types

    import jax.scipy.special as jspecial
    import ot.backend as ob

    if not ob.jax:
        from jax.extend.backend import get_backend

        monkeypatch.setattr(ob, "jax", jax)
        monkeypatch.setattr(ob, "jnp", jnp, raising=False)
        monkeypatch.setattr(ob, "jspecial", jspecial, raising=False)
        monkeypatch.setattr(ob, "xla_bridge", types.SimpleNamespace(get_backend=get_backend), raising=False)
        monkeypatch.setattr(ob, "jax_new_version", True, raising=False)
        monkeypatch.setattr(ob.JaxBackend, "__type__", jax.Array)
        monkeypatch.setattr(ob.JaxBackend, "_change_device", lambda self, a, type_as: a)
        monkeypatch.setattr(ob, "_BACKEND_IMPLEMENTATIONS", ob._BACKEND_IMPLEMENTATIONS + [ob.JaxBackend])
        monkeypatch.delitem(ob._BACKENDS, "jax", raising=False)
    assert ob.get_backend(jnp.zeros(1)).__name__ == "jax"
    return ot


@pytest.mark.parametrize("p", P_VALUES)
def test_random_sweep_matches_emd2(p):
    for x, y, a, b, weighted in sweep_cases(100 + int(10 * p), 25):
        ref = lp_cost(x, y, a, b, power(p))
        aa, bb = (jnp.asarray(a), jnp.asarray(b)) if weighted else (None, None)
        cost = jit_solve(jnp.asarray(x), jnp.asarray(y), aa, bb, cost=p)[0]
        assert cost.dtype == jnp.float64
        np.testing.assert_allclose(np.asarray(cost), ref, rtol=1e-9, atol=1e-12,
                                   err_msg=f"n={x.size} m={y.size} weighted={weighted}")


@pytest.mark.parametrize("name", sorted(JNP_COSTS))
def test_jnp_convex_cost_matches_emd2(name):
    h = JNP_COSTS[name]
    for x, y, a, b, _ in sweep_cases(200, 15):
        ref = lp_cost(x, y, a, b, h)
        cost = jit_solve(jnp.asarray(x), jnp.asarray(y), jnp.asarray(a), jnp.asarray(b), cost=Convex(h, name))[0]
        np.testing.assert_allclose(np.asarray(cost), ref, rtol=1e-9, atol=1e-12)
    x, a = random_measure(np.random.default_rng(1), 9, True)
    y, b = random_measure(np.random.default_rng(2), 13, True)
    res = solve_line(*map(jnp.asarray, (x, y, a, b)), cost=h)
    np.testing.assert_allclose(np.asarray(res.cost), lp_cost(x, y, a, b, h), rtol=1e-9)


def test_sweep_plans_are_optimal_couplings():
    for x, y, a, b, weighted in sweep_cases(300, 30):
        aa, bb = (jnp.asarray(a), jnp.asarray(b)) if weighted else (None, None)
        cost, i, j, w = jit_solve(jnp.asarray(x), jnp.asarray(y), aa, bb, cost=2.0, return_plan=True)
        G = Plan1D(np.asarray(i), np.asarray(j), np.asarray(w), x.size, y.size).to_dense()
        assert G.shape == (x.size, y.size) and (G >= -1e-15).all()
        np.testing.assert_allclose(G.sum(1), a, atol=1e-12)
        np.testing.assert_allclose(G.sum(0), b, atol=1e-12)
        M = (x[:, None] - y[None, :]) ** 2
        np.testing.assert_allclose((G * M).sum(), np.asarray(cost), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("p", [1, 1.5, 2, 3])
def test_values_and_grads_match_pot_jax(pot_jax, p):
    rng = np.random.default_rng(20)
    L, n, m = 6, 12, 9
    U, V = jnp.asarray(rng.normal(size=(L, n))), jnp.asarray(rng.normal(size=(L, m)) + 0.2)
    a = rng.random(n) + 0.1
    b = rng.random(m) + 0.1
    a, b = jnp.asarray(a / a.sum()), jnp.asarray(b / b.sum())

    def ours(u, v, a, b):
        return solve_line(u, v, a, b, cost=float(p)).cost.sum()

    def ref(u, v, a, b):
        return pot_jax.wasserstein_1d(u.T, v.T, a, b, p=p).sum()

    np.testing.assert_allclose(ours(U, V, a, b), ref(U, V, a, b), rtol=1e-12)
    g_ours = jax.grad(ours, argnums=(0, 1, 2, 3))(U, V, a, b)
    g_ref = jax.grad(ref, argnums=(0, 1, 2, 3))(U, V, a, b)
    for name, go, gr in zip("uvab", g_ours, g_ref):
        if name in "ab":
            go, gr = go - go.mean(), gr - gr.mean()
        np.testing.assert_allclose(go, gr, rtol=1e-9, atol=1e-12, err_msg=f"d/d{name}")

    Vn = jnp.asarray(rng.normal(size=(L, n)))
    fo = lambda u, v: solve_line(u, v, cost=float(p)).cost.sum()
    fr = lambda u, v: pot_jax.wasserstein_1d(u.T, v.T, p=p).sum()
    np.testing.assert_allclose(fo(U, Vn), fr(U, Vn), rtol=1e-12)
    try:
        g_ref = jax.grad(fr, (0, 1))(U, Vn)
    except jax.errors.ConcretizationTypeError:
        pytest.skip("uniform weights: this POT version cannot be differentiated under this jax version")
    for go, gr in zip(jax.grad(fo, (0, 1))(U, Vn), g_ref):
        np.testing.assert_allclose(go, gr, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("p", [1.5, 2.0, 3.0])
def test_check_grads_float64(p):
    rng = np.random.default_rng(30)
    U, V = jnp.asarray(rng.normal(size=(3, 7))), jnp.asarray(rng.normal(size=(3, 5)))
    la, lb = jnp.asarray(rng.normal(size=7)), jnp.asarray(rng.normal(size=5))

    def f(u, v, la, lb):
        u, v, la, lb = map(jnp.asarray, (u, v, la, lb))
        return solve_line(u, v, jax.nn.softmax(la), jax.nn.softmax(lb), cost=p).cost

    check_grads(f, (U, V, la, lb), order=1, modes=("fwd", "rev"), eps=1e-6, rtol=1e-5, atol=1e-7)
    g = lambda u, v: solve_line(jnp.asarray(u), jnp.asarray(v)[:, :5], cost=p).cost
    check_grads(g, (U[:, :5], V), order=1, modes=("fwd", "rev"), eps=1e-6, rtol=1e-5, atol=1e-7)
    if p == 3.0:
        check_grads(f, (U, V, la, lb), order=2, modes=("rev",), eps=1e-5, rtol=1e-4, atol=1e-6)


def test_grad_of_jit_and_jit_of_grad():
    rng = np.random.default_rng(31)
    U, V = jnp.asarray(rng.normal(size=(4, 10))), jnp.asarray(rng.normal(size=(4, 6)))
    b = rng.random(6) + 0.1
    b = jnp.asarray(b / b.sum())
    f = lambda u, v, b: solve_line(u, v, None, b, cost=2.0).cost.sum()
    g_eager = jax.grad(f, (0, 1, 2))(U, V, b)
    g1 = jax.grad(jax.jit(f), (0, 1, 2))(U, V, b)
    g2 = jax.jit(jax.grad(f, (0, 1, 2)))(U, V, b)
    for ge, a1, a2 in zip(g_eager, g1, g2):
        np.testing.assert_allclose(a1, ge, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(a2, ge, rtol=1e-12, atol=1e-15)
    val, gu = jax.jit(jax.value_and_grad(lambda u, v: solve_line(u, v).cost.sum()))(U, V)
    np.testing.assert_allclose(val, solve_line(np.asarray(U), np.asarray(V)).cost.sum(), rtol=1e-12)
    assert gu.shape == U.shape and bool(jnp.all(jnp.isfinite(gu)))


def test_plan_weights_have_zero_gradient():
    rng = np.random.default_rng(32)
    u, v = jnp.asarray(rng.normal(size=8)), jnp.asarray(rng.normal(size=5))
    a = rng.random(8) + 0.1
    b = rng.random(5) + 0.1
    a, b = jnp.asarray(a / a.sum()), jnp.asarray(b / b.sum())

    def plan_mass(u, v, a, b):
        return jnp.sum(solve_line(u, v, a, b, return_plan=True).plan.w ** 2)

    for g in jax.grad(plan_mass, argnums=(0, 1, 2, 3))(u, v, a, b):
        np.testing.assert_array_equal(g, 0.0)
    fast = lambda u, v: jnp.sum(solve_line(u, v, return_plan=True).plan.w)
    for g in jax.grad(fast, argnums=(0, 1))(u, jnp.asarray(rng.normal(size=8))):
        np.testing.assert_array_equal(g, 0.0)


def test_jit_cost_and_plan_static_shapes():
    rng = np.random.default_rng(40)
    traces = []

    @jax.jit
    def f(u, v, a, b):
        traces.append(1)
        res = solve_line(u, v, a, b, cost=2.0, return_plan=True)
        return res.cost, res.plan.i, res.plan.j, res.plan.w

    for _ in range(3):
        x, a = random_measure(rng, 11, True)
        y, b = random_measure(rng, 7, True)
        cost, i, j, w = f(*map(jnp.asarray, (x, y, a, b)))
        ref = solve_line(x, y, a, b, cost=2.0, return_plan=True)
        assert i.shape == j.shape == w.shape == (18,)
        np.testing.assert_allclose(cost, ref.cost, rtol=1e-12)
        dense = np.zeros((11, 7))
        np.add.at(dense, (np.asarray(i), np.asarray(j)), np.asarray(w))
        np.testing.assert_allclose(dense, ref.plan.to_dense(), atol=2e-15)
    assert len(traces) == 1


@pytest.mark.parametrize("p", [1.0, 2.0])
def test_jit_with_static_cost_argument(p):
    rng = np.random.default_rng(41)
    f = jax.jit(lambda u, v, cost: solve_line(u, v, cost=cost).cost, static_argnames="cost")
    x, y = rng.normal(size=(5, 9)), rng.normal(size=(5, 9))
    np.testing.assert_allclose(f(jnp.asarray(x), jnp.asarray(y), cost=p), solve_line(x, y, cost=p).cost, rtol=1e-12)


def test_plan_to_dense_under_jit():
    rng = np.random.default_rng(42)
    x, a = random_measure(rng, 7, True)
    y, b = random_measure(rng, 11, True)
    f = jax.jit(lambda *args: solve_line(*args, cost=2.0, return_plan=True).plan.to_dense())
    G = f(*map(jnp.asarray, (x, y, a, b)))
    np.testing.assert_allclose(G, ot.emd_1d(x, y, a, b, metric="sqeuclidean"), atol=1e-12)
    U, V = rng.normal(size=(3, 6)), rng.normal(size=(3, 6))
    Gb = jax.jit(lambda u, v: solve_line(u, v, return_plan=True).plan.to_dense())(jnp.asarray(U), jnp.asarray(V))
    assert Gb.shape == (3, 6, 6)
    for k in range(3):
        np.testing.assert_allclose(Gb[k], ot.emd_1d(U[k], V[k]), atol=1e-12)


def test_vmap_over_measure_pairs():
    rng = np.random.default_rng(43)
    B, n, m = 8, 10, 7
    U, V = rng.normal(size=(B, n)), rng.normal(size=(B, m))
    A = rng.random((B, n)) + 0.1
    Bw = rng.random((B, m)) + 0.1
    A, Bw = A / A.sum(1, keepdims=True), Bw / Bw.sum(1, keepdims=True)
    args = tuple(map(jnp.asarray, (U, V, A, Bw)))

    def one(u, v, a, b):
        res = solve_line(u, v, a, b, cost=1.5, return_plan=True)
        return res.cost, res.plan.to_dense()

    costs, G = jax.vmap(one)(*args)
    costs_jit, _ = jax.jit(jax.vmap(one))(*args)
    batched = solve_line(*args, cost=1.5).cost
    assert costs.shape == (B,) and G.shape == (B, n, m)
    np.testing.assert_allclose(costs, batched, rtol=1e-12)
    np.testing.assert_allclose(costs_jit, batched, rtol=1e-12)
    for k in range(B):
        np.testing.assert_allclose(costs[k], lp_cost(U[k], V[k], A[k], Bw[k], power(1.5)), rtol=1e-9)
        np.testing.assert_allclose(G[k].sum(1), A[k], atol=1e-12)
    gs = jax.vmap(jax.grad(lambda u, v, a, b: solve_line(u, v, a, b).cost))(*args)
    g_batched = jax.grad(lambda u: solve_line(u, *args[1:]).cost.sum())(args[0])
    np.testing.assert_allclose(gs, g_batched, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("a_shape", ["none", "vec", "mat"])
@pytest.mark.parametrize("b_shape", ["none", "vec", "mat"])
def test_batched_weight_shapes(a_shape, b_shape):
    rng = np.random.default_rng(50)
    L, n, m = 5, 9, 12
    U, V = rng.normal(size=(L, n)), rng.normal(size=(L, m))

    def weights(kind, k):
        if kind == "none":
            return None
        w = rng.random((L, k) if kind == "mat" else k) + 0.1
        return w / w.sum(-1, keepdims=True)

    a, b = weights(a_shape, n), weights(b_shape, m)
    j = lambda z: None if z is None else jnp.asarray(z)
    res = jax.jit(lambda u, v, a, b: solve_line(u, v, a, b, cost=2.0, return_plan=True).plan.to_dense())(
        jnp.asarray(U), jnp.asarray(V), j(a), j(b))
    cost = solve_line(jnp.asarray(U), jnp.asarray(V), j(a), j(b), cost=2.0).cost
    assert cost.shape == (L,) and res.shape == (L, n, m)
    for k in range(L):
        ak = np.full(n, 1 / n) if a is None else np.broadcast_to(a, (L, n))[k]
        bk = np.full(m, 1 / m) if b is None else np.broadcast_to(b, (L, m))[k]
        np.testing.assert_allclose(cost[k], lp_cost(U[k], V[k], ak, bk, power(2)), rtol=1e-10)
        np.testing.assert_allclose(res[k].sum(1), ak, atol=1e-12)
        np.testing.assert_allclose(res[k].sum(0), bk, atol=1e-12)


def test_broadcast_leading_axes():
    rng = np.random.default_rng(51)
    u, V = rng.normal(size=6), rng.normal(size=(2, 3, 4))
    b = rng.random(4) + 0.1
    b /= b.sum()
    ref = solve_line(u, V, None, b, return_plan=True)
    res = jax.jit(lambda u, v, b: solve_line(u, v, None, b, return_plan=True).plan.to_dense())(
        jnp.asarray(u), jnp.asarray(V), jnp.asarray(b))
    np.testing.assert_allclose(solve_line(jnp.asarray(u), jnp.asarray(V), None, jnp.asarray(b)).cost,
                               ref.cost, rtol=1e-12)
    np.testing.assert_allclose(res, ref.plan.to_dense(), atol=1e-15)


def x64(enabled):
    """Context manager; ``jax.enable_x64`` exists since jax 0.8."""
    if hasattr(jax, "enable_x64"):
        return jax.enable_x64(enabled)
    from jax.experimental import enable_x64
    return enable_x64(enabled)


def test_float32_with_x64_disabled():
    rng = np.random.default_rng(60)
    with x64(False):
        for x, y, a, b, weighted in sweep_cases(61, 10):
            aa, bb = (jnp.asarray(a, jnp.float32), jnp.asarray(b, jnp.float32)) if weighted else (None, None)
            for p in P_VALUES:
                cost, _, _, w = jit_solve(jnp.asarray(x, jnp.float32), jnp.asarray(y, jnp.float32), aa, bb,
                                          cost=p, return_plan=True)
                assert cost.dtype == jnp.float32 and w.dtype == jnp.float32
                ref = lp_cost(x, y, a, b, power(p))
                np.testing.assert_allclose(float(cost), ref, rtol=1e-5, atol=1e-6)
        U = jnp.asarray(rng.normal(size=(4, 9)), jnp.float32)
        V = jnp.asarray(rng.normal(size=(4, 6)), jnp.float32)
        g = jax.jit(jax.grad(lambda u, v: solve_line(u, v).cost.sum()))(U, V)
        assert g.dtype == jnp.float32
        assert solve_line(jnp.arange(3), jnp.arange(3) + 1).cost.dtype == jnp.float32
        big = solve_line(jnp.asarray(rng.normal(size=100_000), jnp.float32),
                         jnp.asarray(rng.normal(size=70_000) + 0.5, jnp.float32)).cost
    np.testing.assert_allclose(g, jax.grad(lambda u, v: solve_line(u, v).cost.sum())(
        U.astype(jnp.float64), V.astype(jnp.float64)), rtol=1e-4, atol=1e-6)
    assert abs(float(big) - 0.25) < 0.02


def test_float32_inputs_with_x64_enabled():
    for x, y, a, b, _ in sweep_cases(63, 15):
        cost = jit_solve(jnp.asarray(x, jnp.float32), jnp.asarray(y, jnp.float32),
                         jnp.asarray(a, jnp.float32), jnp.asarray(b, jnp.float32), cost=2.0)[0]
        assert cost.dtype == jnp.float32
        a32, b32 = a.astype(np.float32).astype(float), b.astype(np.float32).astype(float)
        ref = lp_cost(x.astype(np.float32).astype(float), y.astype(np.float32).astype(float),
                      a32 / a32.sum(), b32 / b32.sum(), power(2))
        np.testing.assert_allclose(float(cost), ref, rtol=1e-5, atol=1e-6)
    assert solve_line(jnp.arange(3), jnp.arange(3) + 1).cost.dtype == jnp.float64


def test_cross_backend_float64():
    """Same cost (1e-12), identical plan indices and weights as numpy and torch."""
    others = {"numpy": (lambda z: z, np.asarray)}
    if torch is not None:
        others["torch"] = (torch.as_tensor, lambda z: z.detach().numpy())
    rng = np.random.default_rng(70)
    cases = list(sweep_cases(71, 20))
    L = 4
    cases.append((rng.normal(size=(L, 11)), rng.normal(size=(L, 8)), None, None, False))
    cases.append((rng.normal(size=(L, 9)), rng.normal(size=(L, 9)), None, None, False))
    cases.append((rng.normal(size=(L, 9)), rng.normal(size=(L, 6)), rng.random(9) + 0.1,
                  rng.random((L, 6)) + 0.1, True))
    for x, y, a, b, weighted in cases:
        if weighted:
            a, b = a / a.sum(-1, keepdims=True), b / b.sum(-1, keepdims=True)
        for p in P_VALUES:
            wrap = lambda f, z: None if (z is None or not weighted) else f(z)
            cost, i, j, w = jit_solve(jnp.asarray(x), jnp.asarray(y), wrap(jnp.asarray, a),
                                      wrap(jnp.asarray, b), cost=p, return_plan=True)
            for name, (conv, back) in others.items():
                ref = solve_line(conv(x), conv(y), wrap(conv, a), wrap(conv, b), cost=p, return_plan=True)
                msg = f"{name} p={p} shapes={np.shape(x)},{np.shape(y)} weighted={weighted}"
                np.testing.assert_allclose(np.asarray(cost), back(ref.cost), rtol=1e-12, atol=1e-15, err_msg=msg)
                i, j, w = np.asarray(i), np.asarray(j), np.asarray(w)
                ri, rj, rw = back(ref.plan.i), back(ref.plan.j), back(ref.plan.w)
                big = (w > 1e-12) & (rw > 1e-12)
                np.testing.assert_array_equal(i[big], ri[big], err_msg=msg)
                np.testing.assert_array_equal(j[big], rj[big], err_msg=msg)
                np.testing.assert_allclose(w[big], rw[big], atol=1e-15, err_msg=msg)
                n_, m_ = np.shape(x)[-1], np.shape(y)[-1]
                dense = lambda ii, jj, ww: np.asarray(
                    Plan1D(ii, jj, ww, n_, m_).to_dense())
                np.testing.assert_allclose(dense(i, j, w), dense(ri, rj, rw), atol=1e-14, err_msg=msg)


def test_quantile_jax_matches_numpy_and_jits():
    rng = np.random.default_rng(80)
    X, t = rng.normal(size=(3, 15)), np.sort(rng.random(40))
    w = rng.random(15)
    w /= w.sum()
    ref = quantile(X, t, w)
    np.testing.assert_array_equal(quantile(jnp.asarray(X), jnp.asarray(t), jnp.asarray(w)), ref)
    f = jax.jit(lambda x, t: quantile(x, t))
    np.testing.assert_array_equal(f(jnp.asarray(X), jnp.asarray(t)), quantile(X, t))


def test_jit_can_return_result_object():
    u, v = jnp.linspace(0, 1, 5), jnp.linspace(1, 2, 3)
    res = jax.jit(lambda u, v: solve_line(u, v, return_plan=True))(u, v)
    np.testing.assert_allclose(res.cost, solve_line(u, v).cost)


def test_check_mass_under_jit():
    u, v, a = jnp.linspace(0, 1, 4), jnp.linspace(1, 2, 4), jnp.full(4, 0.25)
    with pytest.raises(ValueError, match="not supported inside jax transformations"):
        jax.jit(lambda u, v, a: solve_line(u, v, a, a, check_mass=True).cost)(u, v, a)


def _nx():
    from sliced_transport.backends._jax import JaxBackend

    return JaxBackend()


@pytest.mark.parametrize("side", ["left", "right"])
def test_searchsorted_side_matches_numpy(side):
    rng = np.random.default_rng(90)
    nx = _nx()
    for s_batch, v_batch in [((5,), (5,)), ((), (4,)), ((3, 1), (1, 2)), ((3,), ())]:
        s = np.sort(np.round(rng.random(s_batch + (30,)), 1), axis=-1)
        v = np.round(rng.random(v_batch + (20,)), 1)
        out = nx.searchsorted(jnp.asarray(s), jnp.asarray(v), side=side)
        batch = np.broadcast_shapes(s.shape[:-1], v.shape[:-1])
        S = np.broadcast_to(s, batch + (30,)).reshape(-1, 30)
        V = np.broadcast_to(v, batch + (20,)).reshape(-1, 20)
        ref = np.stack([np.searchsorted(S[r], V[r], side=side) for r in range(len(S))])
        np.testing.assert_array_equal(np.asarray(out).reshape(-1, 20), ref)
    jitted = jax.jit(lambda s, v: nx.searchsorted(s, v, side=side))
    np.testing.assert_array_equal(jitted(jnp.asarray(s), jnp.asarray(v)), nx.searchsorted(jnp.asarray(s), jnp.asarray(v), side=side))


def test_where_floor_fori_loop_finfo_eps():
    nx = _nx()
    x = jnp.asarray([[-1.5, -0.0, 0.3, 2.0]])
    np.testing.assert_array_equal(nx.where(x > 0, x, -x), np.abs(np.asarray(x)))
    np.testing.assert_array_equal(nx.where(x > 0, 1.0, x), [[-1.5, -0.0, 1.0, 1.0]])
    np.testing.assert_array_equal(nx.floor(x), [[-2.0, -0.0, 0.0, 2.0]])
    lo, hi = nx.fori_loop(3, lambda i, s: (s[0] + i, s[1] * 2), (x, x))
    np.testing.assert_array_equal(lo, np.asarray(x) + 3)
    np.testing.assert_array_equal(hi, np.asarray(x) * 8)
    assert nx.finfo_eps(x) == 2.0 ** -52 and nx.finfo_eps(x.astype(jnp.float32)) == 2.0 ** -23
    f = lambda y: nx.fori_loop(2, lambda i, s: nx.where(s > 0, s * 3, s), y).sum()
    np.testing.assert_array_equal(jax.jit(jax.grad(f))(x), [[1.0, 1.0, 9.0, 9.0]])


def test_rng_normal_keys():
    nx = _nx()
    like = jnp.zeros(1)
    a = nx.rng_normal(jax.random.key(3), (4, 5), like)
    assert a.shape == (4, 5) and a.dtype == jnp.float64
    np.testing.assert_array_equal(a, nx.rng_normal(jax.random.key(3), (4, 5), like))
    np.testing.assert_array_equal(nx.rng_normal(3, (4, 5), like), nx.rng_normal(3, (4, 5), like))
    assert abs(nx.rng_normal(3, (4, 5), like) - a).min() > 0
    np.testing.assert_array_equal(nx.rng_normal(jax.random.PRNGKey(1), (2,), like.astype(jnp.float32)).dtype,
                                  jnp.float32)
    with pytest.raises(ValueError, match="PRNG key"):
        nx.rng_normal(None, (2,), like)
    f = jax.jit(lambda k: nx.rng_normal(k, (3,), like))
    np.testing.assert_array_equal(f(jax.random.key(3)), nx.rng_normal(jax.random.key(3), (3,), like))


def test_qr_ops_match_numpy():
    from sliced_transport.backends._numpy import NumpyBackend

    nx, nnx = _nx(), NumpyBackend()
    rng = np.random.default_rng(5)
    Z = rng.normal(size=(7, 6, 3))
    np.testing.assert_allclose(nx.qr(jnp.asarray(Z)), nnx.qr(Z), atol=1e-13)
    x = rng.normal(size=(2, 5))
    for op in ["atan2", "exp", "argmax", "arccos", "softmax"]:
        args = (x, -x) if op == "atan2" else (np.tanh(x),) if op == "arccos" else (x,)
        out = getattr(nx, op)(*[jnp.asarray(z) for z in args])
        np.testing.assert_allclose(out, getattr(nnx, op)(*args), rtol=1e-15, err_msg=op)
    X = rng.normal(size=(4, 3))
    idx = np.array([[3, 0], [1, 1]])
    np.testing.assert_array_equal(jax.jit(nx.take_rows)(jnp.asarray(X), jnp.asarray(idx)), X[idx])
    g = jax.grad(lambda z: nx.take_rows(z, jnp.asarray(idx)).sum())(jnp.asarray(X))
    np.testing.assert_array_equal(np.asarray(g)[:, 0], [1, 2, 0, 1])
    key, w = nx.coalesce(jnp.asarray([5, 2, 5, 9, 2]), jnp.asarray([1.0, 2.0, 3.0, 4.0, 0.5]))
    np.testing.assert_array_equal(key, [2, 5, 9])
    np.testing.assert_array_equal(w, [2.5, 4.0, 4.0])


def test_log_logsumexp_amax_finfo_tiny():
    from sliced_transport.backends._numpy import NumpyBackend

    nx, nnx = _nx(), NumpyBackend()
    x = np.array([[0.5, -1.0, 2.0], [-np.inf, 3.0, -np.inf], [-np.inf, -np.inf, -np.inf]])
    for op in ["logsumexp", "amax"]:
        out = jax.jit(getattr(nx, op))(jnp.asarray(x))
        np.testing.assert_allclose(out, getattr(nnx, op)(x), rtol=1e-15, err_msg=op)
    np.testing.assert_array_equal(nx.log(jnp.asarray([0.0, 1.0])), [-np.inf, 0.0])
    assert nx.finfo_tiny(jnp.asarray(x)) == np.finfo(np.float64).tiny
    assert nx.finfo_tiny(jnp.asarray(x, dtype=jnp.float32)) == float(np.finfo(np.float32).tiny)
    g = jax.grad(lambda y: nx.logsumexp(y).sum())(jnp.asarray(x[:2]))
    np.testing.assert_allclose(g, nnx.softmax(x[:2]), rtol=1e-15)


def test_scatter_add_rows_matches_numpy():
    from sliced_transport.backends._numpy import NumpyBackend

    nx, nnx = _nx(), NumpyBackend()
    rng = np.random.default_rng(52)
    idx = rng.integers(0, 6, 40)
    for vals in (rng.normal(size=40), rng.normal(size=(40, 3))):
        f = jax.jit(lambda i, v: nx.scatter_add_rows(7, i, v))
        for i in (jnp.asarray(idx, dtype=jnp.int32), jnp.asarray(idx)):
            np.testing.assert_allclose(f(i, jnp.asarray(vals)), nnx.scatter_add_rows(7, idx, vals),
                                       rtol=1e-14, atol=1e-15)
        weight = jnp.arange(7.0).reshape((7,) + (1,) * (vals.ndim - 1))
        g = jax.grad(lambda v: (nx.scatter_add_rows(7, jnp.asarray(idx), v) * weight).sum())(jnp.asarray(vals))
        np.testing.assert_array_equal(g, np.broadcast_to(idx.reshape((40,) + (1,) * (vals.ndim - 1)), vals.shape))


def test_int_dtype():
    nx = _nx()
    assert nx.int_dtype(32) == jnp.int32 and nx.int_dtype(64) == jnp.int64
    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.raises(ValueError, match="jax_enable_x64"):
            nx.int_dtype(64)
    finally:
        jax.config.update("jax_enable_x64", True)
    x = jnp.arange(5.0)
    np.testing.assert_array_equal(nx.take(x, jnp.asarray([4, 0], dtype=jnp.int32)), [4.0, 0.0])


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_zero_weights_get_no_mass_with_many_points(dtype):
    """XLA adds in parallel: a zero weight must still leave the running sum unchanged."""
    rng = np.random.default_rng(0)
    n = 4000
    x, y, w = rng.normal(size=(8, n)), rng.normal(size=(8, n)), rng.random(n)
    zero = rng.random(n) < 0.2
    w[zero] = 0.0
    far = np.where(zero, 1e6, x)
    x, far, y, w = (jnp.asarray(z, dtype) for z in (x, far, y, w / w.sum()))
    levels = get_backend(w).cumsum_weights(w)
    steps = np.diff(np.asarray(levels))
    assert steps.min() >= 0 and not steps[zero[1:]].any()
    res = solve_line(x, y, w, return_plan=True)
    assert not np.asarray(res.plan.w)[zero[np.asarray(res.plan.i)]].any()
    np.testing.assert_allclose(solve_line(far, y, w).cost, solve_line(x[:, ~zero], y, w[~zero]).cost,
                               rtol=1e-4 if dtype == jnp.float32 else 1e-10)


def test_matmul_has_full_precision():
    """On GPUs, XLA rounds float32 products to about three digits by default."""
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 200, 200)).astype(np.float32)
    exact = a.astype(float) @ b
    np.testing.assert_allclose(get_backend(jnp.asarray(a)).matmul(jnp.asarray(a), jnp.asarray(b)), exact, atol=2e-4)
