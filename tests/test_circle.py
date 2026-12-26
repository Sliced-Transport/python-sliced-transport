# SPDX-License-Identifier: MIT
"""Circle solver: exact LP, POT circle functions, optimality certificate, plans, gradients, backends."""

import functools

import numpy as np
import ot
import pytest

try:
    from ot.lp.solver_circle import binary_search_circle, wasserstein1_circle
except ImportError:
    from ot.lp.solver_1d import binary_search_circle, wasserstein1_circle

from _arrays import BACKENDS, jax, jnp, needs_cuda, to_b, to_np, torch

import sliced_transport as st
from sliced_transport import CircleSolver, Convex, Plan1D, Power, semidiscrete_w2_uniform_circle, solve_circle
from sliced_transport.backends import get_backend
from sliced_transport.costs import as_convex_cost
from sliced_transport.solvers._common import _prepare_inputs
from sliced_transport.solvers.circle import _cost_at, _cut, _slopes, _sorted_levels, _wrap


def _cut_cost_and_slopes(u, v, a=None, b=None, theta=0.0, cost=2.0):
    """``(C(theta), dC+(theta), dC-(theta))`` at a level shift ``theta``, as in ``Solve1DResult.shift``."""
    nx = get_backend(u, v, a, b)
    u, v, a, b = _prepare_inputs(nx, u, v, a, b)
    h = as_convex_cost(cost, "the circle solver")
    S = _sorted_levels(nx, _wrap(nx, u), _wrap(nx, v), a, b)
    theta = nx.astype(nx.asarray(theta, like=u), nx.dtype(S.cb))
    theta = theta[..., None] + (S.top - S.top) if len(theta.shape) else theta + (S.top - S.top)
    r, f = _cut(nx, theta, S.top)
    c, _ = _cost_at(nx, S, r, f, h, False)
    right, left = _slopes(nx, S, r, f, h, left=True)
    return c, right, left

P_VALUES = [1.0, 1.5, 2.0, 3.0]


def geo(x, y):
    d = np.abs(np.asarray(x)[:, None] % 1 - np.asarray(y)[None, :] % 1)
    return np.minimum(d, 1 - d)


def even_h(name, backend):
    """Even convex h written with the backend's ops (and its numpy twin for the LP)."""
    lib = {"numpy": np, "torch": torch, "jax": jnp}[backend]
    if name == "logcosh":
        return lambda z: lib.log(lib.cosh(3.0 * z))
    if name == "huber":
        return lambda z: lib.where(abs(z) < 0.1, 0.5 * z * z, 0.1 * (abs(z) - 0.05))
    raise ValueError(name)


def lp(x, y, a, b, h):
    n, m = len(x), len(y)
    a = np.full(n, 1 / n) if a is None else a
    b = np.full(m, 1 / m) if b is None else b
    return ot.emd2(a, b, np.asarray(h(geo(x, y)), dtype=np.float64), numItermax=10**7)


def weights(rng, n, zeros=False):
    w = rng.random(n) + 0.05
    if zeros and n > 1:
        w[rng.random(n) < 0.35] = 0.0
        w[rng.integers(n)] += 0.5
    return w / w.sum()


def cases():
    """(name, x, y, a, b): the edge cases required of every backend."""
    rng = np.random.default_rng(0)
    out = [
        ("weighted_n_ne_m", rng.random(9), rng.random(6), weights(rng, 9), weights(rng, 6)),
        ("uniform_n_eq_m", rng.random(8), rng.random(8), None, None),
        ("uniform_n_ne_m", rng.random(7), rng.random(11), None, None),
        ("zero_weights", rng.random(10), rng.random(8), weights(rng, 10, True), weights(rng, 8, True)),
    ]
    x, y = np.round(rng.random(12), 1), np.round(rng.random(9), 1)
    out.append(("ties", x, y, weights(rng, 12), weights(rng, 9)))
    out.append(("ties_uniform", np.round(rng.random(10), 1), np.round(rng.random(10), 1), None, None))
    x = np.concatenate([[0.0, 1 - 1e-12], rng.random(5)])
    y = np.concatenate([[1 - 1e-12, 0.0, 0.5], rng.random(3)])
    out.append(("boundary", x, y, weights(rng, 7), weights(rng, 6)))
    out.append(("outside", rng.uniform(-3, 3, 9), rng.uniform(-3, 3, 5) , weights(rng, 9), weights(rng, 5)))
    out.append(("n1", rng.random(1), rng.random(5), np.ones(1), weights(rng, 5)))
    out.append(("m1", rng.random(4), rng.random(1), weights(rng, 4), np.ones(1)))
    out.append(("n1m1", rng.random(1), rng.random(1), None, None))
    return out


CASES = cases()


def _solve_jax_jitted():
    @functools.partial(jax.jit, static_argnames=("cost", "method", "return_plan"))
    def f(u, v, a, b, cost, method, return_plan):
        return solve_circle(u, v, a, b, cost=cost, method=method, return_plan=return_plan)
    return f


_JIT = _solve_jax_jitted() if jax else None


def solve(backend, x, y, a=None, b=None, device="cpu", **kw):
    args = [to_b(t, backend, device) for t in (x, y, a, b)]
    if backend == "jax":
        return _JIT(*args, cost=kw.get("cost", 2.0), method=kw.get("method", "auto"),
                    return_plan=kw.get("return_plan", False))
    return solve_circle(*args, **kw)


def check_plan(res, x, y, a, b, M, cost_ref):
    n, m = len(x), len(y)
    a = np.full(n, 1 / n) if a is None else a
    b = np.full(m, 1 / m) if b is None else b
    G = Plan1D(to_np(res.plan.i), to_np(res.plan.j), to_np(res.plan.w), n, m).to_dense()
    assert G.shape == (n, m)
    assert (G >= -1e-14).all()
    np.testing.assert_allclose(G.sum(1), a, atol=1e-12)
    np.testing.assert_allclose(G.sum(0), b, atol=1e-12)
    np.testing.assert_allclose((G * M).sum(), to_np(res.cost), rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose((G * M).sum(), cost_ref, rtol=1e-9, atol=1e-13)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("p", P_VALUES)
def test_cost_and_plan_match_lp(backend, p):
    for name, x, y, a, b in CASES:
        ref = lp(x, y, a, b, Power(p))
        M = Power(p)(geo(x, y))
        for method in ["auto", "dss"] + (["levmed"] if p == 1 else []):
            res = solve(backend, x, y, a, b, cost=p, method=method, return_plan=True)
            msg = f"{name} {method}"
            np.testing.assert_allclose(to_np(res.cost), ref, rtol=1e-9, atol=1e-14, err_msg=msg)
            check_plan(res, x, y, a, b, M, ref)
            uniform_equal = a is None and b is None and len(x) == len(y)
            K = len(x) if uniform_equal and method != "dss" else len(x) + len(y)
            assert res.plan.i.shape[-1] == K == CircleSolver(p, method).plan_capacity(len(x), len(y), uniform_equal)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("hname", ["logcosh", "huber"])
def test_even_convex_costs_match_lp(backend, hname):
    h_np, h = even_h(hname, "numpy"), even_h(hname, backend)
    for name, x, y, a, b in CASES:
        ref = lp(x, y, a, b, h_np)
        for method in ["auto", "dss"]:
            res = solve(backend, x, y, a, b, cost=Convex(h, hname), method=method, return_plan=True)
            np.testing.assert_allclose(to_np(res.cost), ref, rtol=1e-9, atol=1e-14, err_msg=f"{name} {method}")
            check_plan(res, x, y, a, b, h_np(geo(x, y)), ref)


@pytest.mark.parametrize("backend", BACKENDS)
def test_identical_measures_cost_zero(backend):
    rng = np.random.default_rng(1)
    x, a = rng.random(9), weights(rng, 9)
    for p in P_VALUES:
        for method in ["auto", "dss"]:
            for aa in (None, a):
                res = solve(backend, x, x + 2.0, aa, aa, cost=p, method=method)
                assert abs(float(to_np(res.cost))) < 1e-14


def test_random_sweep_matches_lp():
    rng = np.random.default_rng(2)
    for trial in range(150):
        n, m = rng.integers(1, 25, size=2)
        if trial % 4 == 0:
            m = n
        weighted = trial % 4 != 0
        x, y = rng.random(n), rng.random(m)
        if trial % 3 == 0:
            x, y = np.round(x, 1), np.round(y, 1)
        a, b = (weights(rng, n, trial % 5 == 0), weights(rng, m, trial % 5 == 0)) if weighted else (None, None)
        p = P_VALUES[trial % 4]
        ref = lp(x, y, a, b, Power(p))
        res = solve_circle(x, y, a, b, cost=p, return_plan=True)
        np.testing.assert_allclose(res.cost, ref, rtol=1e-9, atol=1e-14, err_msg=f"trial {trial}")
        check_plan(res, x, y, a, b, Power(p)(geo(x, y)), ref)


def test_wrap_maps_tiny_negative_to_zero():
    x = np.array([-1e-20, 0.25])
    assert (-1e-20) % 1.0 == 1.0
    res = solve_circle(x, np.array([0.0, 0.25]), return_plan=True, method="dss")
    assert res.cost == 0.0
    np.testing.assert_allclose(solve_circle(x, [0.5, 0.75]).cost, 0.25 ** 2)


def pot_inputs(rng, L, n, m, weighted):
    U, V = rng.random((L, n)), rng.random((L, m))
    a, b = (weights(rng, n), weights(rng, m)) if weighted else (None, None)
    return U, V, a, b


@pytest.mark.parametrize("backend", ["numpy"] + (["torch"] if torch else []))
@pytest.mark.parametrize("p", P_VALUES)
@pytest.mark.parametrize("weighted", [True, False])
def test_batched_matches_pot_wasserstein_circle(backend, p, weighted):
    rng = np.random.default_rng(3)
    L, n = 8, 25
    m = 17 if weighted else n
    U, V, a, b = pot_inputs(rng, L, n, m, weighted)
    args = [to_b(t, backend) for t in (U.T, V.T, a, b)]
    ref = to_np(ot.wasserstein_circle(*args, p=p))
    ref_bs = to_np(binary_search_circle(*args, p=p))
    res = solve_circle(*[to_b(t, backend) for t in (U, V, a, b)], cost=p)
    assert res.cost.shape == (L,) and res.shift.shape == (L,)
    np.testing.assert_allclose(to_np(res.cost), ref, rtol=0, atol=1e-6)
    np.testing.assert_allclose(to_np(res.cost), ref_bs, rtol=0, atol=1e-6)


@pytest.mark.parametrize("backend", ["numpy"] + (["torch"] if torch else []))
@pytest.mark.parametrize("weighted", [True, False])
def test_w1_matches_pot_levmed_with_atom_at_zero(backend, weighted):
    rng = np.random.default_rng(4)
    L, n, m = 6, 20, 13
    U, V, a, b = pot_inputs(rng, L, n, m, weighted)
    U[:, 3] = 0.0
    args = [to_b(t, backend) for t in (U.T, V.T, a, b)]
    ref = to_np(wasserstein1_circle(*args))
    res = solve_circle(*[to_b(t, backend) for t in (U, V, a, b)], cost=1.0)
    np.testing.assert_allclose(to_np(res.cost), ref, rtol=1e-10, atol=1e-15)


def test_w1_single_atoms_equal_geodesic_distance():
    for method in ["auto", "levmed", "dss"]:
        np.testing.assert_allclose(solve_circle([0.3], [0.6], cost=1, method=method).cost, 0.3, rtol=1e-14)


@pytest.mark.parametrize("backend", ["numpy"] + (["torch"] if torch else []))
def test_semidiscrete_w2_matches_pot(backend):
    rng = np.random.default_rng(5)
    U = rng.uniform(-1, 2, size=(7, 30))
    ref = to_np(ot.semidiscrete_wasserstein2_unif_circle(to_b(U.T, backend)))
    np.testing.assert_allclose(to_np(semidiscrete_w2_uniform_circle(to_b(U, backend))), ref, rtol=1e-12)
    x, w = np.sort(rng.random(25)), weights(rng, 25)
    ref_w = to_np(ot.semidiscrete_wasserstein2_unif_circle(to_b(x, backend), to_b(w, backend)))
    np.testing.assert_allclose(to_np(semidiscrete_w2_uniform_circle(to_b(x, backend), to_b(w, backend))),
                               ref_w, rtol=1e-12)
    perm = rng.permutation(25)
    np.testing.assert_allclose(semidiscrete_w2_uniform_circle(x[perm], w[perm]), semidiscrete_w2_uniform_circle(x, w),
                               rtol=1e-13)


def test_semidiscrete_w2_approaches_fine_uniform_grid():
    rng = np.random.default_rng(6)
    x, w = rng.random(6), weights(rng, 6)
    N = 3000
    grid = (np.arange(N) + 0.5) / N
    ref = solve_circle(x, grid, w, None, cost=2.0).cost
    np.testing.assert_allclose(semidiscrete_w2_uniform_circle(x, w), ref, rtol=1e-5)


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_jax_matches_numpy():
    rng = np.random.default_rng(7)
    L, n, m = 5, 18, 12
    U, V, a, b = pot_inputs(rng, L, n, m, True)
    for p in P_VALUES:
        for method in ["auto", "dss"]:
            ref = solve_circle(U, V, a, b, cost=p, method=method, return_plan=True)
            res = solve("jax", U, V, a, b, cost=p, method=method, return_plan=True)
            np.testing.assert_allclose(np.asarray(res.cost), ref.cost, rtol=1e-12, atol=1e-15)
            np.testing.assert_allclose(np.asarray(res.plan.to_dense()), ref.plan.to_dense(), atol=1e-14)
    Vn = rng.random((L, n))
    for p in [1.0, 2.0]:
        np.testing.assert_allclose(np.asarray(solve("jax", U, Vn, cost=p).cost), solve_circle(U, Vn, cost=p).cost,
                                   rtol=1e-12)
    np.testing.assert_allclose(np.asarray(semidiscrete_w2_uniform_circle(jnp.asarray(U), jnp.asarray(a))),
                               semidiscrete_w2_uniform_circle(U, a), rtol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_broadcast_batch_axes_and_weights(backend):
    rng = np.random.default_rng(8)
    n, m = 9, 7
    u, v = rng.random((1, 3, n)), rng.random((2, 1, m))
    A = rng.random((2, 3, n)) + 0.1
    A /= A.sum(-1, keepdims=True)
    b = weights(rng, m)
    for p in [1.0, 2.0]:
        res = solve(backend, u, v, A, b, cost=p, return_plan=True)
        assert tuple(res.cost.shape) == (2, 3) and tuple(res.plan.to_dense().shape) == (2, 3, n, m)
        for i in range(2):
            for j in range(3):
                ref = lp(u[0, j], v[i, 0], A[i, j], b, Power(p))
                np.testing.assert_allclose(to_np(res.cost)[i, j], ref, rtol=1e-9)
    v2 = rng.random((2, 1, n))
    res = solve(backend, u, v2, cost=2.0, return_plan=True)
    for i in range(2):
        for j in range(3):
            np.testing.assert_allclose(to_np(res.cost)[i, j], lp(u[0, j], v2[i, 0], None, None, Power(2)), rtol=1e-9)
    assert tuple(res.plan.i.shape) == (2, 3, n)


@pytest.mark.parametrize("method", ["auto", "dss"])
def test_optimality_certificate(method):
    """dC-(theta* - eps) <= tol and dC+(theta* + eps) >= -tol, and C(theta*) is the returned cost."""
    rng = np.random.default_rng(9)
    for trial in range(40):
        n, m = rng.integers(1, 20, size=2)
        weighted = trial % 3 != 0
        if not weighted and trial % 2:
            m = n
        x, y = rng.random(n), rng.random(m)
        a, b = (weights(rng, n, trial % 4 == 0), weights(rng, m)) if weighted else (None, None)
        p = P_VALUES[trial % 4]
        res = solve_circle(x, y, a, b, cost=p, method=method)
        c = _cut_cost_and_slopes(x, y, a, b, theta=res.shift, cost=p)[0]
        np.testing.assert_allclose(c, res.cost, rtol=1e-12, atol=1e-15)
        eps = 1e-12
        dm = _cut_cost_and_slopes(x, y, a, b, theta=res.shift - eps, cost=p)[2]
        dp = _cut_cost_and_slopes(x, y, a, b, theta=res.shift + eps, cost=p)[1]
        assert dm <= 1e-10 and dp >= -1e-10, (trial, dm, dp)
        assert -1 <= res.shift <= 1


def test_slopes_match_finite_differences():
    rng = np.random.default_rng(10)
    h_np = even_h("logcosh", "numpy")
    for trial in range(30):
        n, m = rng.integers(1, 12, size=2)
        x, y, a, b = rng.random(n), rng.random(m), weights(rng, n), weights(rng, m)
        cost = [2.0, 1.5, Convex(h_np)][trial % 3]
        for theta in rng.uniform(-1, 1, size=4):
            d = 1e-7
            c0, dp, dm = _cut_cost_and_slopes(x, y, a, b, theta, cost)
            cp = _cut_cost_and_slopes(x, y, a, b, theta + d, cost)[0]
            cm = _cut_cost_and_slopes(x, y, a, b, theta - d, cost)[0]
            np.testing.assert_allclose((cp - c0) / d, dp, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose((c0 - cm) / d, dm, rtol=1e-5, atol=1e-6)
    x, y = np.array([0.1, 0.6]), np.array([0.3, 0.9])
    theta = solve_circle(x, y, cost=2.0, method="dss").shift
    _, dp, dm = _cut_cost_and_slopes(x, y, None, None, theta, 2.0)
    assert dm < 0 < dp


def test_c_theta_minimum_equals_solution():
    rng = np.random.default_rng(11)
    x, y, a, b = rng.random(6), rng.random(8), weights(rng, 6), weights(rng, 8)
    thetas = np.linspace(-1, 1, 4001)
    grid = np.array([_cut_cost_and_slopes(x, y, a, b, t, 2.0)[0] for t in thetas])
    res = solve_circle(x, y, a, b, cost=2.0)
    assert res.cost <= grid.min() + 1e-15
    ca = np.cumsum(a[np.argsort(x)])
    cb = np.cumsum(b[np.argsort(y)])
    kinks = (cb[None, :] - ca[:, None]).ravel()
    kinks = np.concatenate([kinks - 1, kinks, kinks + 1])
    assert np.min(np.abs(kinks - res.shift)) < 1e-12


def test_p1_plan_cost_equals_levmed_cost():
    rng = np.random.default_rng(12)
    for trial in range(40):
        n, m = rng.integers(1, 20, size=2)
        if trial % 3 == 0:
            m = n
        weighted = trial % 3 != 0
        x, y = np.round(rng.random(n), 2), rng.random(m)
        a, b = (weights(rng, n, trial % 2 == 0), weights(rng, m)) if weighted else (None, None)
        res = solve_circle(x, y, a, b, cost=1.0, method="levmed", return_plan=True)
        G = res.plan.to_dense()
        np.testing.assert_allclose((G * geo(x, y)).sum(), res.cost, rtol=1e-10, atol=1e-15)
        np.testing.assert_allclose(res.cost, solve_circle(x, y, a, b, cost=1.0, method="dss").cost, rtol=1e-10)


def test_plan_size_is_n_plus_m_and_needed():
    rng = np.random.default_rng(13)
    most = 0
    for _ in range(200):
        n, m = rng.integers(1, 8, size=2)
        x, y, a, b = rng.random(n), rng.random(m), weights(rng, n), weights(rng, m)
        res = solve_circle(x, y, a, b, cost=2.0, return_plan=True)
        assert res.plan.i.shape[-1] == n + m
        most = max(most, int((res.plan.w > 1e-15).sum()) - (n + m - 1))
    assert most == 0


def test_plan_indices_refer_to_original_order():
    rng = np.random.default_rng(14)
    x, y = rng.random(7), rng.random(5)
    a, b = weights(rng, 7), weights(rng, 5)
    pu, pv = rng.permutation(7), rng.permutation(5)
    G = solve_circle(x, y, a, b, return_plan=True).plan.to_dense()
    Gp = solve_circle(x[pu], y[pv], a[pu], b[pv], return_plan=True).plan.to_dense()
    np.testing.assert_allclose(Gp, G[np.ix_(pu, pv)], atol=1e-15)


@pytest.mark.parametrize("backend", BACKENDS)
def test_shift_method_by_name(backend):
    rng = np.random.default_rng(70)
    L, n = 4, 11
    U, V = rng.random((L, n)), rng.random((L, n))
    B = lambda z: to_b(z, backend)
    for p in [1.0, 2.0, 1.5]:
        res = solve_circle(B(U), B(V), cost=p, method="shift", return_plan=True)
        ref = solve_circle(B(U), B(V), cost=p, method="dss", return_plan=True)
        np.testing.assert_allclose(to_np(res.cost), to_np(ref.cost), rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(to_np(res.plan.to_dense()), to_np(ref.plan.to_dense()), atol=1e-12)
        assert res.plan.i.shape[-1] == n
        k = to_np(res.shift) * n
        np.testing.assert_allclose(k, np.round(k), atol=1e-12)
        lps = [lp(U[l], V[l], np.full(n, 1 / n), np.full(n, 1 / n), Power(p)) for l in range(L)]
        np.testing.assert_allclose(to_np(res.cost), lps, rtol=1e-9, atol=1e-14)
    solver = CircleSolver(cost=2.0, method="shift")
    assert solver.plan_capacity(n, n, uniform_equal=True) == n
    np.testing.assert_allclose(to_np(solver.solve(B(U), B(V)).cost), to_np(solve_circle(B(U), B(V)).cost),
                               rtol=1e-14)
    with pytest.raises(ValueError, match="method='shift' requires uniform weights"):
        solve_circle(B(U), B(V[:, :-1]), method="shift")
    with pytest.raises(ValueError, match="b given"):
        solve_circle(B(U), B(V), None, B(np.full(n, 1 / n)), method="shift")


def test_errors_and_defaults():
    with pytest.raises(ValueError, match="method"):
        solve_circle([0.1], [0.2], method="bisect")
    with pytest.raises(ValueError, match="levmed"):
        solve_circle([0.1], [0.2], cost=2.0, method="levmed")
    with pytest.raises(ValueError, match="masses differ"):
        solve_circle([0.1, 0.2], [0.3], [0.5, 0.6], [1.0])
    with pytest.raises(ValueError, match="n_iter"):
        solve_circle([0.1, 0.2], [0.3], cost=2.0, n_iter=0)
    from sliced_transport.backends import get_backend
    from sliced_transport.solvers.circle import _default_n_iter
    nx = get_backend(np.zeros(1))
    assert _default_n_iter(nx, np.zeros(1)) == 55
    assert _default_n_iter(nx, np.zeros(1, np.float32)) == 55
    np.testing.assert_allclose(solve_circle([0, 1], [0, 3]).cost, 0.0)


def test_n_iter_controls_precision():
    rng = np.random.default_rng(15)
    x, y, a, b = rng.random(30), rng.random(20), weights(rng, 30), weights(rng, 20)
    exact = lp(x, y, a, b, Power(2))
    coarse = solve_circle(x, y, a, b, n_iter=8).cost
    assert coarse >= exact - 1e-15
    np.testing.assert_allclose(solve_circle(x, y, a, b, n_iter=40).cost, exact, rtol=1e-9)


def test_circle_solver_object():
    rng = np.random.default_rng(16)
    x, y = rng.random(6), rng.random(9)
    s = CircleSolver(cost=1.5)
    assert s.topology == "circle" and "CircleSolver" in repr(s)
    np.testing.assert_allclose(s.solve(x, y).cost, lp(x, y, None, None, Power(1.5)), rtol=1e-9)
    assert s.plan_capacity(6, 9) == 15 and s.plan_capacity(6, 6, uniform_equal=True) == 6
    assert CircleSolver(method="dss").plan_capacity(6, 6, uniform_equal=True) == 12
    t = np.linspace(0, 1, 11)
    np.testing.assert_allclose(s.quantile(x + 3.0, t), st.quantile(x, t), rtol=0, atol=1e-15)
    assert st.solve_circle is solve_circle


@pytest.mark.parametrize("backend", BACKENDS)
def test_float32(backend):
    rng = np.random.default_rng(17)
    L, n, m = 4, 300, 200
    U, V, a, b = pot_inputs(rng, L, n, m, True)
    Vn = rng.random((L, n))
    for p in [1.0, 1.5, 2.0]:
        ref = ot.wasserstein_circle(U.T, V.T, a, b, p=p)
        res = solve_circle(*[to_b(t, backend, dtype="float32") for t in (U, V, a, b)], cost=p)
        assert to_np(res.cost).dtype == np.float32
        np.testing.assert_allclose(to_np(res.cost), ref, rtol=1e-4)
        ref_u = ot.wasserstein_circle(U.T, Vn.T, p=p)
        res_u = solve_circle(to_b(U, backend, dtype="float32"), to_b(Vn, backend, dtype="float32"), cost=p)
        np.testing.assert_allclose(to_np(res_u.cost), ref_u, rtol=1e-4)


@pytest.mark.skipif(torch is None, reason="torch not installed")
@pytest.mark.parametrize("p", P_VALUES)
@pytest.mark.parametrize("uniform", [False, True])
def test_torch_position_grads_match_pot(p, uniform):
    rng = np.random.default_rng(18)
    L, n = 6, 14
    m = n if uniform else 10
    U = torch.tensor(rng.random((L, n)), requires_grad=True)
    V = torch.tensor(rng.random((L, m)), requires_grad=True)
    wts = (None, None) if uniform else (torch.tensor(weights(rng, n)), torch.tensor(weights(rng, m)))
    ours = solve_circle(U, V, *wts, cost=p).cost
    ref = ot.wasserstein_circle(U.T, V.T, *wts, p=p)
    torch.testing.assert_close(ours, ref, rtol=0, atol=1e-6)
    w = torch.tensor(rng.random(L))
    for go, gr in zip(torch.autograd.grad((ours * w).sum(), (U, V)), torch.autograd.grad((ref * w).sum(), (U, V))):
        torch.testing.assert_close(go, gr, rtol=0, atol=1e-6)


@pytest.mark.skipif(torch is None, reason="torch not installed")
@pytest.mark.parametrize("method", ["auto", "dss"])
def test_torch_weight_grads_match_finite_differences(method):
    rng, rd = np.random.default_rng(23), np.random.default_rng(24)
    for trial in range(25):
        n, m = rng.integers(2, 13, size=2)
        U, V = torch.tensor(rng.random((1, n))), torch.tensor(rng.random((1, m)))
        wa, wb = weights(rng, n), weights(rng, m)
        p = P_VALUES[trial % 4]
        a, b = torch.tensor(wa, requires_grad=True), torch.tensor(wb, requires_grad=True)
        ga, gb = torch.autograd.grad(solve_circle(U, V, a, b, cost=p, method=method).cost.sum(), (a, b))

        def f(aa, bb):
            return solve_circle(U, V, torch.tensor(aa), torch.tensor(bb), cost=p, method=method,
                                check_mass=False).cost.item()

        e = 1e-7
        for w, g, k in ((wa, ga, n), (wb, gb, m)):
            i, j = rd.choice(k, 2, replace=False)
            d = np.zeros(k)
            d[i], d[j] = 1.0, -1.0
            fd = ((f(wa + e * d, wb) - f(wa - e * d, wb)) if w is wa else (f(wa, wb + e * d) - f(wa, wb - e * d))) / (2 * e)
            np.testing.assert_allclose((g[i] - g[j]).item(), fd, rtol=0, atol=1e-6, err_msg=f"trial {trial}")


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_torch_gradcheck():
    rng = np.random.default_rng(19)
    U = torch.tensor(rng.random((2, 6)), requires_grad=True)
    V = torch.tensor(rng.random((2, 5)), requires_grad=True)
    V6 = torch.tensor(rng.random((2, 6)), requires_grad=True)
    wa = torch.tensor(rng.random(6) + 0.2, requires_grad=True)
    wb = torch.tensor(rng.random(5) + 0.2, requires_grad=True)

    def f(u, v, wa, wb, cost, method="auto"):
        return solve_circle(u, v, wa / wa.sum(), wb / wb.sum(), cost=cost, method=method).cost

    for p in [1.5, 2.0, 3.0]:
        assert torch.autograd.gradcheck(lambda *t: f(*t, cost=p), (U, V, wa, wb))
        assert torch.autograd.gradcheck(lambda u, v: solve_circle(u, v, cost=p).cost, (U, V6))
    assert torch.autograd.gradcheck(lambda *t: f(*t, cost=1.0), (U, V, wa, wb))
    assert torch.autograd.gradcheck(lambda *t: f(*t, cost=1.0, method="dss"), (U, V, wa, wb))
    assert torch.autograd.gradcheck(lambda u, v: solve_circle(u, v, cost=1.0).cost, (U, V6))
    h = Convex(even_h("logcosh", "torch"))
    assert torch.autograd.gradcheck(lambda *t: f(*t, cost=h), (U, V, wa, wb))


@pytest.mark.skipif(torch is None, reason="torch not installed")
@pytest.mark.parametrize("p", [1.0, 2.0])
def test_torch_weight_gradient_in_forward_mode(p):
    rng = np.random.default_rng(3)
    u, v, a, b = (torch.tensor(rng.random(k)) for k in (6, 5, 6, 5))
    a, b, da = a / a.sum(), b / b.sum(), torch.tensor(rng.random(6))

    def cost(a):
        return solve_circle(u, v, a, b, cost=p).cost

    _, forward = torch.func.jvp(cost, (a,), (da,))
    torch.testing.assert_close(forward, torch.func.grad(cost)(a) @ da)


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_torch_plan_and_shift_carry_no_grad():
    U = torch.rand(2, 5, dtype=torch.float64, requires_grad=True)
    V = torch.rand(2, 7, dtype=torch.float64, requires_grad=True)
    for kw in ({}, {"cost": 1.0}, {"method": "dss"}):
        for v in (V, V[:, :5]):
            res = solve_circle(U, v, return_plan=True, **kw)
            assert res.cost.requires_grad
            assert not res.plan.w.requires_grad and not res.shift.requires_grad


@needs_cuda
@pytest.mark.parametrize("weighted", [False, True])
def test_cuda_matches_cpu(weighted):
    rng = np.random.default_rng(20)
    L, n = 16, 120
    m = 90 if weighted else n
    U, V, a, b = pot_inputs(rng, L, n, m, weighted)
    for p in [1.0, 2.0, 2.5]:
        cpu = solve(("torch"), U, V, a, b, cost=p, return_plan=True)
        gpu = solve("torch", U, V, a, b, device="cuda", cost=p, return_plan=True)
        assert gpu.cost.device.type == "cuda" and gpu.plan.i.device.type == "cuda"
        torch.testing.assert_close(gpu.cost.cpu(), cpu.cost, rtol=1e-12, atol=1e-14)
        torch.testing.assert_close(gpu.plan.to_dense().cpu(), cpu.plan.to_dense(), rtol=0, atol=1e-14)


@needs_cuda
def test_no_host_sync_on_cuda():
    U = torch.rand(8, 50, dtype=torch.float64, device="cuda", requires_grad=True)
    V = torch.rand(8, 40, dtype=torch.float64, device="cuda", requires_grad=True)
    b = torch.full((40,), 1 / 40, dtype=torch.float64, device="cuda")
    solve_circle(U, V, None, b)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for args, p in (((U, V, None, b), 2.0), ((U, V, None, b), 1.0), ((U, U.detach().roll(1, -1)), 2.0)):
            res = solve_circle(*args, cost=p, return_plan=True)
            res.cost.sum().backward()
            res.plan.to_dense()
    finally:
        torch.cuda.set_sync_debug_mode(0)


@pytest.mark.skipif(torch is None, reason="torch not installed")
def test_torch_compile_smoke():
    torch._dynamo.reset()
    U = torch.rand(3, 12, dtype=torch.float64)
    V = torch.rand(3, 9, dtype=torch.float64)
    f = lambda u, v: solve_circle(u, v, cost=2.0, n_iter=20).cost
    try:
        out = torch.compile(f, backend="aot_eager", fullgraph=True)(U, V)
    except Exception as e:
        pytest.skip(f"torch.compile unavailable: {str(e).splitlines()[0][:120]}")
    torch.testing.assert_close(out, f(U, V), rtol=1e-12, atol=1e-14)


DUAL_WEIGHTS = {
    "random": lambda rng, n: rng.random(n) + 0.1,
    "zeros": lambda rng, n: (rng.random(n) + 0.1) * (np.arange(n) % 3 > 0) + (n == 1),
    "equal": lambda rng, n: np.ones(n),
    "multiples": lambda rng, n: rng.integers(1, 4, n).astype(float),
}


@pytest.mark.parametrize("backend", [b for b in BACKENDS if b != "numpy"])
@pytest.mark.parametrize("kind", DUAL_WEIGHTS)
@pytest.mark.parametrize("p, method", [(1.0, "levmed"), (1.0, "dss"), (2.0, "dss"), (3.0, "dss")])
def test_weight_gradient_is_an_optimal_dual(backend, kind, p, method):
    """Feasible potentials that reach the cost are exactly the subgradients in the weights, also at ties and zeros."""
    rng = np.random.default_rng(7)
    for n, m in [(1, 4), (3, 6), (6, 6), (8, 5)]:
        x, y = rng.random(n), rng.random(m)
        a, b = DUAL_WEIGHTS[kind](rng, n), DUAL_WEIGHTS[kind](rng, m)
        a, b = a / a.sum(), b / b.sum()
        if backend == "torch":
            wa, wb = (torch.tensor(w, requires_grad=True) for w in (a, b))
            cost = solve_circle(torch.tensor(x), torch.tensor(y), wa, wb, cost=p, method=method).cost
            phi, psi = (g.numpy() for g in torch.autograd.grad(cost, (wa, wb)))
            cost = cost.item()
        else:
            cost, (phi, psi) = jax.value_and_grad(
                lambda a, b: solve_circle(jnp.asarray(x), jnp.asarray(y), a, b, cost=p, method=method).cost,
                argnums=(0, 1))(jnp.asarray(a), jnp.asarray(b))
            phi, psi = np.asarray(phi), np.asarray(psi)
        assert (phi[:, None] + psi[None] - geo(x, y) ** p).max() < 1e-12
        np.testing.assert_allclose(a @ phi + b @ psi, cost, atol=1e-12)


@pytest.mark.skipif(jax is None or torch is None, reason="jax and torch needed")
def test_jax_grad_matches_torch():
    rng = np.random.default_rng(21)
    U, V, a, b = pot_inputs(rng, 4, 10, 7, True)
    for p in [1.0, 2.0, 3.0]:
        g = jax.grad(lambda u, v, a: solve_circle(u, v, a, jnp.asarray(b), cost=p).cost.sum(), argnums=(0, 1, 2))(
            jnp.asarray(U), jnp.asarray(V), jnp.asarray(a))
        Ut, Vt, at = (torch.tensor(t, requires_grad=True) for t in (U, V, a))
        gt = torch.autograd.grad(solve_circle(Ut, Vt, at, torch.tensor(b), cost=p).cost.sum(), (Ut, Vt, at))
        for gj, gtt in zip(g, gt):
            np.testing.assert_allclose(np.asarray(gj), gtt.numpy(), rtol=1e-10, atol=1e-12)
    Vn = rng.random((4, 10))
    g = jax.grad(lambda u: solve_circle(u, jnp.asarray(Vn), cost=2.0).cost.sum())(jnp.asarray(U))
    Ut = torch.tensor(U, requires_grad=True)
    gt, = torch.autograd.grad(solve_circle(Ut, torch.tensor(Vn), cost=2.0).cost.sum(), Ut)
    np.testing.assert_allclose(np.asarray(g), gt.numpy(), rtol=1e-10, atol=1e-12)


@pytest.mark.skipif(jax is None, reason="jax not installed")
def test_jax_jit_plan_static_shapes_and_vmap():
    rng = np.random.default_rng(22)
    U, V, a, b = pot_inputs(rng, 5, 11, 8, True)
    f = jax.jit(lambda u, v, a, b: solve_circle(u, v, a, b, cost=2.0, return_plan=True))
    res = f(*(jnp.asarray(t) for t in (U, V, a, b)))
    assert res.plan.i.shape == (5, 19) and res.shift.shape == (5,)
    ref = solve_circle(U, V, a, b, cost=2.0, return_plan=True)
    np.testing.assert_allclose(np.asarray(res.plan.to_dense()), ref.plan.to_dense(), atol=1e-14)
    g = jax.vmap(lambda u, v: solve_circle(u, v, jnp.asarray(a), jnp.asarray(b), cost=1.5).cost)
    np.testing.assert_allclose(np.asarray(g(jnp.asarray(U), jnp.asarray(V))),
                               solve_circle(U, V, a, b, cost=1.5).cost, rtol=1e-12)
    for p in [1.0, 2.0]:
        Vn = jnp.asarray(rng.random((5, 11)))
        gv = jax.vmap(jax.grad(lambda u, v: solve_circle(u, v, cost=p).cost))(jnp.asarray(U), Vn)
        gb = jax.grad(lambda u: solve_circle(u, Vn, cost=p).cost.sum())(jnp.asarray(U))
        np.testing.assert_allclose(np.asarray(gv), np.asarray(gb), rtol=1e-12, atol=1e-15)


def _cost_of_cut(u, v, a, b, p, t):
    """W_p^p between u and v lifted to the line, v's levels shifted down by t (sorted inputs, total mass 1)."""
    ca, periods = np.cumsum(a), range(-2, 3)
    lifted, levels = (np.concatenate([x + k for k in periods]) for x in (v, np.cumsum(b)))
    levels = levels - t
    grid = np.unique(np.concatenate([[0, 1], ca[ca < 1], levels[(levels > 0) & (levels < 1)]]))
    mid = (grid[1:] + grid[:-1]) / 2
    x = u[np.minimum(np.searchsorted(ca, mid), len(u) - 1)]
    y = lifted[np.minimum(np.searchsorted(levels, mid), len(lifted) - 1)]
    return np.sum(np.diff(grid) * abs(x - y) ** p)


@pytest.mark.parametrize("kind", ["random", "ties", "zeros"])
@pytest.mark.parametrize("dtype,atol", [(np.float64, 1e-13), (np.float32, 5e-7)])
def test_dss_reaches_the_best_of_all_kinks(kind, dtype, atol):
    rng = np.random.default_rng(0)
    for _ in range(25):
        weights = []
        for k in rng.integers(1, 8, 2):
            w = rng.random(k) if kind == "random" else rng.integers(kind == "ties", 4, k).astype(float)
            w[0] += 1
            weights.append(w / w.sum())
        a, b = weights
        u, v = (np.sort(np.round(rng.random(len(w)) * 16) / 16) for w in weights)
        kinks = np.cumsum(np.append(0, b))[:, None] - np.cumsum(np.append(0, a))
        for p in (1.5, 2, 3):
            best = min(_cost_of_cut(u, v, a, b, p, t) for t in np.unique(np.append(kinks, [kinks - 1, kinks + 1]))
                       if abs(t) <= 1)
            got = st.solve_circle(*(x.astype(dtype) for x in (u, v, a, b)), cost=p, method="dss").cost
            np.testing.assert_allclose(got, best, atol=atol, rtol=0)


@pytest.mark.parametrize("library", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("solver", [st.CircleSolver(1), st.CircleSolver(2), st.CircleSolver(3), st.LinearCircleSolver(2)])
def test_problems_without_mass_cost_zero(library, solver):
    """As on the line: a row of the batch whose weights are all 0 costs 0 and leaves the other rows unchanged."""
    module = pytest.importorskip({"jax": "jax.numpy"}.get(library, library))
    u, w = np.array([0.1, 0.4, 0.7]), np.array([[0.0, 0.0, 0.0], [0.2, 0.3, 0.5]])
    arrays = [module.asarray(z) for z in (u, (u + 0.13) % 1, w, w[:, ::-1].copy())]
    cost = np.asarray(solver.solve(*arrays).cost)
    alone = np.asarray(solver.solve(*arrays[:2], *(z[1] for z in arrays[2:])).cost)
    assert cost[0] == 0
    np.testing.assert_allclose(cost[1], alone, rtol=1e-6)
