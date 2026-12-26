# SPDX-License-Identifier: MIT
"""Partial and unbalanced OT on the line and sliced: exact references, optimality conditions, gradients, errors."""

import itertools
import warnings

import numpy as np
import ot
import pytest

import sliced_transport as st
from sliced_transport.solvers.unbalanced import LinePotentials, solve_dual

try:
    import jax

    jax.config.update("jax_enable_x64", True)
except ImportError:
    pass

INF = float("inf")


def clouds(seed, n=40, m=30, d=3):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)), rng.normal(size=(m, d)) * 1.3 + 0.7, rng.random(n) + 0.1, 2 * rng.random(m) + 0.1


@pytest.mark.parametrize("p", [1, 1.5, 2, 3])
@pytest.mark.parametrize("ties", [False, True])
def test_partial_matches_the_linear_program(p, ties):
    rng = np.random.default_rng(int(10 * p) + ties)
    for _ in range(5):
        n, m = rng.integers(3, 11, 2)
        u, v = 2 * rng.normal(size=(3, n)), rng.normal(size=(3, m)) + 1
        if ties:
            u, v = np.round(u), np.round(v)
        for k in range(1, min(n, m) + 1):
            res = st.PartialLineSolver(k, cost=p).solve(u, v, return_plan=True)
            for row in range(3):
                M = np.abs(u[row][:, None] - v[row]) ** p
                exact = ot.partial.partial_wasserstein2(np.ones(n), np.ones(m), M, m=k) / max(n, m)
                np.testing.assert_allclose(res.cost[row], exact, atol=1e-9)
                P = res.plan[row].to_dense() * max(n, m)
                assert P.sum(0).max() <= 1 + 1e-12 and P.sum(1).max() <= 1 + 1e-12
                np.testing.assert_allclose([P.sum(), (P * M).sum()], [k, exact * max(n, m)], atol=1e-9)


def test_partial_penalty_is_the_best_number_of_pairs():
    X, Y, _, _ = clouds(0, d=1)
    u, v = X[:, 0], Y[:, 0]
    costs = [st.PartialLineSolver(k).solve(u, v).cost for k in range(1, 31)]
    for lam in (1e-3, 0.02, 0.3, 50.0):
        totals = [lam * 70 / 40] + [c + lam * (70 - 2 * k) / 40 for k, c in enumerate(costs, 1)]
        np.testing.assert_allclose(st.PartialLineSolver(penalty=lam).solve(u, v).cost, min(totals), rtol=1e-12)


def test_partial_with_all_points_is_ot():
    X, Y, _, _ = clouds(1, 30, 30)
    np.testing.assert_allclose(st.sliced_partial_ot(X, Y, n_matched=30, rng=0),
                               st.sliced_cost(X, Y, rng=0, split_mean=False), rtol=1e-12)


def test_partial_ignores_outliers_and_gives_plans():
    X = np.random.default_rng(0).normal(size=(50, 2))
    Y = np.concatenate([X[:45], np.full((5, 2), 100.0)])
    assert st.sliced_partial_ot(X, Y, n_matched=45, rng=0) == 0
    assert st.sliced_cost(X, Y, rng=0) > 100
    value, plan = st.lifted_partial_ot(X, Y, n_matched=45, rng=0)
    P = plan.to_dense()
    np.testing.assert_allclose(value, 0, atol=1e-12)
    np.testing.assert_allclose(np.diag(P)[:45], 1 / 50)
    assert np.all(P[:, 45:] == 0)


@pytest.mark.parametrize("reg_m", [0.1, 1.0, (0.5, 4.0), (INF, 1.0), (1.0, INF), 100.0])
@pytest.mark.parametrize("p", [1, 1.5, 2])
def test_unbalanced_optimality(reg_m, p):
    """Feasible potentials whose dual value equals the cost: a proof of optimality that needs no other solver."""
    X, Y, a, b = clouds(2, d=1)
    u, v, solver = X[:, 0], Y[:, 0], st.UnbalancedLineSolver(reg_m, p, rtol=1e-6, max_iter=400)
    res = solver.solve(u, v, a, b, return_plan=True)
    f, g, gap = solve_dual(LinePotentials(u[None], v[None], solver.cost), a[None], b[None], solver.reg_m, 1e-6, 400)
    f, g, M = f[0], g[0], np.abs(u[:, None] - v) ** p
    assert np.all(f[:, None] + g <= M + 1e-9) and gap[0] <= 1e-6
    dual = sum(np.sum(w * z) if rho == INF else rho * np.sum(w * -np.expm1(-z / rho))
               for w, z, rho in zip((a, b), (f, g), solver.reg_m))
    P = res.plan.to_dense()
    primal = np.sum(P * M)
    for w, new, rho in zip((a, b), (P.sum(1), P.sum(0)), solver.reg_m):
        if rho == INF:
            np.testing.assert_allclose(new, w, rtol=1e-9)
        else:
            primal += rho * np.sum(np.where(new > 0, new * np.log(np.maximum(new, 1e-300) / w), 0) - new + w)
    np.testing.assert_allclose(res.cost, primal, rtol=1e-9)
    assert dual <= primal * (1 + 1e-9) and primal - dual <= 2e-6 * primal


def test_unbalanced_limits():
    X, Y, a, b = clouds(3)
    a, b = a / a.sum(), b / b.sum()
    kw = dict(rng=0, n_projections=20)
    exact = st.sliced_cost(X, Y, a, b, split_mean=False, **kw)
    np.testing.assert_allclose(st.sliced_unbalanced_ot(X, Y, a, b, reg_m=1e6, **kw), exact, rtol=1e-4)
    np.testing.assert_allclose(st.unbalanced_sliced_ot(X, Y, a, b, reg_m=1e6, **kw), exact, rtol=1e-4)
    assert st.sliced_unbalanced_ot(X, Y, reg_m=1.0, **kw) <= st.unbalanced_sliced_ot(X, Y, reg_m=1.0, **kw) + 1e-6
    np.testing.assert_allclose(st.sliced_unbalanced_ot(X, X, reg_m=1.0, rng=0), 0, atol=1e-12)


def test_unbalanced_sliced_matches_a_direct_minimization():
    """The reweighting of all slices together, against L-BFGS on log weights."""
    from scipy.optimize import minimize

    X, Y, _, _ = clouds(4, 8, 7, 2)
    theta = st.SphereIID().sample(6, 2, rng=0, like=X)
    value, A, B = st.unbalanced_sliced_ot(X, Y, reg_m=1.0, theta=theta, rtol=1e-8, return_weights=True)
    np.testing.assert_allclose(A.sum(), B.sum(), rtol=1e-9)

    def primal(z):
        A, B = np.exp(z[:8]) / 8, np.exp(z[8:]) / 7
        B = B * A.sum() / B.sum()
        kl = sum(np.sum(P * np.log(P / w) - P + w) for P, w in ((A, 1 / 8), (B, 1 / 7)))
        return A.sum() * st.sliced_cost(X, Y, A / A.sum(), B / B.sum(), theta=theta, split_mean=False) + kl

    best = min(minimize(primal, x0, method="Nelder-Mead", options=dict(maxiter=4000, fatol=1e-10)).fun
               for x0 in [np.r_[np.log(A * 8), np.log(B * 7)]])
    np.testing.assert_allclose(primal(np.r_[np.log(A * 8), np.log(B * 7)]), value, rtol=1e-6)
    assert best >= value * (1 - 1e-6)


def test_unbalanced_finds_the_outliers():
    X = np.random.default_rng(0).normal(size=(60, 2))
    Y = np.concatenate([np.random.default_rng(1).normal(size=(50, 2)), np.full((10, 2), 30.0)])
    _, _, B = st.unbalanced_sliced_ot(X, Y, reg_m=1.0, rng=0, return_weights=True)
    assert B[50:].max() < 1e-3 * B[:50].min()


def test_unbalanced_agrees_with_pot():
    torch = pytest.importorskip("torch")
    if not hasattr(ot.unbalanced, "sliced_unbalanced_ot"):
        pytest.skip("this POT has no sliced unbalanced OT")
    X, Y, a, b = (torch.tensor(z) for z in clouds(5))
    theta = st.SphereIID().sample(20, 3, rng=0, like=X)
    kw = dict(a=a, b=b, projections=theta.T, numItermax=500)
    np.testing.assert_allclose(st.sliced_unbalanced_ot(X, Y, a, b, reg_m=10.0, theta=theta),
                               ot.unbalanced.sliced_unbalanced_ot(X, Y, 10.0, **kw), rtol=1e-3)
    np.testing.assert_allclose(st.unbalanced_sliced_ot(X, Y, a, b, reg_m=10.0, theta=theta),
                               ot.unbalanced.unbalanced_sliced_ot(X, Y, 10.0, **kw)[2], rtol=1e-3)


def unbalanced_objective(P, M, a, b, reg_m):
    """Transport cost plus Kullback-Leibler prices of a dense plan, from the definition."""
    total = np.sum(P * M)
    for new, w, rho in ((P.sum(1), a, reg_m[0]), (P.sum(0), b, reg_m[1])):
        if rho == INF:
            np.testing.assert_allclose(new, w, atol=1e-9)
        else:
            total += rho * np.sum(np.where(new > 0, new * np.log(np.maximum(new, 1e-300) / w), 0) - new + w)
    return total


@pytest.mark.parametrize("reweight", ["projection", "once"])
@pytest.mark.parametrize("reduce", ["min", "mean"])
@pytest.mark.parametrize("reg_m", [(1.0, 2.0), (INF, 2.0), (3.0, INF)])
def test_lifted_unbalanced_value_is_the_objective_of_its_plan(reweight, reduce, reg_m):
    X, Y, a, b = clouds(10)
    a[3] = b[5] = 0
    value, plan = st.lifted_unbalanced_ot(X, Y, a, b, reg_m=reg_m, reweight=reweight, reduce=reduce, theta=THETA)
    M = ((X[:, None] - Y) ** 2).sum(-1)
    np.testing.assert_allclose(value, unbalanced_objective(plan.to_dense(), M, np.maximum(a, 1e-300),
                                                           np.maximum(b, 1e-300), reg_m), rtol=1e-9)
    if reduce == "min":
        np.testing.assert_allclose(value, np.min(plan.costs), rtol=1e-9)
    else:
        assert value <= np.mean(plan.costs) * (1 + 1e-9)


def test_lifted_unbalanced_is_an_upper_bound_and_exact_in_one_dimension():
    X, Y, a, b = clouds(11, 20, 15)
    M = ((X[:, None] - Y) ** 2).sum(-1)
    P = ot.unbalanced.mm_unbalanced(a, b, M, (1.0, 1.0), div="kl", numItermax=20000, stopThr=1e-12)
    best = unbalanced_objective(P, M, a, b, (1.0, 1.0))
    for reweight in ("projection", "once"):
        value, _ = st.lifted_unbalanced_ot(X, Y, a, b, reg_m=1.0, reweight=reweight, rng=0)
        assert best * (1 - 1e-3) <= value <= 5 * best
        x, y = X[:, :1], Y[:, :1]
        exact = st.UnbalancedLineSolver(1.0, rtol=1e-8).solve(x[:, 0], y[:, 0], a, b).cost
        np.testing.assert_allclose(st.lifted_unbalanced_ot(x, y, a, b, reg_m=1.0, reweight=reweight, rng=0)[0], exact,
                                   rtol=1e-4)


@pytest.mark.parametrize("kw", [{"n_matched": 12}, {"penalty": 0.7}])
def test_lifted_partial_is_a_matching_and_an_upper_bound(kw):
    X, Y, _, _ = clouds(12, 20, 15)
    M = ((X[:, None] - Y) ** 2).sum(-1)
    value, plan = st.lifted_partial_ot(X, Y, rng=0, **kw)
    P = plan.to_dense() * 20
    assert set(np.unique(P.round(12))) <= {0.0, 1.0} and P.sum(0).max() <= 1 + 1e-12 and P.sum(1).max() <= 1 + 1e-12
    lam = kw.get("penalty", 0.0)
    np.testing.assert_allclose(value, ((P * M).sum() + lam * (35 - 2 * P.sum())) / 20, rtol=1e-12)
    pairs = [12] if "n_matched" in kw else range(1, 16)
    best = min(ot.partial.partial_wasserstein2(np.ones(20), np.ones(15), M, m=k) + lam * (35 - 2 * k) for k in pairs)
    assert best / 20 <= value * (1 + 1e-9)
    x, y = X[:, :1], Y[:, :1]
    np.testing.assert_allclose(st.lifted_partial_ot(x, y, rng=0, **kw)[0],
                               st.PartialLineSolver(**kw).solve(x[:, 0], y[:, 0]).cost, rtol=1e-12)


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_lifted_gradients_hold_the_plan_fixed(backend):
    X, Y, a, b = clouds(13)
    if backend == "torch":
        torch = pytest.importorskip("torch")

        def gradient(f):
            Z = torch.tensor(X, requires_grad=True)
            return torch.autograd.grad(f(Z, torch.tensor(Y))[0], Z)[0].numpy()
    else:
        jax = pytest.importorskip("jax")

        def gradient(f):
            return np.asarray(jax.grad(lambda Z: f(Z, jax.numpy.asarray(Y))[0])(jax.numpy.asarray(X)))
    for f in (lambda X, Y: st.lifted_partial_ot(X, Y, penalty=0.5, theta=THETA),
              lambda X, Y: st.lifted_unbalanced_ot(X, Y, reg_m=1.0, theta=THETA),
              lambda X, Y: st.lifted_unbalanced_ot(X, Y, reg_m=1.0, theta=THETA, reweight="once")):
        P = f(X, Y)[1].to_dense()
        np.testing.assert_allclose(gradient(f), 2 * (P.sum(1)[:, None] * X - P @ Y), atol=1e-6)


THETA = st.SphereIID().sample(8, 3, rng=0, like=np.zeros((1, 3)))
LOSSES = {
    "partial": lambda X, Y, a, b: st.sliced_partial_ot(X, Y, n_matched=15, theta=THETA),
    "penalty": lambda X, Y, a, b: st.sliced_partial_ot(X, Y, penalty=0.2, theta=THETA),
    "SUOT": lambda X, Y, a, b: st.sliced_unbalanced_ot(X, Y, a, b, reg_m=(1.0, 2.0), theta=THETA, rtol=1e-9),
    "SUOT, one side": lambda X, Y, a, b: st.sliced_unbalanced_ot(X, Y, a, b, reg_m=(INF, 2.0), theta=THETA, rtol=1e-9),
    "USOT": lambda X, Y, a, b: st.unbalanced_sliced_ot(X, Y, a, b, reg_m=(1.0, 2.0), theta=THETA, rtol=1e-9),
}


@pytest.mark.parametrize("name", LOSSES)
@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_gradients_match_finite_differences(name, backend):
    loss, inputs = LOSSES[name], clouds(6)
    rng = np.random.default_rng(0)
    argnums = (0, 1) if name in ("partial", "penalty") else (0, 1, 2, 3)
    if backend == "torch":
        torch = pytest.importorskip("torch")
        Z = [torch.tensor(z, requires_grad=True) for z in inputs]
        grads = [g.numpy() for g in torch.autograd.grad(loss(*Z), [Z[k] for k in argnums])]
    else:
        jax = pytest.importorskip("jax")
        grads = [np.asarray(g) for g in jax.grad(loss, argnums)(*map(jax.numpy.asarray, inputs))]
    for k, grad in zip(argnums, grads):
        E = rng.normal(size=grad.shape)
        plus, minus = list(inputs), list(inputs)
        plus[k], minus[k] = inputs[k] + 1e-5 * E, inputs[k] - 1e-5 * E
        np.testing.assert_allclose(np.sum(grad * E), (loss(*plus) - loss(*minus)) / 2e-5, rtol=2e-2, atol=2e-3)


@pytest.mark.parametrize("name", LOSSES)
def test_torch_float32(name):
    torch = pytest.importorskip("torch")
    inputs = clouds(6)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    value = LOSSES[name](*(torch.tensor(z, dtype=torch.float32, device=device) for z in inputs))
    assert value.dtype == torch.float32 and value.device.type == device
    np.testing.assert_allclose(value.cpu(), LOSSES[name](*inputs), rtol=1e-4)


def test_batches_and_automatic_slices():
    X = np.random.default_rng(0).normal(size=(4, 20, 3))
    Y = X[0] + 1
    one = [st.sliced_partial_ot(x, Y, n_matched=10, theta=THETA) for x in X]
    np.testing.assert_allclose(st.sliced_partial_ot(X, Y, n_matched=10, theta=THETA), one)
    one = [st.sliced_unbalanced_ot(x, Y, reg_m=1.0, theta=THETA, rtol=1e-9) for x in X]
    np.testing.assert_allclose(st.sliced_unbalanced_ot(X, Y, reg_m=1.0, theta=THETA, rtol=1e-9), one, rtol=1e-8)
    assert st.sliced_partial_ot(X[0], Y, n_matched=10, n_projections="auto", rng=0) > 0


def test_a_missed_tolerance_is_reported():
    X, Y, _, _ = clouds(7)
    with pytest.warns(UserWarning, match="duality gap"):
        st.sliced_unbalanced_ot(X, Y, reg_m=0.1, max_iter=1, rng=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        st.sliced_unbalanced_ot(X, Y, reg_m=1.0, rng=0)


PENALTIES = [(st.sliced_unbalanced_ot, {"reg_m": 1.0}), (st.unbalanced_sliced_ot, {"reg_m": (1.0, 2.0)}),
             (st.sliced_partial_ot, {"penalty": 0.7}), (st.lifted_unbalanced_ot, {"reg_m": 1.0}),
             (st.lifted_unbalanced_ot, {"reg_m": 1.0, "reweight": "once"}), (st.lifted_partial_ot, {"penalty": 0.7})]


@pytest.mark.parametrize("f, kw", PENALTIES)
def test_transport_objective(f, kw):
    """The transport part of the same solution: below the full value, and the plan does not change."""
    X, Y, _, _ = clouds(20, 20, 15)
    full, part = f(X, Y, theta=THETA, **kw), f(X, Y, theta=THETA, objective="transport", **kw)
    if isinstance(full, tuple):
        np.testing.assert_array_equal(full[1].to_dense(), part[1].to_dense())
        M = ((X[:, None] - Y) ** 2).sum(-1)
        np.testing.assert_allclose(part[0], np.sum(part[1].to_dense() * M), rtol=1e-12)
        full, part = full[0], part[0]
    assert 0 < part < full
    with pytest.raises(ValueError, match="objective must be"):
        f(X, Y, theta=THETA, objective="total", **kw)


def test_transport_objective_of_the_solvers():
    X, Y, a, b = clouds(21, d=1)
    M = (X - Y.T) ** 2
    for solver, w in ((st.UnbalancedLineSolver(1.0, objective="transport"), (a, b)),
                      (st.PartialLineSolver(penalty=0.7, objective="transport"), ())):
        res = solver.solve(X[:, 0], Y[:, 0], *w, return_plan=True)
        np.testing.assert_allclose(res.cost, np.sum(res.plan.to_dense() * M), rtol=1e-9)
    kw = dict(rng=0, n_matched=10)
    np.testing.assert_array_equal(st.sliced_partial_ot(X, Y, **kw), st.sliced_partial_ot(X, Y, objective="transport", **kw))
    with pytest.raises(ValueError, match="needs the plan"):
        st.sliced_cost(X, Y, ground_cost="euclidean", solver=st.UnbalancedLineSolver(1.0, objective="transport"))


def test_transport_objective_gradient_holds_the_masses_fixed():
    torch = pytest.importorskip("torch")
    X, Y, a, b = (torch.tensor(z) for z in clouds(22))
    theta = torch.tensor(THETA)
    X.requires_grad_()
    st.sliced_unbalanced_ot(X, Y, a, b, reg_m=1.0, objective="transport", theta=theta).backward()
    part, X.grad = X.grad, None
    st.sliced_unbalanced_ot(X, Y, a, b, reg_m=1.0, theta=theta).backward()
    torch.testing.assert_close(part, X.grad)


def test_errors():
    X, Y, a, b = clouds(8)
    with pytest.raises(ValueError, match="exactly one"):
        st.sliced_partial_ot(X, Y)
    with pytest.raises(ValueError, match="cannot match 31"):
        st.sliced_partial_ot(X, Y, n_matched=31)
    with pytest.raises(ValueError, match="positive integer"):
        st.PartialLineSolver(2.5)
    with pytest.raises(ValueError, match="penalty must be positive"):
        st.PartialLineSolver(penalty=-1)
    with pytest.raises(TypeError, match="no weights"):
        st.sliced_partial_ot(X, Y, n_matched=3, a=a)
    with pytest.raises(ValueError, match="takes no weights"):
        st.PartialLineSolver(3).solve(X[:, 0], Y[:, 0], a, b)
    with pytest.raises(TypeError, match="adds up over the pairs"):
        st.PartialLineSolver(3, cost=st.Orlicz())
    for reg_m in (0, -1, "a", (1, 2, 3)):
        with pytest.raises(ValueError, match="reg_m"):
            st.sliced_unbalanced_ot(X, Y, reg_m=reg_m)
    with pytest.raises(ValueError, match="ordinary problem"):
        st.UnbalancedLineSolver(INF)
    with pytest.raises(ValueError, match="nonnegative"):
        st.sliced_unbalanced_ot(X, Y, -a, b, reg_m=1)
    with pytest.raises(TypeError, match="no cost"):
        st.sliced_unbalanced_ot(X, Y, reg_m=1, cost=2)
    with pytest.raises(TypeError, match="lifted_unbalanced_ot"):
        st.sliced_unbalanced_ot(X, Y, reg_m=1.0, ground_cost="euclidean")
    with pytest.raises(TypeError, match="no weights"):
        st.lifted_partial_ot(X, Y, n_matched=3, a=a)
    with pytest.raises(ValueError, match="reweight"):
        st.lifted_unbalanced_ot(X, Y, reg_m=1.0, reweight="twice")
    sphere = X / np.linalg.norm(X, axis=1, keepdims=True)
    with pytest.raises(ValueError, match="line"):
        st.unbalanced_sliced_ot(sphere, sphere, reg_m=1, projection=st.SphereToCircle())
    with pytest.raises(ValueError, match="circle"):
        st.sliced_partial_ot(sphere, sphere, n_matched=3, projection=st.SphereToCircle())
    X[0, 0] = np.nan
    for call in (lambda: st.sliced_partial_ot(X, Y, n_matched=3), lambda: st.unbalanced_sliced_ot(X, Y, reg_m=1)):
        with pytest.raises(ValueError, match="NaN"):
            call()


def test_jit_is_refused():
    jax = pytest.importorskip("jax")
    X, Y, _, _ = clouds(9)
    for loss in ("partial", "SUOT", "USOT"):
        with pytest.raises(ValueError, match="jit"):
            jax.jit(lambda X, loss=loss: LOSSES[loss](X, Y, None, None))(X)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("reduce", ["min", "mean"])
def test_lifted_partial_with_no_pair(backend, reduce):
    """A penalty smaller than every cost: nothing moves, and the value is the price of all the mass."""
    X, Y, theta = np.zeros((2, 2)), np.full((3, 2), 10.0), np.array([[1.0, 0.0], [0.6, 0.8]])
    if backend != "numpy":
        library = pytest.importorskip("torch" if backend == "torch" else "jax.numpy")
        X, Y, theta = library.asarray(X), library.asarray(Y), library.asarray(theta)
    value, plan = st.lifted_partial_ot(X, Y, penalty=0.1, reduce=reduce, theta=theta)
    assert float(value) == pytest.approx(0.1 * 5 / 3, rel=1e-6)
    assert float(plan.to_dense().sum()) == 0
    value, _ = st.lifted_partial_ot(X, Y, penalty=0.1, reduce=reduce, theta=theta, objective="transport")
    assert float(value) == 0


@pytest.mark.parametrize("library", ["numpy", "torch", "jax.numpy"])
@pytest.mark.parametrize("penalty", [0.05, 1.0, 1e9])
def test_lifted_partial_price_of_an_averaged_plan(library, penalty):
    """The value of ``reduce="mean"`` is the cost of the returned plan, with the price of its unmatched mass."""
    make = pytest.importorskip(library).asarray
    rng = np.random.default_rng(3)
    X, Y = rng.normal(size=(9, 2)), rng.normal(size=(7, 2))
    angles = np.arange(5) * np.pi / 5
    options = dict(penalty=penalty, theta=make(np.stack([np.cos(angles), np.sin(angles)], 1)))
    for reduce in ("mean", st.SmallestK(2), "min"):
        value, plan = st.lifted_partial_ot(make(X), make(Y), reduce=reduce, **options)
        P = np.asarray(plan.to_dense())
        cost = (P * ((X[:, None] - Y[None]) ** 2).sum(-1)).sum() + penalty * ((9 + 7) / 9 - 2 * P.sum())
        np.testing.assert_allclose(float(value), cost, rtol=1e-7)


@pytest.mark.parametrize("u, v", [([0.3], [0.0, 1.0, 3.0]), ([-1.0, 1.0], [-2.0, 2.0])])
def test_gradient_with_one_fixed_side_and_a_first_plan_already_best(u, v):
    torch = pytest.importorskip("torch")
    solver = st.UnbalancedLineSolver((1.0, np.inf), rtol=1e-9)
    u, v = np.array(u), np.array(v)
    cost = lambda b: float(solver.solve(u, v, None, b).cost)
    b = np.full(len(v), 1 / len(v))
    want = [(cost(b + h) - cost(b - h)) / 2e-5 for h in 1e-5 * np.eye(len(v))]
    w = torch.tensor(b, requires_grad=True)
    solver.solve(torch.tensor(u), torch.tensor(v), None, w).cost.backward()
    np.testing.assert_allclose(w.grad, want, atol=1e-5)


@pytest.mark.parametrize("reg_m", [0.1, 1.0, (0.1, np.inf)])
@pytest.mark.parametrize("weight", [0.0, 1.0])
def test_a_point_far_on_the_left_or_on_the_right(reg_m, weight):
    rng = np.random.default_rng(0)
    u, v = rng.normal(size=60), rng.normal(size=45) + 1
    a, b = np.r_[np.ones(60), weight] / 60, np.ones(45) / 45
    solver = st.UnbalancedLineSolver(reg_m)
    rho = np.ravel(reg_m)[0]
    without = solver.solve(u, v, a[:-1], b).cost
    for far in (-1e4, 1e4):
        cost = solver.solve(np.r_[u, far], v, a, b).cost
        np.testing.assert_allclose(cost, without + rho * weight / 60, rtol=1e-4)


def test_unbalanced_costs_of_mirrored_heavy_tails():
    C = np.random.default_rng(0).standard_cauchy((2, 60, 50))
    solver = st.UnbalancedLineSolver(0.1)
    np.testing.assert_allclose(solver.solve(*C).cost, solver.solve(*-C).cost, rtol=2e-5)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax.numpy"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_points_without_mass_change_nothing(backend, dtype):
    module = pytest.importorskip(backend)
    rng = np.random.default_rng(0)
    clouds = [([0.0, 2], [-2.0, 2], [1.0, 0], [1.0, 0]), ([0.0, 6], [-6.0, 6, 0.1], [1.0, 0], [0.5, 0, 0.5])]
    clouds += [(rng.normal(size=12), rng.normal(size=10) + 1, rng.random(12) * (rng.random(12) > 0.3),
                rng.random(10) * (rng.random(10) > 0.3)) for _ in range(5)]
    for reg_m in (0.003, 0.05, 1.0):
        solver = st.UnbalancedLineSolver(reg_m)
        for u, v, a, b in (map(np.asarray, cloud) for cloud in clouds):
            exact = solver.solve(u[a > 0], v[b > 0], a[a > 0], b[b > 0]).cost
            result = solver.solve(*(module.asarray(z.astype(dtype)) for z in (u, v, a, b)), return_plan=True)
            np.testing.assert_allclose(float(result.cost), exact, rtol=1e-3)
            np.testing.assert_array_equal(np.asarray(result.plan.to_dense())[a == 0], 0)


@pytest.mark.parametrize("function", [st.sliced_unbalanced_ot, st.unbalanced_sliced_ot])
def test_far_points_in_both_clouds_in_single_precision(function):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(80, 3)), rng.normal(size=(60, 3)) + 0.5
    X[:2] = Y[:2] = -999
    theta = st.SphereIID().sample(20, 3, rng=0, like=X)
    single = [torch.tensor(z, dtype=torch.float32, requires_grad=True) for z in (X, Y)]
    value = function(*single, reg_m=1.0, theta=torch.tensor(theta, dtype=torch.float32))
    value.backward()
    assert value.dtype == torch.float32 and all(torch.isfinite(z.grad).all() for z in single)
    np.testing.assert_allclose(value.item(), function(X, Y, reg_m=1.0, theta=theta), rtol=1e-3)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax.numpy"])
def test_price_of_a_nearly_empty_point_in_single_precision(backend):
    module = pytest.importorskip(backend)
    w = module.asarray(np.array([1e4, 1.0], np.float32))
    index = module.asarray(np.array([[0, 1]]))
    solver = st.UnbalancedLineSolver(1.0)
    for mass in (1e-42, 1e-36, 0.0):
        plan = st.Plan1D(index, index, module.asarray(np.array([[mass, 1.0]], np.float32)), 2, 2)
        np.testing.assert_allclose(np.asarray(solver.mass_price(plan, w, w)), [2e4], rtol=1e-6)


@pytest.mark.parametrize("rtol", [np.nan, -1.0])
def test_a_tolerance_that_is_not_a_number_is_refused(rtol):
    with pytest.raises(ValueError, match="rtol must be"):
        st.UnbalancedLineSolver(1.0, rtol=rtol).solve(np.arange(3.0), np.arange(3.0))


def test_the_warning_compares_the_gap_with_rtol():
    import re
    import warnings
    u, v = np.random.default_rng(0).normal(size=(2, 1, 30)) * [[[1.0]], [[2.0]]]
    solve = lambda rtol: st.UnbalancedLineSolver(reg_m=1.0, rtol=rtol, max_iter=3).solve(u, v)
    with pytest.warns(UserWarning, match="rtol") as record:
        solve(0.0)
    gap = float(re.search(r"(\d\.\de[-+]\d+) \(rtol", str(record[0].message))[1])
    with pytest.warns(UserWarning, match="rtol"):
        solve(gap / 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        solve(gap * 2)


@pytest.mark.filterwarnings("ignore:.*rtol")
def test_more_iterations_never_give_a_larger_cost():
    u, v = np.random.default_rng(0).normal(size=(2, 20, 25))
    costs = [st.UnbalancedLineSolver(reg_m=0.3, rtol=0.0, max_iter=k).solve(u, 3 * v + 1).cost for k in range(1, 12)]
    assert (np.diff(costs, axis=0) <= 1e-12).all()


@pytest.mark.parametrize("n", [7, 49])
def test_partial_cost_with_a_very_large_penalty(n):
    """All the points are matched: the rounding of the sum of their masses must not be multiplied by the penalty."""
    X, Y = np.random.default_rng(0).normal(size=(2, n, 2))
    value = st.lifted_partial_ot(X, Y, penalty=1e12, rng=0)[0]
    np.testing.assert_allclose(value, st.lifted_sliced_ot(X, Y, ground_cost="euclidean", reduce="min", rng=0)[0],
                               rtol=1e-9)


@pytest.mark.parametrize("h", [lambda z: (z - 1) ** 2, np.exp])
def test_partial_cost_with_its_minimum_elsewhere_is_refused(h):
    with pytest.raises(ValueError, match="minimum at 0"):
        st.PartialLineSolver(n_matched=3, cost=h).solve(np.arange(5.0), np.arange(4.0) / 2)


def test_partial_cost_may_be_asymmetric_and_not_zero_at_zero():
    """All matchings of 3 of 6 and 5 points are tried."""
    r = np.random.default_rng(0)
    u, v = r.normal(size=6), r.normal(size=5)
    for h in (lambda z: np.where(z > 0, z, -3 * z), lambda z: z * z + 1):
        C = h(u[:, None] - v)
        best = min(C[list(i), list(j)].sum() for i in itertools.combinations(range(6), 3)
                   for j in itertools.permutations(range(5), 3))
        np.testing.assert_allclose(st.PartialLineSolver(n_matched=3, cost=h).solve(u, v).cost, best / 6, rtol=1e-12)


def test_partial_cost_written_with_torch_functions():
    torch = pytest.importorskip("torch")
    r = np.random.default_rng(0)
    u, v = torch.tensor(r.normal(size=6), requires_grad=True), torch.tensor(r.normal(size=5))
    value = st.PartialLineSolver(n_matched=3, cost=lambda z: torch.log(torch.cosh(z))).solve(u, v).cost
    value.backward()
    other = st.PartialLineSolver(n_matched=3, cost=lambda z: np.log(np.cosh(z))).solve(u.detach().numpy(), v.numpy())
    np.testing.assert_allclose(value.item(), other.cost, rtol=1e-12)
    assert u.grad.abs().sum() > 0
