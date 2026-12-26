# SPDX-License-Identifier: MIT
"""Quantile estimators of point clouds: ``quantile=`` in the sliced functions."""

import numpy as np
import pytest

import sliced_transport as st
from sliced_transport.solvers.line import _support_weights

RULES = [st.TrimmedQuantile(0.1), st.GridQuantile(64), st.LinearQuantile(64), st.SplineQuantile(64),
         st.KernelQuantile(0.1, 64)]
IDS = [type(r).__name__ for r in RULES]
LEVEL_RULES = RULES[1:]


def clouds(seed=0, n=30, m=41, d=3):
    rng = np.random.default_rng(seed)
    a, b = rng.random(n), rng.random(m)
    a[[2, 7]] = 0
    theta = rng.normal(size=(5, d))
    theta /= np.linalg.norm(theta, axis=1, keepdims=True)
    return rng.normal(size=(n, d)), rng.normal(size=(m, d)) + 0.5, a / a.sum(), b / b.sum(), theta


def values(rule, u, a=None):
    return np.asarray(rule.distribution(np.asarray(u, float), a)[0])


def test_trimmed_ignores_an_outlier():
    x, y = np.r_[np.arange(9.0), 1e6], np.r_[np.arange(1.0, 10), 1]
    assert st.LineSolver(2, estimator=st.TrimmedQuantile(0.1)).solve(x, y).cost < 1e-12


def test_trimmed_is_the_integral_over_the_kept_levels():
    rng, delta = np.random.default_rng(0), 0.13
    x, y, a, b = rng.normal(size=12), rng.normal(size=17), rng.random(12), rng.random(17)
    a, b = a / a.sum(), b / b.sum()
    t = delta + (1 - 2 * delta) * (np.arange(400_000) + 0.5) / 400_000
    expected = np.mean(np.abs(st.quantile(x, t, a) - st.quantile(y, t, b)) ** 3)
    got = st.LineSolver(3, estimator=st.TrimmedQuantile(delta)).solve(x, y, a, b).cost
    np.testing.assert_allclose(got, expected, rtol=1e-4)


def test_grid_is_exact_at_a_common_multiple():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=6), rng.normal(size=8)
    np.testing.assert_allclose(st.LineSolver(2, estimator=st.GridQuantile(24)).solve(x, y).cost,
                               st.solve_line(x, y).cost)


def test_linear_matches_numpy_interp():
    X, _, a, _, _ = clouds()
    x, t = X[:, 0], (np.arange(64) + 0.5) / 64
    keep = np.argsort(x)[a[np.argsort(x)] > 0]
    np.testing.assert_allclose(values(st.LinearQuantile(64), x, a),
                               np.interp(t, np.cumsum(a[keep]) - a[keep] / 2, x[keep]), atol=1e-12)
    np.testing.assert_allclose(values(st.LinearQuantile(64), x), np.interp(t, (np.arange(30) + 0.5) / 30, np.sort(x)))


def test_spline_is_linear_for_equal_steps_and_goes_through_the_points():
    x = np.arange(10.0)
    np.testing.assert_allclose(values(st.SplineQuantile(64), x), values(st.LinearQuantile(64), x), atol=1e-12)
    y = np.random.default_rng(0).normal(size=16)
    np.testing.assert_allclose(values(st.SplineQuantile(16), y), np.sort(y), atol=1e-12)


def test_kernel_matches_numerical_integration():
    x, h = np.random.default_rng(1).normal(size=7), 0.2
    s = (np.arange(200_000) + 0.5) / 200_000
    q = st.quantile(x, s)
    for k, t in [(0, 0.5 / 8), (3, 3.5 / 8), (7, 7.5 / 8)]:
        z = np.stack([t - s, t + s, t + s - 2]) / h
        weight = np.sum(0.75 * np.clip(1 - z**2, 0, None), 0) / h
        np.testing.assert_allclose(values(st.KernelQuantile(h, 8), x)[k], np.mean(weight * q), atol=1e-4)


@pytest.mark.parametrize("rule", RULES, ids=IDS)
def test_translation_and_equal_clouds(rule):
    X, _, a, _, theta = clouds()
    for w in (None, a):
        z = np.array([1.0, -2.0, 0.5])
        got = st.sliced_cost_details(X, X + z, w, w, theta=theta, quantile=rule).costs
        np.testing.assert_allclose(got, (theta @ z) ** 2, atol=1e-10)
        assert st.sliced_wasserstein(X, X, w, w, theta=theta, quantile=rule) < 1e-7


@pytest.mark.parametrize("rule", LEVEL_RULES, ids=IDS[1:])
def test_monotone_and_inside_the_range(rule):
    X, _, a, _, _ = clouds()
    for w in (None, a):
        q = values(rule, X.T, w)
        assert (np.diff(q) >= -1e-12).all()
        assert (q >= X.min(0)[:, None] - 1e-12).all() and (q <= X.max(0)[:, None] + 1e-12).all()


@pytest.mark.parametrize("rule", RULES, ids=IDS)
def test_zero_weights_have_no_effect_and_uniform_weights_agree(rule):
    X, Y, a, b, theta = clouds()
    kw = dict(theta=theta, quantile=rule)
    far = X.copy()
    far[[2, 7]] = 1e8
    reference = st.sliced_cost(X[a > 0], Y, a[a > 0], b, **kw)
    np.testing.assert_allclose(st.sliced_cost(far, Y, a, b, **kw), reference, rtol=1e-10)
    np.testing.assert_allclose(st.sliced_cost(X, Y, np.full(30, 1 / 30), np.full(41, 1 / 41), **kw),
                               st.sliced_cost(X, Y, **kw), rtol=1e-10)
    np.testing.assert_allclose(st.sliced_cost(X, Y, 3 * a, 3 * b, **kw), 3 * st.sliced_cost(X, Y, a, b, **kw))


@pytest.mark.parametrize("rule", RULES, ids=IDS)
def test_close_to_exact_and_one_point(rule):
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(400, 2)), rng.normal(size=(300, 2)) + 2
    fine = st.TrimmedQuantile(0.001) if rule is RULES[0] else type(rule)(n_levels=2000)
    np.testing.assert_allclose(st.sliced_wasserstein(X, Y, rng=0, quantile=fine),
                               st.sliced_wasserstein(X, Y, rng=0, split_mean=False), rtol=0.02)
    np.testing.assert_allclose(st.sliced_cost(X[:1], Y[:1], theta=np.eye(2), quantile=rule),
                               np.mean((X[0] - Y[0]) ** 2))


@pytest.mark.parametrize("rule", RULES, ids=IDS)
def test_batches_chunks_and_streams(rule):
    X, Y, a, b, theta = clouds()
    kw = dict(theta=theta, quantile=rule)
    one = st.sliced_cost(X, Y, a, b, **kw)
    np.testing.assert_allclose(st.sliced_cost(np.stack([X, 2 * X]), Y, a, b, **kw)[0], one)
    np.testing.assert_allclose(st.sliced_cost(X, Y, a, b, chunk_size=2, **kw), one)
    mu = st.SlicedStream(3, st.StoreAll(), theta=theta)
    mu.update(X)
    np.testing.assert_allclose(st.stream_sliced_cost(mu, Y, None, b, quantile=rule), st.sliced_cost(X, Y, None, b, **kw))


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("rule", RULES, ids=IDS)
def test_plan_at_the_points(rule, weighted):
    X, Y, *_ = clouds()
    rng = np.random.default_rng(1)
    a = b = None
    if weighted:
        a, b = rng.dirichlet(np.ones(30)), rng.dirichlet(np.ones(41))
        a[3] = 0.0
        a /= a.sum()
    solver, theta = st.LineSolver(2, estimator=rule), rng.normal(size=(6, 3))
    P = st.sliced_plan(X, Y, a, b, theta=theta, solver=solver, return_slices=True)
    dense = P.slices.to_dense()
    assert (dense >= 0).all() and dense.shape == (6, 30, 41)
    np.testing.assert_allclose(dense.sum((1, 2)), 1, atol=1e-12)
    if weighted:
        assert dense[:, 3].max() == 0
    np.testing.assert_allclose(P.costs, st.sliced_cost_details(X, Y, a, b, theta=theta, solver=solver).costs)
    for l in range(6):
        i, j = np.nonzero(dense[l] > 1e-12)
        u, v = X @ theta[l], Y @ theta[l]
        order = np.lexsort((v[j], u[i]))
        assert (np.diff(v[j][order]) >= -1e-12).all()


@pytest.mark.parametrize("rule", [st.LinearQuantile(4000), st.GridQuantile(6000)], ids=repr)
def test_plan_of_an_interpolation_is_the_exact_plan(rule):
    X, Y, *_ = clouds()
    theta = np.random.default_rng(1).normal(size=(5, 3))
    P = st.sliced_plan(X, Y, theta=theta, solver=st.LineSolver(2, estimator=rule), output="dense")
    assert np.abs(P - st.sliced_plan(X, Y, theta=theta, output="dense")).sum() < 0.02


@pytest.mark.parametrize("rule, error", [(st.LinearQuantile(4096), 0.002), (st.GridQuantile(4096), 0.002),
                                         (st.SplineQuantile(4096), 0.03)], ids=repr)
def test_plan_of_an_interpolation_keeps_the_weights_of_equal_points(rule, error):
    """Rounded data have many equal points; the plan must still give each one its weight."""
    solver = st.LineSolver(estimator=rule)
    x = np.array([0.0, 0, 0, 1])
    np.testing.assert_allclose(solver.solve(x, x + 5, return_plan=True).plan.to_dense().sum(1), 0.25, atol=error)
    rng = np.random.default_rng(0)
    X, Y = np.round(rng.normal(size=(60, 2))), np.round(rng.normal(size=(50, 2)) + 1)
    options = dict(theta=np.eye(2), ground_cost="euclidean")
    value, plan = st.lifted_sliced_ot(X, Y, quantile=rule, **options)
    assert np.abs(plan.to_dense().sum(1) - 1 / 60).sum() < error
    assert np.abs(plan.to_dense().sum(0) - 1 / 50).sum() < error
    np.testing.assert_allclose(value, st.lifted_sliced_ot(X, Y, **options)[0], rtol=error)


def test_weights_of_the_points_against_a_loop():
    rng = np.random.default_rng(2)
    x, atoms, w = rng.normal(size=9), rng.normal(size=14), rng.dirichlet(np.ones(14))
    got = _support_weights(st.backends.get_backend(x), x, None, atoms, w)
    order, q = np.argsort(x), np.argsort(atoms)
    knots = np.cumsum(w[q]) - w[q] / 2
    middle = (x[order][1:] + x[order][:-1]) / 2
    F = np.interp(middle, atoms[q], knots, left=0.0, right=1.0)
    np.testing.assert_allclose(got[order], np.diff(np.r_[0.0, F, 1.0]), atol=1e-14)
    np.testing.assert_allclose(_support_weights(st.backends.get_backend(x), x, None, x, None), 1 / 9)


def test_lifted_plan_with_an_estimator():
    X, Y, *_ = clouds()
    rule = st.KernelQuantile(0.1)
    value, plan = st.lifted_sliced_ot(X, Y, ground_cost="euclidean", quantile=rule, n_projections=20, rng=0)
    C = ((X[:, None] - Y[None]) ** 2).sum(-1)
    np.testing.assert_allclose(value, (plan.to_dense() * C).sum())
    distance, same = st.Lifted(st.Linear(), st.Min(), "euclidean", n_projections=20, quantile=rule)(
        X, Y, rng=0, return_plan=True)
    np.testing.assert_allclose(distance**2, value)
    np.testing.assert_allclose(same.to_dense(), plan.to_dense())
    P = st.sliced_plan(X, Y, quantile=rule, n_projections=20, rng=0)
    np.testing.assert_allclose(st.sliced_barycentric(X, Y, quantile=rule, n_projections=20, rng=0), P.barycentric(Y))


def test_errors():
    X, Y, _, _, _ = clouds()
    with pytest.raises(ValueError, match="not both"):
        st.sliced_cost(X, Y, solver=st.LineSolver(2), quantile=st.LinearQuantile())
    with pytest.raises(ValueError, match="on the line"):
        st.sliced_cost(X, Y, projection=st.SphereToCircle(), quantile=st.LinearQuantile())
    with pytest.raises(TypeError, match="quantile estimator of point clouds"):
        st.sliced_cost(X, Y, quantile=st.KLL())
    for bad in (lambda: st.TrimmedQuantile(0.5), lambda: st.KernelQuantile(0), lambda: st.GridQuantile(0)):
        with pytest.raises(ValueError):
            bad()


@pytest.mark.parametrize("rule", RULES, ids=IDS)
def test_torch(rule):
    torch = pytest.importorskip("torch")
    X, Y, a, b, theta = clouds()
    T = torch.as_tensor
    for wa, wb in ((None, None), (a, b)):
        ta, tb = (None, None) if wa is None else (T(wa), T(wb))
        got = st.sliced_cost(T(X), T(Y), ta, tb, theta=T(theta), quantile=rule)
        np.testing.assert_allclose(got.numpy(), st.sliced_cost(X, Y, wa, wb, theta=theta, quantile=rule), rtol=1e-10)
        x = T(X).requires_grad_()
        assert torch.autograd.gradcheck(
            lambda x, ta=ta, tb=tb: st.sliced_cost(x, T(Y), ta, tb, theta=T(theta), quantile=rule), x)
    logits = torch.zeros(30, dtype=torch.float64).normal_(generator=torch.Generator().manual_seed(0)).requires_grad_()
    assert torch.autograd.gradcheck(
        lambda z: st.sliced_cost(T(X), T(Y), torch.softmax(z, 0), T(b), theta=T(theta), quantile=rule), logits)
    single = st.sliced_cost(T(X).float(), T(Y).float(), T(a).float(), T(b).float(), theta=T(theta).float(), quantile=rule)
    assert single.dtype == torch.float32
    np.testing.assert_allclose(single.numpy(), st.sliced_cost(X, Y, a, b, theta=theta, quantile=rule), rtol=1e-4)


@pytest.mark.parametrize("rule", RULES, ids=IDS)
def test_jax(rule):
    jax = pytest.importorskip("jax")
    X, Y, a, b, theta = clouds()
    X, Y, a, b, theta = (np.asarray(z, np.float32) for z in (X, Y, a, b, theta))

    def loss(x, w):
        return st.sliced_cost(x, jax.numpy.asarray(Y), w, b, theta=theta, quantile=rule)

    value, (gx, gw) = jax.jit(jax.value_and_grad(loss, (0, 1)))(jax.numpy.asarray(X), jax.numpy.asarray(a))
    np.testing.assert_allclose(value, st.sliced_cost(X, Y, a, b, theta=theta, quantile=rule), rtol=2e-4)
    assert np.isfinite(gx).all() and np.isfinite(gw).all()


class Empirical:
    """The points themselves, so that plans must be the ordinary ones."""

    def distribution(self, u, a=None):
        return u, a


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_plan_of_the_empirical_distribution_is_the_ordinary_plan(backend):
    convert = {"numpy": np.asarray}
    if backend != "numpy":
        module = pytest.importorskip(backend if backend == "torch" else "jax.numpy")
        convert[backend] = module.asarray
    X, Y, *_ = clouds()
    rng = np.random.default_rng(3)
    a, b = rng.dirichlet(0.3 * np.ones(30)), rng.dirichlet(np.ones(41))
    a[5] = 0
    a /= a.sum()
    X[10:14] = X[10]
    theta = rng.normal(size=(6, 3))
    X, Y, a, b, theta = (convert[backend](z) for z in (X, Y, a, b, theta))
    P = np.asarray(st.sliced_plan(X, Y, a, b, theta=theta, quantile=Empirical(), output="dense"))
    exact = np.asarray(st.sliced_plan(X, Y, a, b, theta=theta, output="dense"))
    tol = 1e-4 if P.dtype == np.float32 else 1e-10
    np.testing.assert_allclose(P.sum(1), np.asarray(a), atol=tol)
    np.testing.assert_allclose(P.sum(0), np.asarray(b), atol=tol)
    keep = np.r_[0:10, 14:30]
    np.testing.assert_allclose(P[keep], exact[keep], atol=tol)


@pytest.mark.parametrize("rule", RULES, ids=IDS)
def test_equal_points_share_their_mass(rule):
    X, Y, *_ = clouds()
    X = np.concatenate([X, X, X])
    mass = st.sliced_plan(X, Y, quantile=rule, n_projections=8, rng=0, output="dense").sum(1)
    if type(rule).__name__ != "TrimmedQuantile":
        np.testing.assert_allclose(mass[:30], mass[30:60], atol=1e-12)
        np.testing.assert_allclose(mass[:30], mass[60:], atol=1e-12)
    same = st.LineSolver(2, estimator=st.KernelQuantile(0.05)).solve(np.zeros(5), Y[:, 0], return_plan=True).plan
    np.testing.assert_allclose(same.to_dense().sum(1), 0.2)


def test_marginals_of_weighted_points():
    X, Y, *_ = clouds()
    a = np.where(np.arange(30) < 15, 1e-3, 1.0)
    a /= a.sum()
    for rule, tol in ((st.LinearQuantile(), 0.06), (st.SplineQuantile(), 0.06), (st.GridQuantile(), 0.06)):
        P = st.sliced_plan(X, Y, a, quantile=rule, n_projections=30, rng=0, output="dense")
        assert np.abs(P.sum(1) - a).sum() / 2 < tol, rule


def test_plans_from_kmeans_do_not_depend_on_rounding():
    """The boundary of two points of the last cluster is its atom, up to rounding."""
    quantile, theta = st.KMeansQuantile(5), np.ones((1, 1))
    X, Y = np.arange(6.0)[:, None], np.array([0, 1, 2, 3, 10, 10.7])[:, None]
    for sign in (1, -1):
        P = [st.sliced_plan(sign * s * X, sign * s * Y, theta=theta, quantile=quantile).to_dense() for s in (1, 0.3, 1e3)]
        assert (P[0].sum(0) > 0.05).all()
        np.testing.assert_allclose(P[1], P[0], atol=1e-10)
        np.testing.assert_allclose(P[2], P[0], atol=1e-10)


TIED = [*RULES[1:], st.KMeansQuantile(2)]


@pytest.mark.parametrize("rule", TIED, ids=[type(r).__name__ for r in TIED])
def test_equal_points_with_unequal_weights(rule):
    """The order of the rows and the sign of the projection have no effect."""
    X, a = np.array([[0.0], [1], [1], [3]]), np.array([0.2, 0.1, 0.6, 0.1])
    Y, theta, swap = np.array([[0.0], [2], [5]]), np.eye(1), [0, 2, 1, 3]
    options = dict(quantile=rule, ground_cost="euclidean")
    lifted = [float(st.sliced_cost(X[i], Y, a[i], theta=theta, **options)) for i in (slice(None), swap)]
    assert lifted[0] == pytest.approx(lifted[1], rel=1e-12)
    sliced = [float(st.sliced_cost(X, Y, a, theta=t, quantile=rule)) for t in (theta, -theta)]
    assert sliced[0] == pytest.approx(sliced[1], rel=1e-12)


@pytest.mark.parametrize("weighted", [False, True])
def test_all_points_kept_give_back_the_weights(weighted):
    x = np.array([[2.0, 0, 1, 1, 0, 1]])
    a = np.array([[0.1, 0.2, 0.05, 0.3, 0.25, 0.1]]) if weighted else None
    order = [5, 3, 0, 1, 4, 2]
    w = None if a is None else a[:, order]
    got = _support_weights(st.backends.get_backend(x), x, a, x[:, order], w)
    np.testing.assert_allclose(got, np.full((1, 6), 1 / 6) if a is None else a, atol=1e-14)


@pytest.mark.parametrize("rule", TIED, ids=[type(r).__name__ for r in TIED])
def test_batch_of_weights_for_one_cloud(rule):
    r = np.random.default_rng(0)
    X, Y, a = r.normal(size=(5, 2)), r.normal(size=(3, 4, 2)), r.dirichlet(np.ones(5), size=3)
    options = dict(theta=np.eye(2), quantile=rule, ground_cost="euclidean")
    each = [st.sliced_cost(X, Y[i], a[i], **options) for i in range(3)]
    np.testing.assert_allclose(st.sliced_cost(X, Y, a, **options), each, rtol=1e-12)


@pytest.mark.parametrize("keep", [st.StoreAll(), st.Reservoir(100), st.KLL(500)], ids=["all", "reservoir", "kll"])
def test_a_stream_that_keeps_every_point_gives_their_weights(keep):
    x = np.random.default_rng(4).normal(size=(12, 2))
    X = np.repeat(x, [1, 1, 5, 1, 9, 1, 1, 2, 1, 30, 1, 1], axis=0)
    mu = st.SlicedStream(2, keep, n_projections=7, rng=0).update(X)
    P = st.stream_sliced_plan(mu, x[:5], X=X).to_dense()
    np.testing.assert_allclose(P.sum(1), 1 / len(X), rtol=1e-9)


@pytest.mark.parametrize("rule", [st.GridQuantile(200), st.LinearQuantile(200)], ids=["grid", "linear"])
def test_light_points_near_a_heavy_one_stay_light(rule):
    x = np.concatenate([[0.0], np.linspace(0.01, 0.9, 50), [1.0, 2.0]])
    a = np.concatenate([[1.0], np.full(50, 1e-6), [1.0, 1.0]])
    a /= a.sum()
    P = st.sliced_plan(x[:, None], x[:, None], a, a, theta=np.ones((1, 1)), quantile=rule).to_dense()
    np.testing.assert_allclose(P.sum(1)[[0, 51, 52]], 1 / 3, atol=1e-2)
    assert P.sum(1)[1:51].sum() < 0.012
