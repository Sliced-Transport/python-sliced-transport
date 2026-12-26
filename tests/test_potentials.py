# SPDX-License-Identifier: MIT
"""Dual potentials on the line and sliced: feasible, and with the optimal value."""

import numpy as np
import ot
import pytest
from _arrays import BACKENDS, convert

import sliced_transport as st


def problem(seed, n, m):
    """Points with ties, and weights with zeros."""
    rng = np.random.default_rng(seed)
    u, v = np.round(2 * rng.normal(size=n)), np.round(2 * rng.normal(size=m) + 1)
    a, b = rng.random(n) * (rng.random(n) > 0.3), rng.random(m) * (rng.random(m) > 0.3)
    a[0] = b[-1] = 0.5
    return u, v, a / a.sum(), b / b.sum()


@pytest.mark.parametrize("p", [1, 1.5, 2, 3])
def test_feasible_without_duality_gap(p):
    rng = np.random.default_rng(0)
    for seed in range(40):
        u, v, a, b = problem(seed, *rng.integers(1, 10, 2))
        f, g = st.line_potentials(u, v, a, b, cost=p)
        M = np.abs(u[:, None] - v) ** p
        assert np.all(f[:, None] + g <= M + 1e-9)
        np.testing.assert_allclose(a @ f + b @ g, ot.emd2(a, b, M), atol=1e-9)
        np.testing.assert_allclose(a @ f, b @ g, atol=1e-9)
        P = ot.emd(a, b, M)
        np.testing.assert_allclose((f[:, None] + g)[P > 1e-12], M[P > 1e-12], atol=1e-9)


@pytest.mark.parametrize("p", [1, 1.5, 2, 3])
def test_circle_feasible_without_duality_gap(p):
    rng = np.random.default_rng(0)
    for seed in range(40):
        u, v, a, b = problem(seed, *rng.integers(1, 10, 2))
        u, v = u / 7, v / 7
        f, g = st.circle_potentials(u, v, 2 * a, b, cost=p)
        gap = np.abs(u[:, None] - v) % 1
        M = np.minimum(gap, 1 - gap) ** p
        assert np.all(f[:, None] + g <= M + 1e-9)
        np.testing.assert_allclose(a @ f + b @ g, ot.emd2(a, b, M), atol=1e-9)
        np.testing.assert_allclose(a @ f, b @ g, atol=1e-9)


def test_far_points_without_weight_change_nothing():
    u, v, a, b = problem(0, 8, 6)
    f, g = st.line_potentials(u, v, a, b)
    f2, g2 = st.line_potentials(np.r_[1e3, u], np.r_[v, -1e3], np.r_[0, a], np.r_[b, 0])
    np.testing.assert_allclose(a @ f2[1:] + b @ g2[:-1], a @ f + b @ g, atol=1e-8)
    assert np.all(f2[:, None] + g2 <= (np.r_[1e3, u][:, None] - np.r_[v, -1e3]) ** 2 + 1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_batched_rows(backend):
    rng = np.random.default_rng(1)
    u, v, a = rng.normal(size=(2, 3, 7)), rng.normal(size=5), rng.dirichlet(np.ones(7), size=3)
    ub, vb, ab = convert(backend, u, v, a)
    f, g = st.line_potentials(ub, vb, ab, cost=1.5)
    assert type(f) is type(ub) and tuple(f.shape) == (2, 3, 7) and tuple(g.shape) == (2, 3, 5)
    for i in np.ndindex(2, 3):
        one = st.line_potentials(u[i], v, a[i[1]], cost=1.5)
        np.testing.assert_allclose(np.asarray(f)[i], one[0], atol=1e-12)
        np.testing.assert_allclose(np.asarray(g)[i], one[1], atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("p", [1, 2])
def test_slices(backend, p):
    rng = np.random.default_rng(2)
    X, Y, a, b = rng.normal(size=(12, 3)), rng.normal(size=(9, 3)) + 1, *(rng.dirichlet(np.ones(n)) for n in (12, 9))
    theta = st.SphereIID().sample(15, 3, rng=0, like=X)
    arrays = convert(backend, X, Y, a, b)
    kw = dict(cost=p, theta=convert(backend, theta)[0])
    f, g = map(np.asarray, st.sliced_potentials(*arrays, average=False, **kw))
    assert f.shape == (15, 12) and g.shape == (15, 9)
    costs = st.sliced_cost_details(X, Y, a, b, cost=p, theta=theta, split_mean=False).costs
    np.testing.assert_allclose(f @ a + g @ b, costs, rtol=1e-10)
    mean_f, mean_g = map(np.asarray, st.sliced_potentials(*arrays, **kw))
    np.testing.assert_allclose(mean_f, f.mean(0), atol=1e-12)
    np.testing.assert_allclose(mean_g, g.mean(0), atol=1e-12)


def unit(Z):
    return Z / np.linalg.norm(Z, axis=-1, keepdims=True)


def cases():
    """name -> (points X, points Y, projection)."""
    rng = np.random.default_rng(6)
    X, Y, P = rng.normal(size=(12, 3)), rng.normal(size=(9, 3)) + 1, st.projections
    ball = [0.8 * Z / (1 + np.linalg.norm(Z, axis=1, keepdims=True)) for Z in (X, Y)]
    spd = [(A @ A.transpose(0, 2, 1) + np.eye(3)).reshape(-1, 9) for A in (X[:, :, None], Y[:, :, None])]
    hybrid = [np.c_[Z, unit(Z)] for Z in (X, Y)]
    return {
        "linear": (X, Y, st.Linear()), "circular": (X, Y, P.Circular(2.0)),
        "Mahalanobis": (X, Y, P.Mahalanobis(np.diag([1.0, 2.0, 3.0]))),
        "great circles": (unit(X), unit(Y), st.SphereToCircle()),
        "stereographic": (unit(X), unit(Y), P.Stereographic()),
        "Poincare": (*ball, P.Poincare()), "log-Euclidean": (*spd, P.SPDLogEuclidean()),
        "hybrid": (*hybrid, P.HierarchicalHybrid([(st.Linear(), 3), (P.Circular(1.0), 3)])),
        "images": (rng.random((5, 1, 8, 8)), rng.random((4, 1, 8, 8)), P.Convolution()),
    }


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", list(cases()))
def test_every_projection(name, backend):
    """The potentials have the value of the sliced cost of the same slices."""
    X, Y, projection = cases()[name]
    a, b = (np.random.default_rng(7).dirichlet(np.ones(len(Z))) for Z in (X, Y))
    cost, slices = 1.5, dict(projection=projection, n_projections=6)
    details = st.sliced_cost_details(X, Y, a, b, cost=cost, split_mean=False, rng=0, **slices)
    arrays = convert(backend, X, Y, a, b, details.theta)
    f, g = map(np.asarray, st.sliced_potentials(*arrays[:4], cost=cost, theta=arrays[4], average=False, **slices))
    np.testing.assert_allclose(f @ a + g @ b, details.costs, rtol=1e-8)


@pytest.mark.parametrize("sampler, projection", [
    (st.SphereIID(), None), (st.SphereOrthogonal(), None), (st.GaussianQMC(), None), (st.SpiralQMC(), None),
    (st.StiefelIID(2), st.SphereToCircle()), (st.StiefelQMC(), st.SphereToCircle())])
def test_every_kind_of_sampler(sampler, projection):
    rng = np.random.default_rng(8)
    X, Y = unit(rng.normal(size=(12, 3))), unit(rng.normal(size=(9, 3)) + 1)
    kw = dict(sampler=sampler, projection=projection, n_projections=12, rng=0)
    f, g = st.sliced_potentials(X, Y, **kw)
    np.testing.assert_allclose(f.mean() + g.mean(), st.sliced_cost(X, Y, split_mean=False, **kw), rtol=1e-10)


@pytest.mark.parametrize("projection", [st.Linear(), st.SphereToCircle()])
def test_batches_and_automatic_number(projection):
    rng = np.random.default_rng(9)
    X, Y, a = unit(rng.normal(size=(2, 12, 3))), unit(rng.normal(size=(9, 3)) + 1), rng.dirichlet(np.ones(12), size=2)
    theta = st.sliced_cost_details(X, Y, a, projection=projection, n_projections=7, rng=0).theta
    f, g = st.sliced_potentials(X, Y, a, projection=projection, theta=theta)
    assert f.shape == (2, 12) and g.shape == (2, 9)
    for k in range(2):
        one = st.sliced_potentials(X[k], Y, a[k], projection=projection, theta=theta)
        np.testing.assert_allclose(f[k], one[0], atol=1e-12)
        np.testing.assert_allclose(g[k], one[1], atol=1e-12)
    auto = dict(projection=projection, n_projections=st.AutoProjections(rtol=0.2), rng=0)
    f, g = st.sliced_potentials(X[0], Y, average=False, **auto)
    assert len(f) == len(st.sliced_cost_details(X[0], Y, split_mean=False, **auto).costs)


def test_amortized_on_the_sphere():
    rng = np.random.default_rng(10)
    pairs = [(unit(rng.normal(size=(15, 3))), unit(rng.normal(size=(12, 3)) + rng.normal(size=3))) for _ in range(4)]
    model = st.AmortizedOT(eps=0.5, n_projections=10, projection=st.SphereToCircle(), rng=0).fit(pairs[:3])
    P = model.plan(*pairs[3])
    np.testing.assert_allclose(P.sum(1), 1 / 15, atol=1e-12)
    np.testing.assert_allclose(P.sum(0), 1 / 12, atol=1e-12)


@pytest.mark.parametrize("d", [2, 5])
def test_orthogonal_directions(d):
    rng = np.random.default_rng(3)
    X, Y = rng.normal(size=(20, d)), rng.normal(size=(15, d)) * 2 + 1
    options = dict(n_projections=4 * d, sampler=st.SphereOrthogonal(), rng=0)
    f, g = st.sliced_potentials(X, Y, **options)
    np.testing.assert_allclose(f.mean() + g.mean(), st.sliced_cost(X, Y, split_mean=False, **options))


def test_errors():
    X, Y = np.random.default_rng(4).normal(size=(2, 10, 3))
    u, v = X[:, 0], Y[:, 0]
    with pytest.raises(ValueError, match="at least one point"):
        st.line_potentials(u[:0], v)
    for a in (-np.ones(10), np.zeros(10)):
        with pytest.raises(ValueError, match="weights a must be nonnegative"):
            st.line_potentials(u, v, a)
    with pytest.raises(ValueError, match="NaN"):
        st.line_potentials(np.where(u > 0, u, np.nan), v)
    with pytest.raises(TypeError, match="line_potentials needs a convex cost"):
        st.line_potentials(u, v, cost=st.Orlicz())
    for a in (-np.ones(10), np.zeros(10)):
        with pytest.raises(ValueError, match="weights a must be nonnegative"):
            st.circle_potentials(u, v, a)


def test_jit_is_refused():
    jax = pytest.importorskip("jax")
    X = np.random.default_rng(5).normal(size=(6, 2))
    with pytest.raises(ValueError, match="jit"):
        jax.jit(lambda u: st.line_potentials(u, u)[0])(X[:, 0])
    with pytest.raises(ValueError, match="jit"):
        jax.jit(lambda X: st.sliced_potentials(X, X, rng=0)[0])(X)


def test_potentials_keep_the_dtype():
    u, v = np.arange(4, dtype=np.float32), np.arange(5, dtype=np.float32)
    assert {z.dtype for z in st.line_potentials(u, v)} == {np.dtype(np.float32)}
