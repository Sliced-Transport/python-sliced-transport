# SPDX-License-Identifier: MIT
"""Quantile estimators and streaming sliced transport."""

import numpy as np
import pytest
from _arrays import BACKENDS, to_np, torch
from _arrays import as_b as to_b

import sliced_transport as st
from sliced_transport.protocols import QuantileEstimator, QuantileSketch

ESTIMATORS = [st.KLL(50), st.Reservoir(150), st.StoreAll()]


def cdf_error(atoms, w, data):
    """Largest gap between the two cumulative distribution functions, per stream."""
    out = []
    for i in range(len(data)):
        x = np.sort(data[i])
        order = np.argsort(atoms[i])
        weights = np.full(atoms.shape[1], 1 / atoms.shape[1]) if w is None else w[i]
        c = np.r_[0, np.cumsum(weights[order])]
        F = c[np.searchsorted(atoms[i][order], x, side="right")]
        out.append(np.abs(F - np.arange(1, len(x) + 1) / len(x)).max())
    return np.array(out)


class ReferenceKLL:
    """The sketch of one stream written point by point, as in Karnin, Lang and Liberty, with given coins."""

    def __init__(self, k, c, coins):
        self.k, self.c, self.coins = k, c, coins
        self.levels, self.count, self.offset = [[]], [0], [0]

    def capacity(self, h):
        return int(np.ceil(self.c ** (len(self.levels) - h - 1) * self.k)) + 1

    def full(self):
        return sum(map(len, self.levels)) >= sum(self.capacity(h) for h in range(len(self.levels)))

    def add(self, x):
        self.levels[0].append(x)
        if self.full():
            h = next(h for h in range(len(self.levels)) if len(self.levels[h]) >= self.capacity(h))
            if h + 1 == len(self.levels):
                self.levels.append([])
                self.count.append(0)
                self.offset.append(0)
            self.offset[h] = 1 - self.offset[h] if self.count[h] % 2 else next(self.coins)
            self.count[h] += 1
            items = sorted(self.levels[h])
            self.levels[h] = [items.pop()] if len(items) % 2 else []
            self.levels[h + 1] += items[self.offset[h]::2]


class Coins:
    """Replaces the generator of a sketch and records its coins."""

    def __init__(self):
        self.rng, self.seen = np.random.default_rng(3), []

    def integers(self, low, high, size):
        self.seen.append(self.rng.integers(low, high, size))
        return self.seen[-1]


@pytest.mark.parametrize("k", [1, 5, 40])
def test_kll_is_the_reference_algorithm(k):
    data = np.random.default_rng(k).normal(size=(3, 2500))
    sketch = st.KLL(k).start(3)
    sketch.rng = Coins()
    for start, stop in ((0, 1), (1, 700), (700, 703), (703, 2500)):
        sketch.update(data[:, start:stop])
    atoms, w = sketch.distribution()
    for i in range(3):
        ref = ReferenceKLL(k, 2 / 3, iter([int(c[i]) for c in sketch.rng.seen]))
        for x in data[i]:
            ref.add(x)
        want = sorted((x, 2**h) for h, level in enumerate(ref.levels) for x in level)
        got = sorted(zip(atoms[i], np.rint(w[i] * 2500).astype(int)))
        assert got == want


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("estimator", ESTIMATORS, ids=repr)
def test_estimators(backend, estimator):
    data = np.random.default_rng(0).normal(size=(4, 6000))
    sketch = estimator.start(4, 0)
    assert isinstance(estimator, QuantileEstimator) and isinstance(sketch, QuantileSketch)
    with pytest.raises(ValueError, match="no points"):
        sketch.distribution()
    other = estimator.start(4, 1)
    for part in np.array_split(data[:, :3500], 7, axis=1):
        sketch.update(to_b(part, backend))
    other.update(to_b(data[:, 3500:], backend))
    sketch.merge(other)
    atoms, w = sketch.distribution()
    assert sketch.n == 6000 and atoms.shape[0] == 4
    atoms, w = to_np(atoms), None if w is None else to_np(w)
    if w is not None:
        np.testing.assert_allclose(w.sum(1), 1.0, rtol=1e-12)
    if not isinstance(estimator, st.StoreAll):
        assert atoms.shape[1] <= 170
    bound = {"KLL": 0.04, "Reservoir": 0.16, "StoreAll": 1e-12}[type(estimator).__name__]
    assert cdf_error(atoms, w, data).max() < bound
    with pytest.raises(ValueError, match="same kind"):
        sketch.merge(estimator.start(5))
    with pytest.raises(ValueError, match="coordinates"):
        sketch.update(to_b(data[:3], backend))


def test_kll_error_decreases_like_one_over_k():
    data = np.random.default_rng(0).normal(size=(30, 20_000))
    err = []
    for k in (20, 80, 320):
        s = st.KLL(k).start(30, 0)
        s.update(data)
        err.append(cdf_error(*s.distribution(), data).mean())
    assert err[0] / err[1] > 2.8 and err[1] / err[2] > 2.8


def test_reservoir_is_uniform():
    counts = np.zeros(12)
    for seed in range(4000):
        a, b = (st.Reservoir(3).start(1, np.random.default_rng([seed, i])) for i in range(2))
        a.update(np.arange(0.0, 2)[None])
        a.update(np.arange(2.0, 7)[None])
        b.update(np.arange(7.0, 12)[None])
        a.merge(b)
        assert a.points.shape == (1, 3) and len(set(a.points[0])) == 3
        counts[a.points[0].astype(int)] += 1
    assert np.abs(counts / 4000 - 3 / 12).max() < 0.035


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("p", [1, 2])
def test_store_all_gives_the_sliced_distance(backend, p):
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(40, 3)), rng.normal(size=(30, 3)) + 0.5
    b = rng.random(30)
    mu = st.SlicedStream(3, st.StoreAll(), n_projections=20, rng=1, like=to_b(X, backend))
    nu = mu.twin()
    for part in np.array_split(X, 4):
        mu.update(to_b(part, backend))
    nu.update(to_b(Y[0], backend)).update(to_b(Y[1:], backend))
    kw = dict(p=p, theta=mu.theta, split_mean="estimated" if p == 2 else False)
    Xb, Yb, bb = (to_b(z, backend) for z in (X, Y, b))
    np.testing.assert_allclose(to_np(mu.mean)[0], X.mean(0), rtol=1e-12)
    np.testing.assert_allclose(to_np(st.stream_sliced_wasserstein(mu, nu, p=p)),
                               to_np(st.sliced_wasserstein(Xb, Yb, **kw)), rtol=1e-10)
    np.testing.assert_allclose(to_np(st.stream_sliced_wasserstein(mu, Yb, b=bb, p=p)),
                               to_np(st.sliced_wasserstein(Xb, Yb, b=bb / bb.sum(), **kw)), rtol=1e-10)
    np.testing.assert_allclose(to_np(st.stream_sliced_wasserstein(Yb, mu, p=p, split_mean=False)),
                               to_np(st.sliced_wasserstein(Yb, Xb, p=p, theta=mu.theta)), rtol=1e-10)


def test_stream_accuracy_merge_and_quantiles():
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(30_000, 4)), 1.5 * rng.normal(size=(30_000, 4)) + 0.3
    mu = st.SlicedStream(4, n_projections=30, rng=0)
    nu, half = mu.twin(), mu.twin()
    for part in np.array_split(X[:20_000], 10):
        mu.update(part)
    half.update(X[20_000:])
    mu.merge(half)
    nu.update(Y)
    assert mu.n == 30_000 and mu.size < 700
    exact = st.sliced_wasserstein(X, Y, theta=mu.theta, split_mean="estimated")
    np.testing.assert_allclose(st.stream_sliced_wasserstein(mu, nu), exact, rtol=0.01)
    np.testing.assert_allclose(mu.quantile([0.1, 0.5, 0.9]), np.quantile(X @ mu.theta.T, [0.1, 0.5, 0.9], axis=0).T,
                               atol=0.04)
    top = st.stream_sliced_cost(mu, nu, reduce="max")
    np.testing.assert_allclose(top, st.sliced_cost(X, Y, theta=mu.theta, reduce="max"), rtol=0.03)
    phi = st.Orlicz()
    np.testing.assert_allclose(st.stream_sliced_cost(mu, nu, cost=phi), st.sliced_cost(X, Y, theta=mu.theta, cost=phi),
                               rtol=0.15)


def test_stream_on_the_circle():
    rng = np.random.default_rng(0)
    X, Y = (z / np.linalg.norm(z, axis=1, keepdims=True) for z in (rng.normal(size=(9000, 3)),
                                                                   rng.normal(size=(9000, 3)) + [1.0, 0, 0]))
    mu = st.SlicedStream(3, projection=st.SphereToCircle(), n_projections=10, rng=0)
    nu = mu.twin().update(Y)
    exact = st.sliced_cost(X, Y, projection=st.SphereToCircle(), theta=mu.theta)
    np.testing.assert_allclose(st.stream_sliced_cost(mu.update(X), nu), exact, rtol=0.03)


@pytest.mark.skipif(torch is None, reason="no torch")
def test_gradient_flows_to_the_point_cloud():
    rng = np.random.default_rng(0)
    data = torch.as_tensor(rng.normal(size=(400, 3)) + 2.0)
    mu = st.SlicedStream(3, st.StoreAll(), n_projections=20, rng=0, like=data).update(data)
    X = torch.as_tensor(rng.normal(size=(50, 3))).requires_grad_(True)
    (g,) = torch.autograd.grad(st.stream_sliced_cost(X, mu), X)
    (want,) = torch.autograd.grad(st.sliced_cost(X, data, theta=mu.theta, split_mean="estimated"), X)
    torch.testing.assert_close(g, want)


def test_errors():
    mu = st.SlicedStream(3, rng=0)
    X = np.zeros((4, 3))
    with pytest.raises(ValueError, match="SlicedStream"):
        st.stream_sliced_cost(X, X)
    with pytest.raises(ValueError, match="twin"):
        st.stream_sliced_cost(mu.update(X), st.SlicedStream(3, rng=1).update(X))
    with pytest.raises(ValueError, match="points"):
        mu.update(np.zeros((4, 2)))
    with pytest.raises(ValueError, match="weight vector"):
        st.stream_sliced_cost(mu, X, a=np.ones(4))
    for bad in (lambda: st.KLL(0), lambda: st.KLL(5, c=0.5), lambda: st.Reservoir(0)):
        with pytest.raises(ValueError):
            bad()


def test_plan_of_complete_streams_is_the_sliced_plan():
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(40, 3)), rng.normal(size=(40, 3)) + 1
    mu = st.SlicedStream(3, st.StoreAll(), n_projections=8, rng=0)
    nu = mu.twin()
    mu.update(X[:25]).update(X[25:])
    nu.update(Y)
    exact = st.sliced_plan(X, Y, theta=mu.theta, output="dense")
    np.testing.assert_allclose(st.stream_sliced_plan(mu, nu, X, Y).to_dense(), exact, atol=1e-12)
    np.testing.assert_allclose(st.stream_sliced_plan(X, nu, None, Y).to_dense(), exact, atol=1e-12)
    a = rng.dirichlet(np.ones(40))
    P = st.stream_sliced_plan(X, nu, None, Y, a).to_dense()
    np.testing.assert_allclose(P.sum(1), a, atol=1e-12)
    np.testing.assert_allclose(P.sum(0), 1 / 40, atol=1e-12)
    cheapest = st.stream_sliced_plan(mu, nu, X, Y, reduce="min", ground_cost="euclidean")
    np.testing.assert_allclose(
        cheapest.to_dense(), st.sliced_plan(X, Y, theta=mu.theta, reduce="min", ground_cost="euclidean",
                                            output="dense"), atol=1e-12)


def test_plan_of_sketches_at_new_points():
    rng = np.random.default_rng(1)
    mu = st.SlicedStream(2, n_projections=30, rng=0)
    nu = mu.twin()
    for _ in range(20):
        mu.update(rng.normal(size=(1000, 2)))
        nu.update(rng.normal(size=(1000, 2)) + [3.0, 0.0])
    X, Y = rng.normal(size=(300, 2)), rng.normal(size=(200, 2)) + [3.0, 0.0]
    P = st.stream_sliced_plan(mu, nu, X, Y).to_dense()
    assert P.shape == (300, 200) and (P >= 0).all()
    np.testing.assert_allclose(P.sum(), 1)
    X = X[X[:, 0] > -0.5]
    P = st.stream_sliced_plan(mu, nu, X, Y, reduce="mean").to_dense()
    assert abs((P.sum(1) @ X)[0]) < abs(X[:, 0].mean())


def test_plan_errors():
    X = np.zeros((4, 3))
    mu = st.SlicedStream(3, n_projections=4, rng=0).update(X)
    for args, match in [((X, X), "SlicedStream"), ((mu, mu, X), "give Y"), ((X, mu, X, X), "own support"),
                        ((mu, mu, X[:, :2], X), "expected points"), ((mu, X, X, None, X[:, 0]), "weight vector")]:
        with pytest.raises(ValueError, match=match):
            st.stream_sliced_plan(*args)
    circle = st.SlicedStream(3, projection=st.SphereToCircle(), n_projections=4, rng=0)
    with pytest.raises(ValueError, match="on the line"):
        st.stream_sliced_plan(circle, circle.twin(), X, X)


@pytest.mark.parametrize("name", ["torch", "jax"])
def test_plan_in_other_libraries(name):
    lib = pytest.importorskip(name)
    rng = np.random.default_rng(0)
    X, Y = (rng.normal(size=(30, 3)).astype("float32") for _ in range(2))
    arrays = [lib.tensor(Z) if name == "torch" else lib.numpy.asarray(Z) for Z in (X, Y)]
    plans = []
    for A, B in ((X, Y), arrays):
        theta = np.eye(3, dtype="float32")
        mu = st.SlicedStream(3, st.StoreAll(), theta=theta, like=A)
        nu = mu.twin()
        mu.update(A)
        nu.update(B)
        plans.append(np.asarray(st.stream_sliced_plan(mu, nu, A[:20], B[:25]).to_dense()))
    np.testing.assert_allclose(plans[1], plans[0], atol=1e-5)


def test_updates_of_a_twin_do_not_change_the_stream():
    X = np.random.default_rng(0).normal(size=(3000, 2))
    values = []
    for use_twin in (False, True):
        mu = st.SlicedStream(2, st.KLL(30), n_projections=5, rng=0)
        nu = mu.twin()
        if use_twin:
            nu.update(X)
        values.append(st.stream_sliced_wasserstein(mu.update(X), X[:50] + 1, split_mean=False))
    assert values[0] == values[1]


def test_mean_of_many_small_batches_in_float32():
    X = 1000 + np.random.default_rng(0).random((4000, 2), np.float32)
    mu = st.SlicedStream(2, st.Reservoir(10), n_projections=1, rng=0)
    mu = st.SlicedStream(2, st.Reservoir(10), theta=mu.theta.astype(np.float32))
    for x in X:
        mu.update(x)
    np.testing.assert_allclose(mu.mean[0], X.mean(0, np.float64), rtol=1.2e-7)
