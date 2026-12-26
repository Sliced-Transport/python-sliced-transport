# SPDX-License-Identifier: MIT
"""Options and inputs that are easy to get wrong either work or are refused with a clear error."""

import numpy as np
import pytest

import sliced_transport as st


def clouds(n=30, m=40, d=4):
    rng = np.random.default_rng(0)
    return rng.normal(size=(n, d)), rng.normal(size=(m, d)) + 1


@pytest.mark.parametrize("seed", range(6))
def test_search_from_frames(seed):
    X, Y = clouds()
    res = st.optimize_lifted_slice(X, Y, sampler=st.StiefelIID(2), n_projections=5, n_steps=3, rng=seed)
    assert float(res.value) <= res.initial_value + 1e-12 and res.theta.shape == (1, 4)
    theta = st.StiefelIID(2).sample(5, 4, rng=seed, like=X)
    given = st.optimize_lifted_slice(X, Y, theta=theta, n_steps=0)
    costs = st.sliced_cost_details(X, Y, theta=theta, ground_cost="euclidean").costs
    np.testing.assert_allclose(float(given.value), costs.min())
    assert st.min_swgg(X, Y, sampler=st.StiefelIID(2), n_projections=5, n_steps=2, rng=seed) > 0


def test_gromov_normalizes_the_weights():
    X, Y = clouds()
    for f in (st.sliced_gromov_wasserstein, lambda *z, **kw: st.lifted_gromov_wasserstein(*z, **kw)[0]):
        value = f(X, Y, rng=0, n_projections=10)
        np.testing.assert_allclose(f(X, Y, np.ones(30), 0.75 * np.ones(40), rng=0, n_projections=10), value)


def test_gromov_starts_follow_the_generator():
    X, Y = clouds()
    theta = st.SphereIID().sample(10, 4, rng=0, like=X)
    kw = dict(theta=theta, init="random", n_starts=1, max_iter=2)
    a, b, c = (st.sliced_gromov_wasserstein(X, Y, rng=np.random.default_rng(s), **kw) for s in (0, 1, 0))
    assert a == c != b


def test_amortized_with_a_convolution():
    images = np.random.default_rng(0).normal(size=(3, 12, 8, 8))
    model = st.AmortizedOT(1.0, projection=st.projections.Convolution(), n_projections=8)
    model.fit([(images[0], images[1])], max_iter=5)
    assert model.plan(images[0], images[2]).shape == (12, 12)


def test_integer_like_in_the_samplers():
    for sampler, shape in ((st.SphereIID(), (3, 4)), (st.StiefelIID(2), (3, 4, 2)), (st.SphereOrthogonal(), (3, 4))):
        theta = sampler.sample(3, 4, rng=0, like=np.eye(4, dtype=int))
        assert theta.shape == shape and np.isfinite(theta).all() and theta.dtype == np.float64
    torch = pytest.importorskip("torch")
    assert st.SphereIID().sample(3, 4, rng=0, like=torch.eye(4, dtype=torch.int64)).is_floating_point()


@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.parametrize("p", [1, 2, 3])
def test_pairwise_rows_equal_the_loop(backend, p):
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(4, 9, 3)).astype("f"), rng.normal(size=(3, 9, 3)).astype("f")
    theta = st.SphereIID().sample(7, 3, rng=0, like=A)
    convert = pytest.importorskip("torch").as_tensor if backend == "torch" else pytest.importorskip("jax.numpy").asarray
    for Ys in (None, B):
        for split in ("auto", False):
            kw = dict(p=p, split_mean=split)
            got = st.pairwise_sliced_wasserstein(convert(A), None if Ys is None else convert(Ys),
                                                 theta=convert(theta), **kw)
            exact = st.pairwise_sliced_wasserstein(A, Ys, theta=theta, **kw)
            np.testing.assert_allclose(np.asarray(got), exact, atol=2e-3 if p > 1 else 1e-5)


def test_pairwise_accepts_lists_and_checks_the_weights():
    X, Y = clouds()
    D = st.pairwise_sliced_wasserstein([X, Y], rng=0)
    np.testing.assert_allclose(st.pairwise_sliced_wasserstein([X.tolist(), Y.tolist()], rng=0), D)
    with pytest.raises(ValueError, match="29 weights for 30 points"):
        st.pairwise_sliced_wasserstein([X], [Y], [np.ones(29)])


def test_barycenter_from_frames():
    X, Y = clouds()
    assert np.isfinite(st.sliced_wasserstein_barycenter([X, Y], sampler=st.StiefelIID(2), n_iter=3, rng=0)).all()


X, Y = clouds()


@pytest.mark.parametrize("call, error, match", [
    (lambda: st.sliced_cost(X, Y, solver=st.LineSolver), TypeError, "solver must be an object"),
    (lambda: st.sliced_cost(X, Y, cost=st.Orlicz), TypeError, "cost must be"),
    (lambda: st.sliced_cost(X, Y, ground_cost=st.Euclidean), TypeError, "ground_cost must be"),
    (lambda: st.sliced_cost(X, Y, quantile=st.TrimmedQuantile), TypeError, "quantile must be an object"),
    (lambda: st.sliced_wasserstein_barycenter([X], sampler=st.SphereIID), TypeError, "sampler must be an object"),
    (lambda: st.sliced_gromov_wasserstein(X, Y, sampler=st.SphereIID), TypeError, "sampler must be an object"),
    (lambda: st.sliced_wasserstein(X, Y, solver=st.LineSolver(st.Orlicz())), ValueError, "no exponent"),
    (lambda: st.Sliced()(X, Y, p=1), TypeError, "belongs to the constructor"),
    (lambda: st.min_swgg(X, Y, n_steps=2, quantile=st.TrimmedQuantile(0.1)), ValueError, "n_steps does not support"),
    (lambda: st.solve_line(np.zeros(0), np.zeros(3)), ValueError, "must not be empty"),
    (lambda: st.optimize_lifted_slice(X[:0], Y), ValueError, "not be empty"),
    (lambda: st.quantile(np.arange(3.0), np.array([0.5]), np.ones(5) / 5), ValueError, "5 weights for 3 points"),
    (lambda: st.quantile(np.arange(3.0), 0.5), ValueError, "array of levels"),
    (lambda: st.SlicedStream(4, projection=st.projections.SPDLogEuclidean(), n_projections="auto"), TypeError,
     "automatic n_projections"),
    (lambda: st.sliced_gromov_wasserstein(X, Y, n_projections="auto"), TypeError, "automatic n_projections"),
    (lambda: st.unbalanced_sliced_ot(X, Y, reg_m=1.0, n_projections="auto"), TypeError, "averages independent projections"),
])
def test_clear_errors(call, error, match):
    with pytest.raises(error, match=match):
        call()


def test_mixture_map_casts_its_points():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    cov = np.stack([np.eye(2), 2 * np.eye(2)])
    g, h = (st.GaussianMixture(*(torch.tensor(z, dtype=torch.float32) for z in ([0.5, 0.5], rng.normal(size=(2, 2)), cov)))
            for _ in range(2))
    move, x = st.gmm.mixture_map(g, h, st.gmm.lifted_sliced_mixture_transport(g, h, rng=0)[1]), rng.normal(size=(5, 2))
    np.testing.assert_allclose(move(x), move(torch.tensor(x, dtype=torch.float32)))


def test_numpy_mixture_map_of_tensors():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    g, h = (st.GaussianMixture(np.full(3, 1 / 3), rng.normal(size=(3, 2)), np.stack([np.eye(2)] * 3)) for _ in range(2))
    move, x = st.gmm.mixture_map(g, h, st.gmm.lifted_sliced_mixture_transport(g, h, rng=0)[1]), rng.normal(size=(5, 2))
    np.testing.assert_allclose(move(torch.tensor(x)).numpy(), move(x))


def test_search_improves_numpy_projections_of_tensors():
    torch = pytest.importorskip("torch")
    X, Y = np.random.default_rng(0).normal(size=(2, 20, 3))
    theta = np.eye(3)
    value = st.min_swgg(torch.tensor(X), torch.tensor(Y), theta=theta, n_steps=2, rng=0)
    np.testing.assert_allclose(value.numpy(), st.min_swgg(X, Y, theta=theta, n_steps=2, rng=0), rtol=0.5)
    assert value <= st.min_swgg(torch.tensor(X), torch.tensor(Y), theta=theta) + 1e-12
