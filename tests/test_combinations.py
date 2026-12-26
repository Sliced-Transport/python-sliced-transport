# SPDX-License-Identifier: MIT
"""Components that can be exchanged: each combination works, or stops with an error that names the problem."""

import numpy as np
import pytest

import sliced_transport as st

P = st.projections
N, M = 12, 15


def normal(rng, k):
    return rng.normal(size=(k, 3))


def sphere(rng, k):
    X = rng.normal(size=(k, 3))
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def ball(rng, k):
    return 0.6 * sphere(rng, k) * rng.random((k, 1))


def matrices(rng, k):
    A = rng.normal(size=(k, 2, 2))
    return (A @ A.transpose(0, 2, 1) + np.eye(2)).reshape(k, 4)


LINE = {
    "linear": (st.Linear(), normal), "circular": (P.Circular(1.0), normal),
    "stereographic": (P.Stereographic(), sphere), "poincare": (P.Poincare("busemann"), ball),
    "matrices": (P.SPDLogEuclidean(), matrices),
}
LINE_SOLVERS = {
    "standard": {}, "trimmed": {"quantile": st.TrimmedQuantile(0.1)}, "kernel": {"quantile": st.KernelQuantile(0.1, 32)},
    "partial": {"solver": st.PartialLineSolver(n_matched=8)}, "unbalanced": {"solver": st.UnbalancedLineSolver(reg_m=1.0)},
}
REDUCERS = ["mean", "min", "max", st.Softmax(), st.Softmin(1.0), st.SmallestK(3)]


def clouds(name):
    projection, sample = LINE[name]
    rng = np.random.default_rng(0)
    return projection, sample(rng, N), sample(rng, M)


def ground(x, y):
    return ((x - y) ** 2).sum(-1)


@pytest.mark.parametrize("solver", LINE_SOLVERS)
@pytest.mark.parametrize("name", LINE)
def test_line_projections_with_solvers_and_reducers(name, solver):
    projection, X, Y = clouds(name)
    for reduce in REDUCERS:
        kw = dict(projection=projection, reduce=reduce, n_projections=5, rng=0, **LINE_SOLVERS[solver])
        plan = st.sliced_plan(X, Y, **kw).to_dense()
        value, lifted = st.lifted_sliced_ot(X, Y, ground_cost=ground, **kw)
        for out in (st.sliced_cost(X, Y, **kw), st.sliced_cost(X, Y, ground_cost=ground, **kw), plan, value,
                    lifted.to_dense(), st.sliced_barycentric(X, Y, **kw)):
            assert np.isfinite(out).all()
        assert plan.shape == (N, M) and (plan >= 0).all()


@pytest.mark.parametrize("name", LINE)
def test_streams_with_line_projections(name):
    projection, X, Y = clouds(name)
    mu = st.SlicedStream(X.shape[1], projection=projection, n_projections=5, rng=0)
    nu = mu.twin()
    mu.update(X)
    nu.update(Y)
    assert np.isfinite(st.stream_sliced_cost(mu, nu))
    np.testing.assert_allclose(st.stream_sliced_plan(mu, nu, X, Y).to_dense().sum(), 1)


FUNCTIONS = [st.sliced_cost, st.sliced_plan, st.sliced_barycentric]


@pytest.mark.parametrize("f", FUNCTIONS, ids=lambda f: f.__name__)
def test_what_the_circle_does_not_support(f):
    rng = np.random.default_rng(0)
    X, Y = sphere(rng, N), sphere(rng, M)
    kw = dict(projection=st.SphereToCircle(), n_projections=5, rng=0)
    with pytest.raises(ValueError, match="on the line"):
        f(X, Y, quantile=st.TrimmedQuantile(0.1), **kw)
    for solver in (st.LineSolver(2, estimator=st.KernelQuantile()), st.PartialLineSolver(n_matched=5),
                   st.UnbalancedLineSolver(reg_m=1.0)):
        with pytest.raises(ValueError, match="coordinates on the circle"):
            f(X, Y, solver=solver, **kw)
    with pytest.raises(TypeError, match="convex cost"):
        f(X, Y, cost=st.Orlicz(), **kw)
    with pytest.raises(ValueError, match="coordinates on the line"):
        f(X, Y, solver=st.LinearCircleSolver(), n_projections=5, rng=0)


@pytest.mark.parametrize("f", FUNCTIONS, ids=lambda f: f.__name__)
def test_matrices_must_be_flattened(f):
    X = np.stack([np.eye(3)] * 5)
    with pytest.raises(ValueError, match="reshape"):
        f(X, X, projection=P.SPDLogEuclidean(), n_projections=5, rng=0)


def test_solver_or_quantile_not_both():
    X = np.zeros((4, 3))
    for f in FUNCTIONS:
        for solver, match in ((st.LineSolver(), "not both"), (st.PartialLineSolver(n_matched=2), "balanced problem")):
            with pytest.raises(ValueError, match=match):
                f(X, X, solver=solver, quantile=st.TrimmedQuantile(0.1), rng=0)


ESTIMATORS = [None, st.TrimmedQuantile(0.1), st.KernelQuantile(0.1, 32)]


@pytest.mark.parametrize("rule", ESTIMATORS, ids=lambda r: type(r).__name__)
@pytest.mark.parametrize("name", LINE)
def test_embeddings_kernels_and_pairwise_distances(name, rule):
    projection, X, Y = clouds(name)
    a = np.random.default_rng(1).dirichlet(np.ones(N))
    measures = [X, Y, X[:7]]
    kw = dict(projection=projection, quantile=rule, n_projections=5, rng=0, split_mean=False)
    D = st.pairwise_sliced_wasserstein(measures, **kw)
    expected = [[st.sliced_wasserstein(A, B, **kw) for B in measures] for A in measures]
    np.testing.assert_allclose(D, expected, atol=1e-7)
    weighted = st.pairwise_sliced_wasserstein([X], [Y], [a], **kw)
    np.testing.assert_allclose(weighted[0, 0], st.sliced_wasserstein(X, Y, a, **kw), atol=1e-10)
    E = st.sliced_wasserstein_embedding(measures, n_quantiles=4000, **kw)
    np.testing.assert_allclose(np.linalg.norm(E[:, None] - E[None], axis=-1), D, atol=0.02 * D.max())
    np.testing.assert_allclose(st.sliced_wasserstein_kernel(measures, **kw), np.exp(-(D**2)))


def test_embedding_of_images_and_no_mean_term_with_an_estimator():
    rng = np.random.default_rng(0)
    images = [rng.normal(size=(n, 1, 8, 8)) for n in (5, 7)]
    kw = dict(projection=P.Convolution(), n_projections=6, rng=0)
    D = st.pairwise_sliced_wasserstein(images, **kw)
    np.testing.assert_allclose(D[0, 1], st.sliced_wasserstein(*images, **kw))
    assert st.sliced_wasserstein_embedding(images, n_quantiles=10, **kw).shape == (2, 60)
    X = rng.normal(size=(2, 20, 3))
    kw = dict(n_projections=5, n_quantiles=10, rng=0)
    assert st.sliced_wasserstein_embedding(X, **kw).shape == (2, 53)
    assert st.sliced_wasserstein_embedding(X, quantile=ESTIMATORS[1], **kw).shape == (2, 50)


@pytest.mark.parametrize("f", [st.pairwise_sliced_wasserstein, st.sliced_wasserstein_kernel,
                               st.sliced_wasserstein_embedding], ids=lambda f: f.__name__)
def test_embedding_errors(f):
    X = [sphere(np.random.default_rng(0), N)]
    with pytest.raises(ValueError, match="on the line"):
        f(X, projection=st.SphereToCircle())
    with pytest.raises(TypeError, match="quantile estimator"):
        f(X, quantile=0.1)
    with pytest.raises(ValueError, match="theta must have shape"):
        f(X, theta=np.ones((4, 2)))


def test_custom_cost_in_the_two_classes():
    X, Y = np.random.default_rng(0).normal(size=(2, 30, 3))

    def h(z):
        return abs(z) + z**2

    value = st.Sliced(st.Linear(), st.Mean(), cost=h, n_projections=9)(X, Y, rng=0)
    theta = st.sliced_cost_details(X, Y, cost=h, n_projections=9, rng=0).theta
    np.testing.assert_allclose(value, h(np.sort(X @ theta.T, 0) - np.sort(Y @ theta.T, 0)).mean())
    huber = st.Orlicz(st.costs.HuberN(1.0))
    norm = st.Sliced(st.Linear(), st.Mean(), cost=huber, n_projections=9)(X, Y, rng=0)
    np.testing.assert_allclose(norm, st.sliced_cost(X, Y, cost=huber, n_projections=9, rng=0))
    lifted = st.Lifted(st.Linear(), st.Min(), ground, cost=h, n_projections=9)
    value, plan = lifted(X, Y, rng=0, return_plan=True)
    np.testing.assert_allclose(value, lifted(X, Y, rng=0))
    np.testing.assert_allclose(value, (plan.to_dense() * ground(X[:, None], Y[None])).sum())
    assert "cost=" in repr(lifted)
    with pytest.raises(ValueError, match="not both"):
        st.Sliced(p=1, cost=h)


def test_a_cost_that_is_not_convex_is_refused():
    u, v = np.random.default_rng(0).normal(size=(2, 20))
    for f in (st.solve_line, st.solve_circle):
        with pytest.raises(ValueError, match="must be convex"):
            f(u, v, cost=lambda z: abs(z) ** 0.5)
    with pytest.raises(ValueError, match="must be convex"):
        st.sliced_cost(u[:, None], v[:, None], cost=lambda z: 1 - np.exp(-(z**2)), rng=0)
    assert st.solve_line(u, v, cost=lambda z: np.maximum(abs(z) - 0.5, 0)).cost >= 0


def test_options_that_would_be_ignored_are_refused():
    X, Y = np.random.default_rng(0).normal(size=(2, 20, 3))
    with pytest.raises(ValueError, match="not both"):
        st.Sliced(p=3)(X, Y, cost=1.0)
    with pytest.raises(ValueError, match="no effect"):
        st.Sliced(cost=1.0, solver=st.LineSolver(2))
    assert st.Sliced(p=1)(X, Y, cost=None, rng=0) == st.Sliced(p=1)(X, Y, rng=0)
    stream = st.SlicedStream(3, rng=0).update(X)
    with pytest.raises(ValueError, match="weight vector"):
        st.stream_sliced_plan(stream, Y, X, a=np.ones(20) / 20, ground_cost="euclidean")


def test_integer_points_and_negative_weights_on_the_sphere():
    f = st.spherical_sliced_wasserstein_uniform
    assert f(np.eye(3, dtype=int), rng=0) == f(np.eye(3), rng=0) > 0
    with pytest.raises(ValueError):
        f(np.eye(3), np.array([2, -0.5, -0.5]), rng=0)


def test_automatic_potentials_normalize_the_weights():
    X, Y = np.random.default_rng(0).normal(size=(2, 8, 3))
    kw = dict(n_projections=st.AutoProjections(rtol=0.2), rng=0)
    f, g = st.sliced_potentials(X, Y, np.ones(8), np.ones(8), **kw)
    np.testing.assert_allclose(f, st.sliced_potentials(X, Y, np.ones(8) / 8, np.ones(8) / 8, **kw)[0])


def test_stereographic_projection_near_the_poles():
    projection = P.Stereographic(np.array([0.0, 0.0, 1.0]))
    theta = np.array([[1.0, 0.0, 0.0]], "f")
    t = np.array([5e-4, 1e-3, 2e-3, 0.0], "f")
    low = projection(np.stack([np.sin(t), 0 * t, -np.cos(t)], 1).astype("f"), theta)[0]
    np.testing.assert_allclose(low, t / np.pi, atol=1e-4)
    high = projection(np.stack([np.sin(t), 0 * t, np.cos(t)], 1).astype("f"), theta)[0]
    assert abs(high).max() <= 1


@pytest.mark.parametrize("split_mean", ["estimated", "auto", True, False])
def test_frames_are_their_directions(split_mean):
    X, Y = np.random.default_rng(0).normal(size=(2, 30, 4)) + np.array([0.0, 1.0])[:, None, None]
    frames = st.StiefelIID(2).sample(5, 4, rng=0, like=X)
    want = st.sliced_wasserstein(X, Y, theta=st.Linear.directions(frames), split_mean=split_mean)
    value = st.sliced_wasserstein(X, Y, theta=frames, split_mean=split_mean)
    assert np.shape(value) == ()
    np.testing.assert_allclose(value, want, rtol=1e-12)


@pytest.mark.parametrize("projection", [st.Linear(), st.SphereToCircle(), st.projections.Stereographic()])
def test_an_empty_batch_changes_no_stream(projection):
    X = np.random.default_rng(0).normal(size=(20, 3))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    stream = st.SlicedStream(3, projection=projection, n_projections=5, rng=0).update(X[:0]).update(X).update(X[:0])
    assert stream.n == 20


@pytest.mark.parametrize("reduce", ["min", "mean", st.Softmin(1.0)])
def test_values_with_and_without_an_unbalanced_plan(reduce):
    X, Y = np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([[0.0, 0.0], [1.0, -1.0]])
    f = st.Lifted(st.Linear(), reduce, "euclidean", solver=st.UnbalancedLineSolver(1.0))
    value, (with_plan, plan) = f(X, Y, theta=np.eye(2)), f(X, Y, theta=np.eye(2), return_plan=True)
    P = plan.to_dense()
    price = sum((m * np.log(np.where(m > 0, 2 * m, 1)) - m + 0.5).sum() for m in (P.sum(0), P.sum(1)))
    cost = (P * ((X[:, None] - Y[None]) ** 2).sum(-1)).sum() + price
    np.testing.assert_allclose(with_plan**2, cost, rtol=1e-6)
    assert with_plan <= value + 1e-9
    if reduce == "min":
        np.testing.assert_allclose(with_plan, value, rtol=1e-9)


@pytest.mark.parametrize("name", ["sobol", "halton"])
@pytest.mark.parametrize("d", [2, 20, 50])
def test_barycenters_with_fixed_directions_stay_bounded(name, d):
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(60, d)), rng.normal(size=(60, d)) + 1
    Z = st.sliced_wasserstein_barycenter([X, Y], sampler=st.GaussianQMC(name), n_projections=50, rng=0)
    assert np.abs(Z).max() < 8
    np.testing.assert_allclose(Z.mean(), 0.5, atol=0.15)


@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e3])
def test_optimized_direction_of_two_single_points(scale):
    x, y = np.array([[1.0, 2.0, 3.0]]) * scale, np.array([[0.0, 4.0, 1.0]]) * scale
    result = st.optimize_slices(x, y, n_projections=1, rng=0)
    np.testing.assert_allclose(result.value, 9 * scale**2, rtol=1e-3)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax.numpy"])
def test_bounds_of_sketches_with_one_atom(backend):
    module = pytest.importorskip(backend)
    X, Y = (module.asarray(z) for z in np.random.default_rng(0).normal(size=(2, 40, 3)) + [[[0.0]], [[1.0]]])
    mu = st.sliced_sketch(X, n_atoms=1, n_projections=10, rng=0)
    nu = st.sliced_sketch(Y, n_atoms=1, theta=mu.theta)
    _, low, high = st.sketch_sliced_wasserstein(mu, nu, return_bounds=True)
    exact = st.sliced_wasserstein(X, Y, theta=mu.theta)
    assert low <= exact * (1 + 1e-5) and exact <= high * (1 + 1e-5)
