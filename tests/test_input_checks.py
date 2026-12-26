# SPDX-License-Identifier: MIT
"""Wrong inputs give an error instead of a plausible number, in every library on the CPU."""

import numpy as np
import pytest
from _arrays import BACKENDS
from _arrays import as_b as convert

import sliced_transport as st

NUMPY_1 = np.__version__.startswith("1.")

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(20, 3)), rng.normal(size=(15, 3)) + 1


def bad_weights():
    negative = np.full(20, 1 / 20)
    negative[:2] = -1 / 20, 3 / 20
    missing = np.full(20, 1 / 20)
    missing[3] = np.nan
    return {"ones": np.ones(20), "sum 2": np.full(20, 0.1), "zero": np.zeros(20), "negative": negative, "nan": missing}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", bad_weights())
@pytest.mark.parametrize("function", [st.sliced_wasserstein, st.min_swgg, st.max_sliced_wasserstein, st.sliced_plan])
def test_wrong_weights(backend, name, function):
    a = convert(bad_weights()[name], backend)
    kw = {} if function is st.max_sliced_wasserstein else {"n_projections": 5}
    if function is st.max_sliced_wasserstein and name in ("ones", "sum 2"):
        pytest.skip("normalized there")
    match = "nonnegative numbers" if function is st.max_sliced_wasserstein else None
    with pytest.raises(ValueError, match=match):
        function(convert(X, backend), convert(Y, backend), a, rng=None if backend != "numpy" else 0, **kw)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("n", [7, 1000, 300_000])
def test_normalized_float32_weights_are_accepted(backend, n):
    w = rng.exponential(size=n).astype(np.float32)
    w = convert(w / w.sum(), backend)
    x = convert(rng.normal(size=n).astype(np.float32), backend)
    assert np.isfinite(float(st.solve_line(x, x + 1, w, None).cost))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.usefixtures("jax_on_cpu")
def test_plans_refuse_nan_and_infinite_points(backend, value):
    Z = X.copy()
    Z[3, 1] = value
    Z, W = convert(Z, backend), convert(Y, backend)
    theta = convert(np.eye(3), backend)
    for function in (st.sliced_plan, st.sliced_barycentric):
        with pytest.raises(ValueError, match="X contains NaN or infinite"):
            function(Z, W, theta=theta)
        with pytest.raises(ValueError, match="Y contains NaN or infinite"):
            function(W, Z, theta=theta)
    with pytest.raises(ValueError, match="NaN or infinite"):
        st.quantile(Z[:, 1], convert([0.1, 0.5], backend))


def test_jax_transformations_skip_the_checks():
    jax = pytest.importorskip("jax")
    a, theta = jax.numpy.full(20, 1 / 20), jax.numpy.eye(3)
    f = lambda a: st.sliced_cost(jax.numpy.asarray(X), jax.numpy.asarray(Y), a, theta=theta)
    assert np.allclose(jax.jit(f)(a), f(a))
    assert np.isfinite(jax.grad(f)(a)).all()


def test_torch_func_transformations_skip_the_checks():
    torch = pytest.importorskip("torch")
    a, theta = torch.full((20,), 1 / 20, dtype=torch.float64), torch.eye(3, dtype=torch.float64)
    f = lambda a: st.sliced_cost(torch.as_tensor(X), torch.as_tensor(Y), a, theta=theta)
    a.requires_grad_()
    expected, = torch.autograd.grad(f(a), a)
    assert torch.allclose(torch.func.grad(f)(a.detach()), expected)


def test_misspelled_options():
    for build in (lambda **kw: st.Sliced(**kw), lambda **kw: st.Lifted(st.Linear(), st.Min(), "euclidean", **kw)):
        with pytest.raises(TypeError, match="did you mean 'n_projections'"):
            build(n_proj=3)
    assert st.Sliced(chunk_size=5, split_mean=False)(X, Y, rng=0) > 0


def test_other_wrong_inputs():
    with pytest.raises(ValueError, match="must be an integer"):
        st.sliced_wasserstein(X, Y, n_projections=10.5, rng=0)
    with pytest.raises(ValueError, match="one coordinate"):
        st.sliced_wasserstein(X[:, :0], Y[:, :0], rng=0)
    with pytest.raises(ValueError, match=r"x\[:, 0\]"):
        st.solve_line(X[:, :1], Y[:, :1])
    with pytest.raises(ValueError, match="positive sum"):
        st.sliced_gromov_wasserstein(X, Y, np.zeros(20), rng=0)


def test_uniform_on_the_sphere_prepares_its_inputs():
    torch = pytest.importorskip("torch")
    S = np.random.default_rng(0).normal(size=(30, 3))
    S /= np.linalg.norm(S, axis=1, keepdims=True)
    f = st.spherical_sliced_wasserstein_uniform
    theta = st.StiefelIID().sample(20, 3, rng=0, like=S)
    expected = f(S, theta=theta)
    single = f(torch.tensor(S, dtype=torch.float32), theta=torch.tensor(theta))
    assert single.dtype == torch.float32 and abs(float(single) - expected) < 1e-5
    assert NUMPY_1 or f(S.astype(np.float32), theta=theta).dtype == np.float32
    for ones in (np.ones(30, int), [2] * 30):
        np.testing.assert_allclose(f(S, ones, theta=theta), expected)
    with pytest.raises(ValueError, match="not be empty"):
        f(S[:0], rng=0)
    with pytest.raises(ValueError, match="positive sum"):
        f(S, np.zeros(30), rng=0)


@pytest.mark.parametrize("weights", [np.r_[-1.0, np.ones(29)], np.zeros(30)])
def test_vertical_refuses_invalid_point_weights(weights):
    X = np.random.default_rng(0).normal(size=(30, 2))
    with pytest.raises(ValueError, match="the weights of a cloud must hold nonnegative numbers"):
        st.vertical_sliced_wasserstein([X], [X + 1], bandwidth=1.0, rng=0, a=[weights])


def test_circle_checks_mass_and_even_costs():
    u, v = np.array([0.1, 0.4]), np.array([0.9, 0.5])
    with pytest.raises(ValueError, match="masses differ"):
        st.semidiscrete_w2_uniform_circle(u, np.array([1.0, 1.0]))
    with pytest.raises(ValueError, match="h\\(-z\\) = h\\(z\\)"):
        st.solve_circle(u, v, cost=np.exp)
    assert st.solve_circle(u, v, cost=np.cosh).cost > 0


def test_optimized_slices_accept_every_generator():
    X = np.random.default_rng(0).normal(size=(30, 3))
    torch = pytest.importorskip("torch")
    T = torch.tensor(X)
    values = [float(st.optimal_sliced_wasserstein(T, T + 1, n_projections=6, rng=torch.Generator().manual_seed(s)))
              for s in (0, 0)]
    assert values[0] == values[1] > 0
    jax = pytest.importorskip("jax")
    assert float(st.optimal_sliced_wasserstein(jax.numpy.asarray(X), jax.numpy.asarray(X) + 1, n_projections=6,
                                               rng=jax.random.key(0))) > 0


def test_clear_errors_for_wrong_shapes():
    X = np.random.default_rng(0).normal(size=(30, 3))
    with pytest.raises(ValueError, match=r"shape \(L, 3\)"):
        st.sliced_gromov_wasserstein(X, X, sampler=st.StiefelIID(3))
    with pytest.raises(ValueError, match="array of levels"):
        st.SlicedStream(3, rng=0).update(X).quantile(0.5)


def test_line_potentials_refuses_weights_of_the_wrong_shape():
    with pytest.raises(ValueError, match="1 weights for 6 points"):
        st.line_potentials(np.arange(6.0), np.arange(5.0), np.full((6, 1), 1 / 6))


def test_semidiscrete_refuses_nan():
    with pytest.raises(ValueError, match="NaN"):
        st.semidiscrete_w2_uniform_circle(np.array([0.1, np.nan]))


def test_fast_refuses_an_empty_cloud():
    with pytest.raises(ValueError, match="shapes"):
        st.fast_sliced_wasserstein(np.zeros((0, 3)), np.zeros((4, 3)))


def test_quantile_refuses_an_infinite_weight():
    with pytest.raises(ValueError, match="nonnegative"):
        st.quantile(np.arange(3.0), np.array([0.5]), np.array([1.0, np.inf, 1.0]))


def test_sketch_accepts_theta_rounded_to_float32():
    X = np.random.default_rng(0).normal(size=(20, 3))
    mu = st.sliced_sketch(X, rng=0)
    nu = st.sliced_sketch(X.astype(np.float32), theta=mu.theta)
    assert float(st.sketch_sliced_wasserstein(mu, nu)) < 1e-3


@pytest.mark.parametrize("types", [("float64", "float32", "float32"), ("float32", "float32", "float64"),
                                   ("float32", "float64", "float32")])
def test_mixtures_of_mixed_precision_in_torch(types):
    torch = pytest.importorskip("torch")
    w, m, c = (getattr(torch, t) for t in types)

    def mixture(seed, dw, dm, dc):
        means = torch.randn(4, 3, generator=torch.Generator().manual_seed(seed))
        return st.GaussianMixture(torch.full((4,), 0.25, dtype=dw), means.to(dm), torch.eye(3, dtype=dc).repeat(4, 1, 1))

    s = mixture(0, w, m, c)
    for t in (mixture(1, w, m, c), mixture(1, torch.float64, torch.float64, torch.float64)):
        plan = st.gmm.lifted_sliced_mixture_transport(s, t, rng=0)[1]
        assert st.gmm.mixture_map(s, t, plan)(s.means).dtype == m
        assert st.gmm.bures_wasserstein_matrix(s.means, s.covariances, t.means, t.covariances).dtype == m
        assert torch.isfinite(st.cdf_sliced_wasserstein(s, t, rng=0))


def test_empty_input_of_quantile_and_sketch():
    with pytest.raises(ValueError, match="no points"):
        st.quantile(np.zeros(0), np.array([0.5]))
    with pytest.raises(ValueError, match="at least one point"):
        st.sliced_sketch(np.zeros((0, 3)))


def test_a_batch_of_weights_for_one_cloud_is_refused():
    """Weights (k, n) for one cloud were read as one row per projection when k was the number of projections."""
    X, Y = np.random.default_rng(0).normal(size=(2, 3, 2))
    W, e = np.array([[1.0, 1, 1], [1, 2, 3], [3, 2, 1]]) / np.array([[3.0], [6], [6]]), np.full(3, 1 / 3)
    theta = st.SphereIID().sample(3, 2, rng=0, like=X)
    for call in (lambda: st.pairwise_sliced_wasserstein([X, Y], a=[W, e], theta=theta),
                 lambda: st.sliced_multimarginal_wasserstein([X, Y], [W, e], theta=theta),
                 lambda: st.sliced_sketch(X, W, theta=theta),
                 lambda: st.cdf_sliced_wasserstein(X, Y, W, theta=theta),
                 lambda: st.optimal_sliced_wasserstein(X, Y, W, e),
                 lambda: st.optimize_lifted_slice(X, Y, W, e, theta=theta, n_steps=1)):
        with pytest.raises(ValueError, match="one weight per point"):
            call()


def test_functions_with_batches_take_several_weights_for_one_cloud():
    X, Y = np.random.default_rng(0).normal(size=(2, 5, 3))
    X, W = X / np.linalg.norm(X, axis=1, keepdims=True), np.random.default_rng(1).dirichlet(np.ones(5), size=4)
    for distance in (lambda a: st.fast_sliced_wasserstein(X, Y, a), lambda a: st.sliced_wasserstein(X, Y, a, rng=0),
                     lambda a: st.spherical_sliced_wasserstein_uniform(X, a, rng=0)):
        np.testing.assert_allclose(distance(W), [distance(a) for a in W])


@pytest.mark.parametrize("build", [st.GridQuantile, st.KMeansQuantile, st.KLL, st.Reservoir, st.StiefelIID, st.SmallestK,
                                   st.SlicedStream])
@pytest.mark.parametrize("size", [2.5, 0, -1])
def test_sizes_are_whole_numbers(build, size):
    with pytest.raises(ValueError, match="must be an integer >= 1"):
        build(size)


def test_infinite_weights_are_refused():
    u, a = np.array([0.0, 1.0]), np.array([np.inf, 1.0])
    for solve in (st.solve_line, st.solve_circle):
        with pytest.raises(ValueError, match="finite"):
            solve(u, u / 2, a, a)


def test_optimize_slices_checks_the_masses_before_the_search(monkeypatch):
    monkeypatch.setattr("sliced_transport.optimal._ascend", lambda *args: pytest.fail("the search started"))
    with pytest.raises(ValueError, match="masses differ"):
        st.optimize_slices(np.eye(4), np.eye(4) + 1, np.full(4, 2.0))


def test_linear_circle_shift_has_the_precision_of_the_points():
    u, v = np.array([0.1, 0.4], np.float32), np.array([0.2, 0.9], np.float32)
    result = st.LinearCircleSolver().solve(u, v)
    assert result.shift.dtype == result.cost.dtype == np.float32
