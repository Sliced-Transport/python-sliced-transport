# SPDX-License-Identifier: MIT
"""Mistakes that used to give a wrong number or an unrelated error, and the valid calls next to them."""

import numpy as np
import pytest

import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(12, 3)), rng.normal(size=(12, 3)) + 1
NAN = np.where(np.arange(36).reshape(12, 3) == 5, np.nan, X)


class Transposed(st.Linear):
    def __call__(self, X, theta):
        return X @ theta.T


def lifted(cost):
    return st.Lifted(st.Linear(), st.Min(), cost, p=1)


MISTAKES = {
    "transposed projection": (lambda: st.Sliced(Transposed(), n_projections=5)(X, Y), ValueError, "one row per projection"),
    "scalar ground cost": (lambda: lifted(lambda x, y: abs(x - y).sum())(X, Y), ValueError, "last axis"),
    "constant ground cost": (lambda: lifted(lambda x, y: 1.0)(X, Y), ValueError, "last axis"),
    "unsummed ground cost": (lambda: lifted(lambda x, y: abs(x - y))(X, Y), ValueError, "last axis"),
    "number as weights": (lambda: st.sliced_wasserstein(X, Y, 100), ValueError, "by name"),
    "projection class": (lambda: st.sliced_wasserstein(X, Y, projection=st.Linear), TypeError, r"st.Linear\(\)"),
    "projection class in Sliced": (lambda: st.Sliced(st.Linear), TypeError, r"st.Linear\(\)"),
    "projection name": (lambda: st.sliced_wasserstein(X, Y, projection="linear"), TypeError, "projection must be"),
    "sampler name": (lambda: st.sliced_wasserstein(X, Y, sampler="qmc"), TypeError, "sampler must be"),
    "reducer class": (lambda: st.sliced_wasserstein(X, Y, reduce=st.Max), TypeError, "reduce must be"),
    "share of the projections": (lambda: st.SmallestK(0.1 * 25), ValueError, "k must be an integer"),
    "infinite radius": (lambda: st.projections.Circular(r=float("inf")), ValueError, "finite"),
    "stream projection class": (lambda: st.SlicedStream(3, projection=st.Linear), TypeError, "projection must be"),
    "ground cost in Sliced": (lambda: st.Sliced(ground_cost="euclidean"), TypeError, "use Lifted"),
    "ground cost in a Sliced call": (lambda: st.Sliced()(X, Y, ground_cost="euclidean"), TypeError, "use Lifted"),
    "QMC options without names": (lambda: st.GaussianQMC("sobol", "rotation"), TypeError, "positional"),
    "equal-area options without names": (lambda: st.EqualAreaQMC("sobol", True), TypeError, "positional"),
    "no points": (lambda: st.sliced_wasserstein(X[:0], Y), ValueError, "at least one point"),
    "p = 0": (lambda: st.sliced_wasserstein(X, Y, p=0), ValueError, "p must be"),
    "NaN in max-SW": (lambda: st.max_sliced_wasserstein(NAN, Y, rng=0), ValueError, "NaN"),
    "NaN in OSW": (lambda: st.optimal_sliced_wasserstein(X, NAN, rng=0), ValueError, "NaN"),
    "exponents of a pilot": (lambda: st.estimate_n_projections(X, Y, p=2, ground_cost=st.Euclidean(1)), ValueError,
                             "exponent"),
    "mixed hybrid exponents": (lambda: st.sliced_wasserstein(X, Y, ground_cost=st.lifted.HybridDistance(
        [(st.Euclidean(1), 2), (st.Euclidean(2), 1)])), ValueError, "different exponents"),
}


@pytest.mark.parametrize("name", MISTAKES)
def test_mistake_gives_a_clear_error(name):
    call, error, message = MISTAKES[name]
    with pytest.raises(error, match=message):
        call()


def test_valid_calls_next_to_the_mistakes():
    frames = st.StiefelIID(2).sample(4, 3, rng=0, like=X)
    assert st.sliced_cost_details(X, Y, theta=frames).costs.shape == (8,)
    assert st.sliced_barycentric(X, Y, theta=frames).shape == X.shape

    def l1(x, y):
        return abs(x - y).sum(-1)

    batch = np.stack([X, X + 1])
    whole = st.sliced_cost(batch, Y, ground_cost=l1, rng=0, n_projections=6)
    assert whole.shape == (2,)
    np.testing.assert_allclose(st.sliced_cost(batch, Y, ground_cost=l1, rng=0, n_projections=6, chunk_size=4), whole)
    mixed = st.lifted.HybridDistance([(st.Euclidean(1), 2), (st.Euclidean(2), 1)])
    assert st.sliced_cost(X, Y, ground_cost=mixed, rng=0) > 0
    assert st.estimate_n_projections(X, Y, n_max=10, rng=0).n_projections <= 10


def test_results_compare_by_identity():
    plan = st.sliced_plan(X, Y, rng=0)
    assert plan == plan and plan != st.sliced_plan(X, Y, rng=0) and len({plan}) == 1


def test_repr_shows_the_options():
    assert "chunk_size=3" in repr(st.Sliced(chunk_size=3))
    assert "chunk_size=3" in repr(st.Lifted(None, "min", "euclidean", chunk_size=3))


def test_shape_checks_under_jit():
    jax = pytest.importorskip("jax")
    x, y = jax.numpy.asarray(X), jax.numpy.asarray(Y)
    theta = jax.numpy.asarray(st.SphereIID().sample(5, 3, rng=0, like=X))
    f = jax.jit(lambda x, y: st.sliced_cost(x, y, theta=theta, ground_cost="euclidean"))
    want = st.sliced_cost(X, Y, theta=np.asarray(theta), ground_cost="euclidean")
    np.testing.assert_allclose(f(x, y), want, rtol=1e-5)
    with pytest.raises(ValueError, match="one row per projection"):
        jax.jit(lambda x, y: st.sliced_cost(x, y, theta=theta, projection=Transposed()))(x, y)


def test_options_that_do_not_exist_are_named():
    X = np.random.default_rng(0).normal(size=(6, 3))
    stream = st.SlicedStream(3, rng=0).update(X)
    with pytest.raises(TypeError, match="takes no cost; use p"):
        st.lifted_partial_ot(X, X, n_matched=3, cost=1)
    with pytest.raises(TypeError, match="takes no cost; use p"):
        st.stream_sliced_wasserstein(stream, stream, cost=1)
    with pytest.raises(TypeError, match="must have start"):
        st.SlicedStream(3, st.TrimmedQuantile())


def test_the_estimator_of_a_stream_must_be_an_object():
    with pytest.raises(TypeError, match=r"st.KLL\(\)"):
        st.SlicedStream(3, st.KLL)


@pytest.mark.parametrize(("error", "message", "call"), [
    (ValueError, "use a sliced distance", lambda X, Y: st.solve_line(X, Y)),
    (ValueError, "use a sliced distance", lambda X, Y: st.line_potentials(X, Y)),
    (ValueError, "same number of columns", lambda X, Y: st.sliced_plan(X, Y[:, :2])),
    (ValueError, "same number of columns", lambda X, Y: st.sliced_wasserstein(X, Y[:, :2])),
    (ValueError, "write it with abs", lambda X, Y: st.sliced_cost(X, Y, cost=np.sqrt)),
    (ValueError, "p must be finite", lambda X, Y: st.sliced_orlicz_wasserstein(X, Y, p=np.inf)),
    (TypeError, "p must be a number", lambda X, Y: st.sliced_wasserstein(X, Y, p="2")),
    (TypeError, "n_projections must be an integer", lambda X, Y: st.sliced_wasserstein(X, Y, n_projections=None)),
    (ValueError, "eps must be a number", lambda X, Y: st.sliced_regularized_ot(X, Y, eps="0.1")),
    (ValueError, "use weights=", lambda X, Y: st.sliced_wasserstein_barycenter([X, Y], [0.5, 0.5])),
    (ValueError, "k must be between", lambda X, Y: st.max_k_sliced_wasserstein(X, Y, k=10)),
    (TypeError, "add the points with update", lambda X, Y: st.SlicedStream(X)),
    (ValueError, r"pass theta\[None\]", lambda X, Y: st.sliced_wasserstein(X, Y, theta=np.eye(3)[0])),
])
def test_a_common_mistake_is_explained(error, message, call):
    X, Y = np.random.default_rng(0).normal(size=(2, 9, 3))
    with np.errstate(invalid="ignore"), pytest.raises(error, match=message):
        call(X, Y[:7])


def test_a_cost_next_to_a_solver_with_another_one():
    """It had no effect: the solver has its own cost."""
    X, Y = np.random.default_rng(0).normal(size=(2, 20, 3))
    mu = st.SlicedStream(3, rng=0).update(X)
    for call in (lambda **kw: st.sliced_cost(X, Y, rng=0, **kw), lambda **kw: st.sliced_plan(X, Y, rng=0, **kw).w,
                 lambda **kw: st.sliced_cost_details(X, Y, rng=0, **kw).value, lambda **kw: st.stream_sliced_cost(mu, Y, **kw)):
        for cost in (1, st.Orlicz(), lambda z: abs(z) ** 1.5):
            with pytest.raises(ValueError, match="cost= has no effect with solver="):
                call(cost=cost, solver=st.LineSolver(2))
        for cost in (1, 2, st.costs.Power(1)):
            np.testing.assert_allclose(call(cost=cost, solver=st.LineSolver(1)), call(solver=st.LineSolver(1)))
    st.sliced_cost(X, Y, cost=1, ground_cost="euclidean", solver=st.LineSolver(2), rng=0)


def test_a_named_ground_cost_next_to_a_solver_with_another_cost():
    """Its exponent would silently be the default 2, not that of the solver."""
    X, Y = np.random.default_rng(0).normal(size=(2, 9, 2))
    for solver in (st.PartialLineSolver(n_matched=4, cost=3), st.UnbalancedLineSolver(1.0, 1.5), st.LineSolver(abs)):
        for call in (st.sliced_cost, st.sliced_plan, st.lifted_sliced_ot):
            with pytest.raises(ValueError, match=r"give the exponent of the ground cost with .*Euclidean\(p\)"):
                call(X, Y, ground_cost="euclidean", solver=solver, rng=0)
    solver = st.PartialLineSolver(n_matched=4, cost=3)
    expected, _ = st.lifted_partial_ot(X, Y, n_matched=4, p=3, rng=0)
    for ground_cost, cost in ((st.Euclidean(3), 2), ("euclidean", 3)):
        value, _ = st.lifted_sliced_ot(X, Y, ground_cost=ground_cost, cost=cost, solver=solver, rng=0)
        np.testing.assert_allclose(value, expected)


def test_messages_whose_advice_works():
    X, Y = np.random.default_rng(0).normal(size=(2, 20, 3))
    P = X / np.linalg.norm(X, axis=1, keepdims=True)
    for error, words, call in (
            (TypeError, "use sliced_cost\\(solver=", lambda: st.sliced_orlicz_wasserstein(X, Y, solver=st.LineSolver())),
            (ValueError, "use sliced_wasserstein .*cdf_sliced_wasserstein", lambda: st.stream_sliced_wasserstein(X, Y)),
            (ValueError, "use sliced_cost, lifted_sliced_ot", lambda: st.unbalanced_sliced_ot(X, Y, reg_m=np.inf)),
            (TypeError, "takes p, not cost", lambda: st.spherical_sliced_wasserstein(P, P, cost=1)),
            (TypeError, "n_projections\\(X, Y\\).n_projections", lambda: st.sliced_plan(X, Y, n_projections="auto")),
            (TypeError, "expected an array of numbers, got {", lambda: st.sliced_wasserstein_barycenter([X, Y], init={"a": 1})),
            (ValueError, "leave out sampler=", lambda: st.spherical_sliced_wasserstein(P, P, sampler=st.SphereIID())),
            (ValueError, "pass x\\[None\\]", lambda: st.sliced_wasserstein(X, Y[0]))):
        with pytest.raises(error, match=words):
            call()
    assert st.sliced_wasserstein(X, Y[0][None], rng=0) > 0


def _mixture(k, d, seed=0):
    means = np.random.default_rng(seed).normal(size=(k, d))
    return st.GaussianMixture(np.full(k, 1 / k), means, np.stack([np.eye(d)] * k))


def test_functions_that_are_not_orlicz_functions():
    """They gave a number without a meaning."""
    X, Y = np.random.default_rng(0).normal(size=(2, 20, 3))
    for phi in (lambda t: np.exp(t**2), np.sqrt):
        with pytest.raises(ValueError, match="phi must be convex with phi\\(0\\) = 0"):
            st.sliced_orlicz_wasserstein(X, Y, phi=phi)
    with pytest.raises(ValueError, match="phi must be convex"):
        st.Orlicz(lambda t: t**2 / 9, inverse_at_one=1.0)
    for phi in (lambda t: np.expm1(t**2), lambda t: t, lambda t: np.maximum(t - 1, 0), lambda t: t**2 / 9):
        assert st.sliced_orlicz_wasserstein(X, Y + 1, phi=phi, rng=0) > 0


def test_a_search_cannot_start_at_zero():
    X, Y = np.random.default_rng(0).normal(size=(2, 20, 2))
    for start in (np.zeros((1, 2)), np.array([[1.0, np.nan]])):
        with pytest.raises(ValueError, match="without a row of zeros"):
            st.max_sliced_wasserstein(X, Y, init=start)
    assert st.max_sliced_wasserstein(X, Y, init=np.array([[1.0, 0.0]])) > 0


def test_mixtures_streams_and_hybrid_costs():
    A, B, X = _mixture(3, 2), _mixture(2, 3), np.random.default_rng(0).normal(size=(50, 2))
    value_and_plan = st.gmm.lifted_sliced_mixture_transport(A, A, rng=0)
    for error, words, call in (
            (ValueError, "same dimension, got 2 and 3", lambda: st.gmm.lifted_sliced_mixture_transport(A, B)),
            (TypeError, "expected st.GaussianMixture", lambda: st.gmm.lifted_sliced_mixture_transport(X, X)),
            (TypeError, "second output of lifted_sliced_mixture", lambda: st.gmm.mixture_map(A, A, value_and_plan)),
            (ValueError, "center must have shape \\(2,\\)", lambda: st.CDFStream(2, 5.0, center=0)),
            (ValueError, "at least one", lambda: st.cdf_sliced_wasserstein(X, X[:0])),
            (ValueError, "got shape \\(50,\\)|got \\(50,\\)", lambda: st.SlicedStream(1).update(X[:, 0])),
            (ValueError, "such as st.Euclidean", lambda: st.lifted.HybridDistance([("euclidean", 1), ("euclidean", 1)]))):
        with pytest.raises(error, match=words):
            call()
    st.SlicedStream(2).update(X[0])


def test_models_that_are_fitted():
    torch = pytest.importorskip("torch")
    from sliced_transport import nonlinear

    X, Y = np.random.default_rng(0).normal(size=(2, 30, 2))
    model = st.AmortizedOT(0.5, n_projections=10).fit([(X, Y)])
    with pytest.raises(ValueError, match="fitted in dimension 2, got points of dimension 5"):
        model.plan(np.zeros((4, 5)), np.ones((4, 5)))
    with pytest.raises(TypeError, match="noise must be a pair"):
        st.LearnedSlicer("linear").fit([(X, Y)], n_steps=2, noise=0.5)
    with pytest.raises(ValueError, match="costs of the training pairs are not finite"):
        st.LearnedSlicer("linear", ground_cost=lambda x, y: (x - y).sum(-1) * float("nan")).fit([(X, Y)], n_steps=2)
    bad = X.copy()
    bad[7, 0] = np.nan
    with pytest.raises(ValueError, match="X contains NaN.*row 7"):
        nonlinear.observable_wasserstein(torch.tensor(bad), torch.tensor(Y))


def test_options_without_an_effect_are_refused():
    X, Y = np.random.default_rng(1).normal(size=(2, 30, 3))
    solver = st.LineSolver(2)
    for call in (lambda: st.estimate_n_projections(X, Y, cost=1, solver=solver, rng=0),
                 lambda: st.sliced_cost_from_projections(X.T, Y.T, cost=1, solver=solver)):
        with pytest.raises(ValueError, match="cost= has no effect with solver="):
            call()
    assert st.sliced_cost_from_projections(X.T, Y.T, solver=solver) == st.sliced_cost_from_projections(X.T, Y.T)
    with pytest.raises(ValueError, match="takes no dilation"):
        st.projections.ConvLayer(None, dilation=2)
    with pytest.raises(ValueError, match="n_iter >= 10"):
        st.Orlicz(n_iter=1)
    torch = pytest.importorskip("torch")
    from sliced_transport import nonlinear

    X, Y = torch.tensor(X), torch.tensor(Y)
    with pytest.raises(ValueError, match="for the built-in models"):
        nonlinear.nonlinear_osw(X, Y, model=torch.nn.Linear(3, 2).double(), n_nonlinear=2)
    with pytest.raises(TypeError, match="progressive"):
        nonlinear.observable_wasserstein(X, Y, progressive=False)
