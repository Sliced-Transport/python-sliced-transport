# SPDX-License-Identifier: MIT
"""Behaviour of the numerical core on small inputs with known answers."""

import math

import numpy as np
import pytest

import sliced_transport as st
from sliced_transport.backends import get_backend
from sliced_transport.samplers import _qmc_points as qmc_points


def _points(n=6, m=5, d=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)), rng.normal(size=(m, d)) + 0.5


def test_an_atom_halfway_between_two_points_is_shared():
    """The only atom is at 1, halfway between the points, and F(1) is the middle of its levels: 1 / 2."""
    u = np.array([0.0, 2.0])
    plan = st.LineSolver(estimator=st.LinearQuantile(1)).solve(u, u, return_plan=True).plan
    np.testing.assert_allclose(plan.to_dense(), [[0.5, 0.0], [0.0, 0.5]])


def test_points_equal_up_to_rounding_share_their_mass():
    """0.1 + 0.2 and 0.3 are the same point for a plan built from an estimator."""
    u, v = np.array([0.1 + 0.2, 0.3, 1.0]), np.array([0.0, 1.0])
    plan = st.LineSolver(estimator=st.LinearQuantile(5)).solve(u, v, return_plan=True).plan.to_dense()
    np.testing.assert_allclose(plan[0].sum(), plan[1].sum(), rtol=1e-12)


def test_estimator_with_a_plan_checks_the_masses():
    """Different total masses are refused when an estimator returns a plan too."""
    solver = st.LineSolver(estimator=st.LinearQuantile(8))
    u, v = np.arange(3.0), np.arange(2.0)
    with pytest.raises(ValueError, match="masses differ"):
        solver.solve(u, v, np.full(3, 1 / 3), np.ones(2), return_plan=True)


@pytest.mark.parametrize("scale", [2.0, 0.5])
def test_barycenter_and_map_do_not_depend_on_the_total_weight(scale):
    """Weights are normalized: multiplying them by a constant changes nothing."""
    X, Y = _points()
    a, b = np.arange(1.0, 7) / 21, np.arange(1.0, 6) / 15
    maps = [st.SliceMatchingMap(rng=0).fit(X, Y, s * a, s * b).transform(X) for s in (1, scale)]
    np.testing.assert_allclose(maps[1], maps[0], rtol=1e-10)


def test_single_precision_weights_may_differ_by_rounding():
    """The tolerance on the total masses follows the precision of the weights."""
    a, b = np.array([0.5, 0.5], np.float32), np.array([0.5, 0.50002], np.float32)
    u = np.array([0.0, 1.0], np.float32)
    assert abs(st.solve_line(u, u, a, b).cost) < 1e-4


def test_gradient_of_the_plan_average_with_a_massless_row():
    """A source point without mass has the barycentric image 0, with finite gradients."""
    torch = pytest.importorskip("torch")
    plan = st.Plan1D(torch.tensor([0, 1]), torch.tensor([0, 0]), torch.tensor([1.0, 0.0]), 2, 1)
    values = torch.tensor([3.0], requires_grad=True)
    out = plan.barycentric(values)
    out.sum().backward()
    assert out.tolist() == [3.0, 0.0] and values.grad.tolist() == [1.0]


class _FirstAxis:
    """Always the first coordinate axis."""

    def param_shape(self, d):
        return (d,)

    def sample(self, n_projections, d, *, rng=None, like):
        return np.eye(d)[np.zeros(n_projections, dtype=int)]


def test_own_sampler_is_not_taken_as_uniform():
    """With directions that are not uniform on the sphere, the cost is the plain mean over these directions."""
    X, Y = np.zeros((4, 3)), np.zeros((4, 3)) + [2.0, 0.0, 0.0]
    assert st.sliced_cost(X, Y, sampler=_FirstAxis(), n_projections=5) == pytest.approx(4.0)


def test_estimate_uses_the_given_power():
    """An explicit power replaces 1 / p: the tolerance is then on the cost itself."""
    X, Y = _points(30, 30)
    given = st.estimate_n_projections(X, Y, p=2, power=1.0, rtol=0.01, rng=0, split_mean=False)
    cost = st.estimate_n_projections(X, Y, cost=2.0, rtol=0.01, rng=0, split_mean=False)
    assert given.n_projections == cost.n_projections


def test_index_dtype_of_a_plan_computed_in_chunks():
    """index_dtype is respected with chunk_size."""
    plan = st.sliced_plan(*_points(), n_projections=7, chunk_size=3, index_dtype="int32", rng=0)
    assert plan.i.dtype == plan.j.dtype == np.int32


class _Recorder(st.LineSolver):
    """A line solver that notes how many projections it gets at once."""

    def solve(self, u, v, *args, **kw):
        self.rows = max(getattr(self, "rows", 0), u.shape[0])
        return super().solve(u, v, *args, **kw)


def test_lifted_plan_respects_the_chunk_size():
    """The projections are solved in chunks of at most chunk_size."""
    solver = _Recorder()
    st.lifted_sliced_ot(*_points(), ground_cost="euclidean", solver=solver, n_projections=10, chunk_size=4, rng=0)
    assert solver.rows == 4


def test_pairwise_distances_keep_nearly_equal_weights():
    """Weights that differ by less than 1% are not replaced by uniform ones."""
    X, Y = _points(2, 2)
    a, b = np.array([0.502, 0.498]), np.array([0.5, 0.5])
    D = st.pairwise_sliced_wasserstein([X], [Y], [a], [b], rng=0)
    np.testing.assert_allclose(D[0, 0], st.sliced_wasserstein(X, Y, a, b, rng=0), rtol=1e-10)


def test_embedding_is_accurate_far_from_the_origin():
    """In float32, the distance between two embeddings keeps the difference of the means."""
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(1000, 2)) + 1e5, rng.normal(size=(1000, 2)) + 1e5 + 1
    single = st.sliced_wasserstein_embedding([X.astype(np.float32), Y.astype(np.float32)], rng=0)
    means = X.astype(np.float32).astype(float).mean(0) / 2 ** 0.5
    np.testing.assert_allclose(single[0, -2:], means, rtol=1.5e-7)


def test_random_start_has_orthonormal_rows():
    """With the spectral constraint, the random start is an orthonormal frame."""
    theta = st.optimize_slices(*_points(20, 20), init="random", max_iter=0, rng=0).theta
    np.testing.assert_allclose(theta @ theta.T, np.eye(3), atol=1e-12)


def test_orlicz_level_of_a_function_below_one_at_one():
    """phi(t) = 0.6 t^2 reaches 1 at t = 1 / sqrt(0.6)."""
    assert st.Orlicz(lambda t: 0.6 * t * t).inverse_at_one == pytest.approx(0.6 ** -0.5)


def test_orlicz_does_not_depend_on_the_total_weight():
    """The Orlicz norm uses the normalized coupling."""
    u, v, a = np.array([0.0, 1.0]), np.array([0.5, 2.0]), np.array([0.3, 0.7])
    values = [st.solve_line(u, v, s * a, s * a, cost=st.Orlicz()).cost for s in (1, 3)]
    assert values[1] == pytest.approx(values[0], rel=1e-10)


def test_hybrid_distance_checks_every_component():
    """A second component off its sphere is refused."""
    distance = st.lifted.HybridDistance([(st.lifted.Euclidean(), 2), (st.lifted.SphereGeodesic(), 3)])
    X = np.concatenate([np.ones((4, 2)), 5 * np.eye(3)[[0, 1, 2, 0]]], axis=1)
    with pytest.raises(ValueError, match="unit sphere"):
        st.Lifted(st.Linear(), "min", distance)(X, X, rng=0)


def test_automatic_projections_of_the_orlicz_distance():
    """The tolerance is on the returned value, after the root 1 / p."""
    X, Y = _points(30, 30)
    seen = []

    class Recorder(st.SphereIID):
        def sample(self, n_projections, d, **kw):
            seen.append(n_projections)
            return super().sample(n_projections, d, **kw)

    counts = []
    for power in (None, 0.25):
        seen.clear()
        auto = st.AutoProjections(rtol=0.02, power=power)
        st.sliced_orlicz_wasserstein(X, Y, p=4, n_projections=auto, sampler=Recorder(), rng=0)
        counts.append(sum(seen))
    assert counts[0] == counts[1]


def test_nonlinear_map_is_standardized_by_both_weighted_clouds():
    """The centre is the middle of the weighted means; the scale is the root mean square distance to it."""
    torch = pytest.importorskip("torch")
    X, Y = (torch.as_tensor(Z) for Z in _points())
    a, b = torch.full((6,), 2 / 6).double(), torch.full((5,), 2 / 5).double()
    model = st.nonlinear.nonlinear_osw(X, 3 * Y, a, b, max_iter=0, init="random", width=8).model
    center = (X.mean(0) + 3 * Y.mean(0)) / 2
    spread = (((X - center) ** 2).sum(1).mean() + ((3 * Y - center) ** 2).sum(1).mean()) / 2
    torch.testing.assert_close(model.center[0], center)
    assert float(model.scale) == pytest.approx(math.sqrt(spread))


def test_maximum_direction_starts_from_the_weighted_means():
    """For a weighted cloud and its translate, the start is already the direction of the translation."""
    X, a, shift = np.array([[0.0, 1.0], [5.0, 0.0], [1.0, 3.0]]), np.array([0.8, 0.1, 0.1]), np.array([3.0, 4.0])
    result = st.optimize_slices(X, X + shift, a, a, constraint="sphere", max_iter=0)
    np.testing.assert_allclose(abs(result.theta[0]), shift / 5, rtol=1e-10)


@pytest.mark.parametrize("cost", [1.0, 2.0])
def test_amortized_regression_solves_the_ridge_problem(cost):
    """The coefficients solve (G + ridge tr(G) / L) w = t, with the weighted potentials of the projections."""
    X, Y = _points(12, 9, 2)
    a, b = np.arange(1.0, 13) / 78, np.arange(1.0, 10) / 45
    free, ridge = (st.AmortizedOT(1.0, n_projections=3, ridge=r, cost=cost).fit([(X, Y, a, b)], method="regression")
                   for r in (0.0, 2.0))
    F = st.sliced_potentials(X, Y, a, b, theta=free.theta, cost=cost, average=False)[0].T
    F = F - a @ F
    G = F.T @ (a[:, None] * F)
    np.testing.assert_allclose((G + 2 * np.trace(G) / 3 * np.eye(3)) @ ridge.coef, G @ free.coef, rtol=1e-6)
    np.testing.assert_allclose(ridge.potentials(X, Y, a, b)[0], F @ ridge.coef, rtol=1e-8)


def test_convolution_distance_uses_the_activation():
    """The activation reaches the projection."""
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(5, 1, 8, 8)), rng.normal(size=(4, 1, 8, 8))
    projection = st.projections.Convolution(None, "stride", activation=np.tanh)
    expected = st.sliced_wasserstein(X, Y, projection=projection, rng=0)
    np.testing.assert_allclose(st.convolution_sliced_wasserstein(X, Y, activation=np.tanh, rng=0), expected)
    assert abs(st.convolution_sliced_wasserstein(X, Y, rng=0) - expected) > 1e-3


def test_linear_spherical_distance_of_order_one():
    """p is the exponent of the circle solver too."""
    X, Y = (Z / np.linalg.norm(Z, axis=1, keepdims=True) for Z in _points())
    expected = st.Sliced(st.SphereToCircle(), p=1, solver=st.LinearCircleSolver(1))(X, Y, rng=0)
    np.testing.assert_allclose(st.linear_spherical_sliced_ot(X, Y, p=1, rng=0), expected)


def test_nonlinear_part_takes_the_most_costly_directions():
    """The first directions, which go through the nonlinear map, have the largest costs."""
    torch = pytest.importorskip("torch")
    X, Y = (torch.as_tensor(Z) for Z in _points(20, 15))
    basis = st.nonlinear.nonlinear_osw(X, Y, n_nonlinear=1, init="linear", max_iter=0).model.map.basis
    costs = st.sliced_cost_details(X, Y, theta=basis).costs
    assert costs[0] > costs[1] > costs[2]


def test_random_starts_differ():
    """Each random start has its own seed."""
    torch = pytest.importorskip("torch")
    X, Y = (torch.as_tensor(Z) for Z in _points())
    trials = st.nonlinear.nonlinear_osw(X, Y, init="random", n_starts=2, max_iter=0).trials
    assert trials[0]["value"] != trials[1]["value"]


def test_every_learning_rate_starts_from_the_given_module():
    """The same learning rate given twice gives twice the same fit."""
    torch = pytest.importorskip("torch")
    X, Y = (torch.as_tensor(Z) for Z in _points())
    module = torch.nn.Linear(3, 2, dtype=torch.float64)
    with torch.no_grad():
        module.weight.fill_(0.1), module.bias.zero_()
    trials = st.nonlinear.nonlinear_osw(X, Y, model=module, lr=(0.1, 0.1), max_iter=4, check_every=2).trials
    assert trials[0]["value"] == trials[1]["value"]


def test_number_of_steps_counts_both_phases():
    """The progressive start trains one function, then all of them."""
    torch = pytest.importorskip("torch")
    X, Y = (torch.as_tensor(Z) for Z in _points())
    result = st.nonlinear.nonlinear_osw(X, Y, model="dist", n_functions=2, init="random", max_iter=3)
    assert result.n_iter == 6


def test_nonlinear_value_is_differentiable_in_the_weights():
    """The gradient in the weights is finite and not zero."""
    torch = pytest.importorskip("torch")
    X, Y = (torch.as_tensor(Z) for Z in _points())
    a = torch.full((6,), 1 / 6, dtype=torch.float64, requires_grad=True)
    st.nonlinear.nonlinear_osw(X, Y, a, None, model="dist", init="random", max_iter=0).value.backward()
    assert a.grad.isfinite().all() and a.grad.abs().sum() > 0


def test_search_of_the_best_slice_uses_the_sampler():
    """min_swgg starts the search from the directions of the given sampler."""
    seen = []

    class Recorder(st.SphereIID):
        def sample(self, n_projections, d, **kw):
            seen.append(n_projections)
            return super().sample(n_projections, d, **kw)

    st.min_swgg(*_points(), n_projections=7, sampler=Recorder(), n_steps=1, rng=0)
    assert 7 in seen


def test_energy_points_use_the_step_size():
    """With a step size of 0 the points do not move."""
    start, fixed, moved = (st.generate_qmc_set("coulomb", 4, 8, n_iter=n, lr=lr)
                           for n, lr in ((0, 1), (1, 0), (1, 0.5)))
    np.testing.assert_allclose(fixed, start, atol=1e-14)
    assert abs(moved - start).max() > 1e-4


def test_mean_energy_of_two_opposite_points():
    """The sum over the ordered pairs of different points is divided by L^2 = 4."""
    points = np.array([[1.0, 0.0], [-1.0, 0.0]])
    assert qmc_points.mean_energy(points, "coulomb") == pytest.approx(2 * 0.5 / 4)
    assert qmc_points.mean_energy(points, "distance") == pytest.approx(2 * 2 / 4)


def test_scrambled_halton_points_have_all_their_digits():
    """The digits are scrambled up to the precision of float64, not only the first 30 in base 2."""
    u = qmc_points.halton(8, 1, scramble=True, seed=0)
    assert (u * 2.0 ** 30 % 1 > 0).all()


def test_torch_segment_logsumexp_gradient_with_an_empty_row():
    """A row that holds only -inf has the value -inf and the gradient 0."""
    torch = pytest.importorskip("torch")
    x = torch.tensor([0.0, 0.0, -math.inf], requires_grad=True)
    out = get_backend(x).segment_logsumexp(2, torch.tensor([0, 0, 1]), x)
    out[0].backward()
    assert out.tolist() == [pytest.approx(math.log(2)), -math.inf] and x.grad.tolist() == [0.5, 0.5, 0.0]


def test_jax_segment_logsumexp_gradient_with_an_empty_row():
    """The same with JAX: the gradient has no NaN."""
    jax = pytest.importorskip("jax")
    x = jax.numpy.array([0.0, 0.0, -math.inf])
    index = jax.numpy.array([0, 0, 1])
    gradient = jax.grad(lambda z: get_backend(z).segment_logsumexp(2, index, z)[0])(x)
    assert gradient.tolist() == [0.5, 0.5, 0.0]


def test_convexity_check_allows_rounding_in_single_precision():
    """A cost computed in float32 is convex up to its rounding errors."""
    u = np.linspace(0, 0.014, 7)
    cost = st.solve_line(u, 0 * u, cost=lambda z: np.exp(z.astype(np.float32)) - 1 - z.astype(np.float32)).cost
    assert cost == pytest.approx(np.mean(np.exp(u) - 1 - u), rel=1e-2)


def test_torch_levels_are_accumulated_in_double_precision():
    """Many float32 weights: the plan gives each point its own weight, up to float32 rounding."""
    torch = pytest.importorskip("torch")
    n = 20000
    a = torch.rand(n, generator=torch.Generator().manual_seed(0))
    a, u = a / a.sum(), torch.linspace(0, 1, n)
    plan = st.solve_line(u, u[:3], a, torch.full((3,), 1 / 3), return_plan=True).plan
    mass = torch.zeros(n, dtype=torch.float64).index_add(0, plan.i, plan.w.double())
    assert float((mass - a.double()).abs().max() / a.max()) < 1e-5


@pytest.mark.parametrize("gap", [1e-12, 1e-7, 1e-3])
@pytest.mark.parametrize("library", ["numpy", "torch", "jax"])
@pytest.mark.usefixtures("jax_on_cpu")
def test_convexity_check_of_tiny_gaps(library, gap):
    """Rounding errors of a convex cost are accepted, and a concave cost is still refused."""
    xp = pytest.importorskip({"numpy": "numpy", "torch": "torch", "jax": "jax.numpy"}[library])
    make = {"numpy": np.asarray, "torch": getattr(xp, "tensor", None), "jax": xp.asarray if library != "torch" else None}
    u, v = (make[library](np.array(z, np.float32)) for z in ([0.0], [gap]))
    assert abs(float(st.solve_line(u, v, cost=lambda z: xp.log(xp.cosh(z))).cost)) < 1e-5
    if gap > 1e-10:
        with pytest.raises(ValueError, match="must be convex"):
            st.solve_line(u, v, cost=lambda z: abs(z) ** 0.5)
