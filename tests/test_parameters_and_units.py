# SPDX-License-Identifier: MIT
"""Laws of the random projection parameters, units and masses, and hyperbolic points far from the origin."""

import numpy as np
import pytest

import sliced_transport as st

P = st.projections


def test_stereographic_with_a_fixed_pole_uses_unit_directions():
    gen = np.random.default_rng(0)
    X = gen.normal(size=(20, 3))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    v = np.array([[0.6, 0.0, 0.8], [0.0, 0.1, np.sqrt(0.99)]])
    projection = P.Stereographic(pole=[0.0, 0.0, 1.0])
    np.testing.assert_allclose(projection(X, v), projection(X, np.eye(3)[:2]), atol=1e-12)


@pytest.mark.parametrize("pole", [None, [0.0, 0.0, 1.0]])
def test_stereographic_gradient_at_the_opposite_pole(pole):
    torch = pytest.importorskip("torch")
    x = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float64, requires_grad=True)
    v, s = torch.eye(3, dtype=torch.float64)[:1], torch.eye(3, dtype=torch.float64)[2:]
    theta = torch.stack([v, s], -1) if pole is None else v
    P.Stereographic(pole)(x, theta).sum().backward()
    np.testing.assert_allclose(x.grad[0, :2], [1 / np.pi, 0.0], atol=1e-12)


def test_laws_of_the_random_parameters():
    L, like = 20000, np.zeros(1)
    T = np.sqrt(2) * P.GaussianBusemann().draw(L, 6, rng=0, like=like)[:, 2:].reshape(L, 2, 2)
    trace = T[:, 0, 0] + T[:, 1, 1]
    np.testing.assert_allclose([trace.mean(), (trace ** 2).mean()], [4 / np.pi, 1 + 2 / np.pi], atol=0.02)
    psi = P.HierarchicalHybrid([(st.Linear(), 2), (st.Linear(), 3)]).draw(L, 5, rng=0, like=like)[:, :2]
    np.testing.assert_allclose(psi.T @ psi / L, np.eye(2) / 2, atol=0.02)
    np.testing.assert_allclose(psi.mean(0), 0.0, atol=0.03)
    A = P.SPDLogCholesky().draw(L, 9, rng=0, like=like)
    np.testing.assert_allclose((A ** 2).mean(0).reshape(3, 3), np.tril(np.ones((3, 3))) / 6, atol=0.01)


def test_random_two_frames_stay_orthonormal_when_the_draws_are_nearly_parallel():
    frames = st.StiefelIID(2).sample(200000, 2, rng=0, like=np.zeros(1, np.float32))
    np.testing.assert_allclose(np.swapaxes(frames, 1, 2) @ frames, np.broadcast_to(np.eye(2), (200000, 2, 2)), atol=1e-6)


def test_the_ridge_of_the_amortized_objective():
    gen = np.random.default_rng(0)
    X, Y = gen.normal(size=(20, 2)), gen.normal(size=(15, 2)) + 1
    model = st.AmortizedOT(eps=1.0, n_projections=4, ridge=5.0).fit([(X, Y)], tol=1e-14)
    problem = model._problem(X, Y)
    penalty = 5.0 * np.mean(np.asarray(problem.F) ** 2)

    def loss(w):
        return penalty * w @ w / 2 - problem.dual(w)[0]

    slopes = [(loss(model.coef + 1e-5 * e) - loss(model.coef - 1e-5 * e)) / 2e-5 for e in np.eye(4)]
    np.testing.assert_allclose(slopes, 0.0, atol=1e-4 * penalty * abs(model.coef).max())


def test_automatic_projections_of_the_potentials_use_the_weights():
    gen = np.random.default_rng(1)
    X, Y = gen.normal(size=(30, 3)), gen.normal(size=(25, 3)) * [3.0, 1.0, 0.2]
    a = np.r_[np.ones(3), np.full(27, 1e-6)]
    options = dict(n_projections=st.AutoProjections(rtol=0.05), rng=0)
    details = st.sliced_cost_details(X, Y, a / a.sum(), split_mean=False, **options)
    f, _ = st.sliced_potentials(X, Y, a, average=False, **options)
    assert f.shape[0] == details.theta.shape[0] != st.sliced_cost_details(X, Y, split_mean=False, **options).theta.shape[0]


def test_srot_warns_about_convergence_relative_to_the_mass():
    gen = np.random.default_rng(0)
    X, Y = gen.normal(size=(20, 2)), gen.normal(size=(15, 2)) + 1
    for mass in (1e-7, 1.0):
        with pytest.warns(UserWarning, match="stopped before converging"):
            st.sliced_regularized_ot(X, Y, np.full(20, mass / 20), np.full(15, mass / 15), eps=0.1, n_iter=3, rng=0)


def test_barycenter_with_fewer_projections_than_dimensions():
    X = np.random.default_rng(0).normal(size=(12, 6))
    Z = st.sliced_wasserstein_barycenter([X], init=X[::-1] * 0.5 + 1.0, n_projections=1, n_iter=400, rng=0)
    assert st.sliced_wasserstein(Z, X, rng=1) < 0.05


def test_the_start_of_the_barycenter_follows_the_weights():
    from sliced_transport.backends import get_backend
    from sliced_transport.barycenter import _draw_points

    X, Y = np.zeros((6, 2)), np.ones((6, 2))
    nx = get_backend(X)
    np.testing.assert_array_equal(_draw_points(nx, [X, Y], [None, None], np.array([0.0, 1.0]), 50, 0), 1.0)
    a = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    Z = st.sliced_wasserstein_barycenter([np.arange(12.0).reshape(6, 2)], [a], n_points=4, n_iter=1, rng=0)
    np.testing.assert_allclose(Z, np.tile([4.0, 5.0], (4, 1)), atol=1e-12)


def test_multimarginal_with_weights_for_some_clouds_only():
    gen = np.random.default_rng(0)
    X, Y, b = gen.normal(size=(6, 3)), gen.normal(size=(5, 3)) + 1, gen.random(5)
    mixed = st.sliced_multimarginal_wasserstein([X, Y], [None, b], n_projections=7, rng=0)
    given = st.sliced_multimarginal_wasserstein([X, Y], [np.ones(6), b], n_projections=7, rng=0)
    np.testing.assert_allclose(mixed, given, rtol=1e-12)


def test_multimarginal_gradient_in_float32():
    torch = pytest.importorskip("torch")
    gen = np.random.default_rng(0)
    X, Y = gen.normal(size=(40, 3)), gen.normal(size=(30, 3)) + 2
    theta, grads = st.SphereIID().sample(20, 3, rng=0, like=X), []
    for dtype in (torch.float32, torch.float64):
        x, y, th = (torch.tensor(Z, dtype=dtype) for Z in (X, Y, theta))
        st.sliced_multimarginal_wasserstein([x.requires_grad_(), y], theta=th, split_mean=True).backward()
        grads.append(x.grad.numpy())
    np.testing.assert_allclose(*grads, atol=1e-6)


@pytest.mark.parametrize("mass", [1e-8, 1e8])
def test_the_optimized_directions_do_not_depend_on_the_mass(mass):
    gen = np.random.default_rng(1)
    X, Y = gen.normal(size=(30, 4)), gen.normal(size=(20, 4)) * [1.0, 2.0, 1.0, 0.5]
    a, b = gen.random(30), gen.random(20)
    a, b = a / a.sum(), b / b.sum()
    result, scaled = st.optimize_slices(X, Y, a, b), st.optimize_slices(X, Y, mass * a, mass * b)
    np.testing.assert_allclose(scaled.value, mass * result.value, rtol=1e-6)
    np.testing.assert_allclose(scaled.theta, result.theta, atol=1e-3)


def test_the_ascent_starts_at_the_better_of_the_frame_and_the_mean_difference():
    grid = np.linspace(-1.0, 1.0, 9)
    X = np.stack(np.meshgrid(grid, grid, grid), -1).reshape(-1, 3)
    Y = X * [5.0, 1.0, 1.0] + [0.0, 0.1, 0.0]
    expected = st.solve_line(X[:, 0], Y[:, 0]).cost ** 0.5
    assert st.max_sliced_wasserstein(X, Y) >= expected * (1 - 1e-9)


def test_linear_circular_transport_is_proportional_to_the_mass():
    gen = np.random.default_rng(0)
    u, v, a, b = gen.random(6), gen.random(5), gen.random(6), gen.random(5)
    a, b, solver = a / a.sum(), b / b.sum(), st.LinearCircleSolver(2)
    np.testing.assert_allclose(solver.solve(u, v, 9 * a, 9 * b).cost, 9 * solver.solve(u, v, a, b).cost, rtol=1e-10)


def test_a_reducer_that_gains_mass_is_refused_by_the_plan():
    class Heavy:
        def __call__(self, costs):
            return 1.5 * costs.mean(-1)

        def weights(self, costs):
            return 0 * costs + 1.5 / costs.shape[-1]

    X = np.random.default_rng(0).normal(size=(6, 2))
    for chunk_size in (None, 2):
        with pytest.raises(ValueError, match="must sum to 1"):
            st.sliced_plan(X, X + 1, reduce=Heavy(), n_projections=5, rng=0, chunk_size=chunk_size)


@pytest.mark.parametrize("dtype, distance", [(np.float32, 9.5), (np.float32, 12.0), (np.float64, 20.0)])
def test_hyperbolic_projections_far_from_the_origin(dtype, distance):
    theta = np.array([[1.0, 0.0]], dtype)
    lorentz = np.array([[np.cosh(distance), np.sinh(distance), 0.0]], dtype)
    ball = np.array([[np.tanh(distance / 2), 0.0]], dtype)
    cases = [(st.projections.Lorentz, lorentz)]
    if distance != 12.0:
        cases.append((st.projections.Poincare, ball))
    for projection, point in cases:
        np.testing.assert_allclose(projection("busemann")(point, theta), -distance, rtol=1e-3)
        np.testing.assert_allclose(projection("geodesic")(point, theta), distance, rtol=1e-3)


@pytest.mark.parametrize("p", [1.0, 3.0, 4.0])
@pytest.mark.parametrize("constraint", ["sphere", "spectral"])
def test_the_optimized_directions_do_not_depend_on_the_unit_of_the_points(p, constraint):
    gen = np.random.default_rng(1)
    X, Y = gen.normal(size=(60, 5)), gen.normal(size=(50, 5)) * [1.0, 2.0, 1.0, 1.0, 0.5] + 0.3
    value = st.optimize_slices(X, Y, p=p, constraint=constraint).value
    for scale in (2.0 ** -13, 2.0 ** 13):
        scaled = st.optimize_slices(scale * X, scale * Y, p=p, constraint=constraint).value
        np.testing.assert_allclose(scaled / scale ** p, value, rtol=1e-3)


@pytest.mark.parametrize("mass", [1e-3, 1e3])
def test_the_reference_of_srot_is_a_coupling_for_any_mass(mass):
    gen = np.random.default_rng(0)
    X, Y = gen.normal(size=(12, 2)), gen.normal(size=(9, 2)) + 1
    a, b = gen.random(12), gen.random(9)
    a, b = a / a.sum(), b / b.sum()
    P = st.sliced_reference_plan(X, Y, mass * a, mass * b, rng=0, delta=0.1)
    np.testing.assert_allclose(P.sum(1), mass * a, rtol=1e-10)
    np.testing.assert_allclose(P.sum(0), mass * b, rtol=1e-10)
    value = st.sliced_regularized_ot(X, Y, a, b, eps=1.0, rng=0, delta=0.1)
    scaled = st.sliced_regularized_ot(X, Y, mass * a, mass * b, eps=1.0, rng=0, delta=0.1)
    np.testing.assert_allclose(scaled, mass * value, rtol=1e-8)


@pytest.mark.parametrize("projection", [P.Mahalanobis(np.diag([1.0, 4.0, 9.0, 1.0])), P.SPDLogEuclidean(),
                                        P.SPDLogCholesky(), P.SPDAffineInvariant()], ids=repr)
@pytest.mark.parametrize("sampler", [st.SphereIID(), st.GaussianQMC(), st.SphereOrthogonal(), st.StiefelIID(2)], ids=repr)
def test_samplers_of_directions_are_refused_by_projections_with_another_law(projection, sampler):
    X = np.stack([np.diag([1.0, 1.0 + i]).ravel() for i in range(5)])
    assert st.sliced_wasserstein(X, 2 * X, projection=projection, rng=0) > 0
    with pytest.raises(ValueError, match="does not follow the distribution"):
        st.sliced_wasserstein(X, 2 * X, projection=projection, sampler=sampler, rng=0)


def test_samplers_of_directions_and_circles_keep_their_projections():
    gen = np.random.default_rng(0)
    X, Y = gen.normal(size=(30, 3)), gen.normal(size=(20, 3)) + 1
    X, Y = (Z / np.linalg.norm(Z, axis=1, keepdims=True) for Z in (X, Y))
    qmc, circles = st.GaussianQMC(randomize="rotation"), st.StiefelQMC(randomize="rotation")
    cases = [(st.Linear(), qmc, 1), (P.Circular(), qmc, 1), (P.Poincare(), qmc, 0.5),
             (P.Stereographic([0.0, 0.0, 1.0]), qmc, 1), (st.SphereToCircle(), circles, 1)]
    for projection, sampler, scale in cases:
        value, want = (st.sliced_cost(scale * X, scale * Y, projection=projection, sampler=s, n_projections=2000, rng=0)
                       for s in (sampler, None))
        np.testing.assert_allclose(value, want, rtol=0.05)
    with pytest.raises(ValueError, match="does not follow the distribution"):
        st.sliced_cost(X, Y, projection=P.Stereographic(), sampler=circles, rng=0)
