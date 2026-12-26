# SPDX-License-Identifier: MIT
"""Far points, large clouds in float32, nearly singular covariances and options that must not change a result."""

import warnings

import numpy as np
import pytest

import sliced_transport as st

RNG = np.random.default_rng(0)
X, Y = RNG.normal(size=(6, 3)), RNG.normal(size=(6, 3)) + 1


def test_unbalanced_with_a_very_far_point():
    x, y = np.random.default_rng(0).normal(size=(2, 30))
    far, solver = np.r_[x, 1e7], st.UnbalancedLineSolver(1.0)
    np.testing.assert_allclose(solver.solve(far, y).cost, solver.solve(y, far).cost, rtol=1e-4)
    np.testing.assert_allclose(solver.solve(far, y).cost, solver.solve(np.r_[x, 1e3], y).cost, rtol=1e-4)


def test_unbalanced_with_a_cost_written_in_torch():
    torch = pytest.importorskip("torch")
    u, v = torch.tensor([0.0, 1.0, 3.0]), torch.tensor([0.5, 2.0])
    value = st.UnbalancedLineSolver(1.0, cost=lambda z: torch.log(torch.cosh(z))).solve(u, v).cost
    same = st.UnbalancedLineSolver(1.0, cost=lambda z: np.log(np.cosh(z))).solve(u.numpy(), v.numpy()).cost
    np.testing.assert_allclose(float(value), same, rtol=1e-4)


def test_unmatched_point_whose_cost_overflows():
    u, v = np.array([0, 1, 2, 1e20], np.float32), np.array([0, 1, 2, 3], np.float32)
    assert st.PartialLineSolver(n_matched=3).solve(u, v).cost == 0
    A = X.astype(np.float32)
    A[0] = 1e20
    with np.errstate(over="ignore"):
        value, plan = st.lifted_partial_ot(A, Y.astype(np.float32), n_matched=3, n_projections=20, rng=0)
    assert np.isfinite(value) and np.isfinite(plan.costs).any()


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_sketch_of_a_large_cloud_in_float32(backend):
    x = np.random.default_rng(0).normal(size=(300_000, 1)).astype(np.float32)
    y = x[:100].copy()
    if backend != "numpy":
        lib = pytest.importorskip("torch" if backend == "torch" else "jax.numpy")
        x, y = (lib.as_tensor(z) if backend == "torch" else lib.asarray(z) for z in (x, y))
    mu = st.sliced_sketch(x, n_atoms=2, n_projections=1, rng=0)
    np.testing.assert_allclose(np.asarray(mu.weights).sum(-1), 1, atol=1e-5)
    assert np.isfinite(float(st.sketch_sliced_wasserstein(mu, st.sliced_sketch(y, n_atoms=2, theta=mu.theta))))


def test_a_cdf_stream_keeps_its_own_projections():
    theta = RNG.normal(size=(50, 2))
    theta /= np.linalg.norm(theta, axis=1, keepdims=True)
    mu = st.CDFStream(2, 5.0, theta=theta, rng=0)
    nu = mu.twin()
    mu.update(X[:, :2])
    theta[:] = theta[::-1].copy()
    nu.update(X[:, :2])
    assert float(st.cdf_sliced_wasserstein(mu, nu)) == 0


def test_mixture_outside_the_ball_of_a_stream():
    mu = st.CDFStream(2, 4.0, n_projections=50, rng=0).update(X[:, :2])
    far = st.GaussianMixture(np.ones(1), np.array([[6.0, 0.0]]), np.eye(2)[None])
    with pytest.warns(UserWarning, match="outside the ball"):
        st.cdf_sliced_wasserstein(mu, far)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        st.cdf_sliced_wasserstein(mu, st.GaussianMixture(np.ones(1), np.zeros((1, 2)), 0.2 * np.eye(2)[None]))


def test_covariances_that_are_singular_up_to_rounding():
    for seed in range(20):
        F = np.random.default_rng(seed).normal(size=(4, 2))
        for dtype in (np.float64, np.float32):
            S = (F @ F.T).astype(dtype)
            with pytest.raises(ValueError, match="positive definite"):
                st.GaussianMixture(np.ones(1, dtype), np.zeros((1, 4), dtype), S[None])


def test_mixture_map_to_itself_is_the_identity_in_float32():
    c, s = np.cos(0.4), np.sin(0.4)
    R = np.array([[c, -s], [s, c]])
    S = (R @ np.diag([1.0, 1e-4]) @ R.T).astype(np.float32)
    mix = st.GaussianMixture(np.ones(1, np.float32), np.zeros((1, 2), np.float32), S[None])
    plan = st.gmm.lifted_sliced_mixture_transport(mix, mix, rng=0)[1]
    z = np.array([[1.0, 2.0], [-3.0, 0.5]], np.float32)
    np.testing.assert_allclose(st.gmm.mixture_map(mix, mix, plan)(z), z, atol=1e-2)


def test_regularized_value_when_costs_are_much_smaller_than_eps():
    a, b = 1e-3 * X, 1e-3 * Y
    exact = st.sliced_regularized_ot(a, b, eps=1.0, rng=0)
    single = st.sliced_regularized_ot(a.astype(np.float32), b.astype(np.float32), eps=1.0, rng=0)
    np.testing.assert_allclose(single, exact, rtol=1e-4)


def test_vertical_exponent_below_one():
    with pytest.raises(ValueError, match="p"):
        st.vertical_sliced_wasserstein([X], [Y], bandwidth=1.0, p=0, rng=0)


def test_one_row_of_coordinates_on_either_side():
    a, b = X.T, Y.T[:1]
    np.testing.assert_allclose(st.sliced_cost_from_projections(a, b), st.sliced_cost_from_projections(b, a))


def test_lifted_class_checks_the_same_options_with_a_plan():
    theta = np.eye(3)
    lifted = st.Lifted(None, "min", "euclidean", n_projections="auto")
    value, plan = lifted(X, Y, theta=theta, return_plan=True)
    np.testing.assert_allclose(value, lifted(X, Y, theta=theta))
    for kw in ({}, {"return_plan": True}):
        with pytest.raises(TypeError, match="rng"):
            st.Lifted(None, "min", "euclidean")(X, Y, seed=0, **kw)


def test_estimate_needs_at_least_one_projection():
    with pytest.raises(ValueError, match="n_max"):
        st.estimate_n_projections(X, Y, n_max=0, rng=0)


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_trimmed_quantile_does_not_send_a_gradient_to_trimmed_points(backend):
    g = np.random.default_rng(0)
    n = 50
    x, y, e = g.normal(size=n), g.normal(size=n) + 0.5, g.normal(size=n)
    x[0] = y[0] = -1000.0
    e -= e.mean()
    solver = st.LineSolver(estimator=st.TrimmedQuantile(0.1))
    a = np.full(n, 1 / n)

    def cost(w):
        return solver.solve(x, y, w, check_mass=False).cost

    slopes = [(cost(a + s * e) - cost(a)) / s for s in (-1e-7, 1e-7)]
    if backend == "torch":
        torch = pytest.importorskip("torch")
        w = torch.tensor(a, requires_grad=True)
        solver.solve(torch.tensor(x), torch.tensor(y), w, check_mass=False).cost.backward()
        grad = w.grad.numpy()
    else:
        jax = pytest.importorskip("jax")
        jax.config.update("jax_enable_x64", True)
        grad = np.asarray(jax.grad(lambda w: solver.solve(jax.numpy.asarray(x), jax.numpy.asarray(y), w,
                                                          check_mass=False).cost)(jax.numpy.asarray(a)))
    assert min(slopes) - 1e-3 <= grad @ e <= max(slopes) + 1e-3


def test_chunks_with_projections_of_inference_mode():
    torch = pytest.importorskip("torch")
    with torch.inference_mode():
        theta = torch.eye(3, dtype=torch.float64)
    x = torch.tensor(X, requires_grad=True)
    st.sliced_cost(x, torch.tensor(Y), theta=theta, chunk_size=2).backward()
    z = torch.tensor(X, requires_grad=True)
    st.sliced_cost(z, torch.tensor(Y), theta=theta.clone()).backward()
    np.testing.assert_allclose(x.grad, z.grad)


def test_numpy_views_next_to_tensors():
    torch = pytest.importorskip("torch")
    expected = st.sliced_wasserstein(X, Y, rng=np.random.default_rng(0), theta=np.eye(3))
    for other in (Y[::-1], Y.astype(">f8"), np.asfortranarray(Y)):
        np.testing.assert_allclose(float(st.sliced_wasserstein(torch.tensor(X), other, theta=np.eye(3))), expected)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_dense_plans_with_indices_shared_by_a_batch(backend):
    lib = np if backend == "numpy" else pytest.importorskip("torch" if backend == "torch" else "jax.numpy")
    i, j, w = np.array([0, 1, 1]), np.array([0, 0, 1]), np.array([[0.5, 0.2, 0.3], [0.1, 0.4, 0.5]])
    new = lib.as_tensor if backend == "torch" else lib.asarray
    P = np.asarray(st.solvers.Plan1D(new(i), new(j), new(w), 2, 2).to_dense())
    np.testing.assert_allclose(P, [[[0.5, 0], [0.2, 0.3]], [[0.1, 0], [0.4, 0.5]]], rtol=1e-6)


def test_large_seeds_in_jax():
    jax = pytest.importorskip("jax")
    like = jax.numpy.ones((4, 3))
    draws = [np.asarray(st.SphereIID().sample(2, 3, rng=s, like=like)) for s in (5, 5 + 2**32, 2**63, 2**64 + 5)]
    for k in range(4):
        for m in range(k):
            assert abs(draws[k] - draws[m]).max() > 1e-3


def test_equal_weights_give_the_same_map_as_no_weights():
    A, B = RNG.normal(size=(25, 2)), RNG.normal(size=(25, 2)) + 2
    plain = st.SliceMatchingMap(5, n_quantiles=60, rng=0).fit(A, B)
    given = st.SliceMatchingMap(5, n_quantiles=60, rng=0).fit(A, B, np.full(25, 0.04), np.full(25, 0.04))
    np.testing.assert_allclose(given.transform(A), plain.transform(A))


def test_max_sliced_of_centered_clouds_does_not_depend_on_the_unit():
    for seed in (181, 3, 7):
        rng = np.random.default_rng(seed)
        A, B = rng.normal(size=(8, 3)), rng.normal(size=(8, 3))
        A, B = A - A.mean(0), B - B.mean(0)
        values = [float(st.max_sliced_wasserstein(c * A, c * B)) / c for c in (1, 1e-3, 1e3)]
        np.testing.assert_allclose(values, values[0], rtol=1e-6)


@pytest.mark.parametrize("far", [1e8, -1e8])
@pytest.mark.parametrize("side", ["X", "Y"])
def test_a_far_point_without_weight_does_not_change_the_dual(side, far):
    rng = np.random.default_rng(1)
    u, v = rng.normal(size=24), rng.normal(size=18) + 0.7
    more, w = np.append(u if side == "X" else v, far), np.append(np.ones(24 if side == "X" else 18), 0.0)
    w /= w.sum()
    args = (more, v, w, None) if side == "X" else (u, more, None, w)
    f, g = st.line_potentials(*args)
    f, g = (f[:24], g) if side == "X" else (f, g[:18])
    np.testing.assert_allclose(f.mean() + g.mean(), st.solve_line(u, v).cost, rtol=1e-10)
    solver = st.UnbalancedLineSolver(0.7)
    np.testing.assert_allclose(solver.solve(*args).cost, solver.solve(u, v).cost, rtol=1e-6)
