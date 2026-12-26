# SPDX-License-Identifier: MIT
"""Small checks of definitions and conventions: weights, scales, options and edge cases."""

import numpy as np
import pytest

import sliced_transport as st

close = np.testing.assert_allclose


def _clouds(n=12, m=9, d=3, seed=0):
    rng = np.random.default_rng(seed)
    a, b = rng.random(n) + 0.1, rng.random(m) + 0.1
    return rng.normal(size=(n, d)), rng.normal(size=(m, d)) + 1, a / a.sum(), b / b.sum()


def test_stream_plan_with_a_cloud_of_another_dtype():
    X, Y, _, _ = _clouds()
    s = st.SlicedStream(3, n_projections=5, rng=0).update(X)
    P = st.stream_sliced_plan(s, Y.astype(np.float32), X).to_dense()
    close(P, st.stream_sliced_plan(s, Y.astype(np.float32).astype(float), X).to_dense(), atol=1e-7)


def test_lifted_gromov_does_not_depend_on_the_total_mass():
    X, Y, a, b = _clouds(d=2)
    one, five = (st.lifted_gromov_wasserstein(X**3 + 3, Y - 2, c * a, c * b, ground_cost="sqeuclidean",
                                              n_projections=30, rng=0)[0] for c in (1, 5))
    close(five, one)


def test_fast_distance_sees_the_weights():
    X, Y, _, _ = _clouds()
    k = np.array([5, 1, 1, 1, 1, 1, 1, 1, 9])
    close(st.fast_sliced_wasserstein(X, Y, None, k / k.sum()), st.fast_sliced_wasserstein(X, np.repeat(Y, k, 0)))


def test_smix_projection_is_its_definition():
    m, S = np.array([[1.0, 2.0]]), np.array([[[4.0, 1.0], [1.0, 3.0]]])
    G = st.GaussianMixture(np.ones(1), m, S)
    u, psi = np.array([0.6, 0.8]), np.array([0.8, -0.6])
    got = st.projections.GaussianSMix()(G.points, np.concatenate([u, psi])[None])
    close(got[0, 0], psi[0] * m[0] @ u + psi[1] * np.log(np.sqrt(u @ S[0] @ u)))


def test_reweight_once_uses_p():
    X, Y, a, b = _clouds()
    theta = np.eye(3)
    _, A, B = st.unbalanced_sliced_ot(X, Y, a, b, reg_m=1.0, p=1, theta=theta, rtol=1e-5, return_weights=True)
    _, plan = st.lifted_unbalanced_ot(X, Y, a, b, reg_m=1.0, p=1, theta=theta, reweight="once")
    close(plan.to_dense().sum(1), A, atol=1e-10)


def test_lifted_gromov_recovers_a_rotation_in_the_same_dimension():
    X = np.random.default_rng(0).normal(size=(15, 3)) * [1, 2, 3]
    Q = np.array([[0, 1.0, 0], [0, 0, 1], [1, 0, 0]])
    value, plan = st.lifted_gromov_wasserstein(X, X @ Q.T, n_projections=20, rng=0)
    assert value < 1e-6
    close(plan.to_dense(), np.eye(15) / 15, atol=1e-9)


def test_gromov_is_quadratic_in_the_scale():
    X, Y, _, _ = _clouds()
    want = st.sliced_gromov_wasserstein(X, Y[:, :2], n_projections=20, rng=0)
    for c in (1e-4, 1e4):
        close(st.sliced_gromov_wasserstein(c * X, c * Y[:, :2], n_projections=20, rng=0) / c**2, want, rtol=1e-6)


def test_sparse_costs_in_blocks(monkeypatch):
    from sliced_transport import regularized as reg
    X, Y, _, _ = _clouds()
    want = st.sparse_sliced_regularized_ot(X, Y, eps=1.0, n_projections=5, rng=0)
    monkeypatch.setattr(reg, "_BLOCK_ELEMS", 21)
    close(st.sparse_sliced_regularized_ot(X, Y, eps=1.0, n_projections=5, rng=0), want)


def test_cdf_stream_center():
    X, Y, _, _ = _clouds()
    values = []
    for c in (np.zeros(3), np.array([10.0, -20.0, 5.0])):
        mu = st.CDFStream(3, 6.0, center=c, n_projections=200, rng=0)
        values.append(st.cdf_sliced_wasserstein(mu.update(X + c), mu.twin().update(Y + c)))
    assert values[0] > 0
    close(values[1], values[0])


def test_cdf_of_mixtures_keeps_the_tails():
    wide, narrow = (st.GaussianMixture([1.0], np.zeros((1, 1)), np.array([[[s * s]]])) for s in (3.0, 1.0))
    close(st.cdf_sliced_wasserstein(wide, narrow, n_projections=100_000, concentration=0.5, rng=0), 2.0, rtol=0.03)


def test_cdf_smoothing_is_a_share_of_the_range():
    X, Y, _, _ = _clouds()
    options = dict(n_projections=100, rng=0, smoothing=0.1)
    close(st.cdf_sliced_wasserstein(100 * X, 100 * Y, **options), 100 * st.cdf_sliced_wasserstein(X, Y, **options))


def test_potentials_with_auto_projections_normalize_the_weights():
    X, Y, a, b = _clouds()
    options = dict(n_projections=st.AutoProjections(rtol=0.3), rng=0)
    for one, two in zip(st.sliced_potentials(X, Y, a, b, **options), st.sliced_potentials(X, Y, 3 * a, b, **options)):
        close(one, two)


def test_spline_slope_with_weights():
    x, w = np.array([0.0, 1.0, 3.0, 10.0]), np.array([0.1, 0.2, 0.3, 0.4])
    knots, n = np.cumsum(w) - w / 2, 100_000
    q, _ = st.SplineQuantile(n).distribution(x[None], w[None])
    t = (np.arange(n) + 0.5) / n
    h, s = np.diff(knots), np.diff(x) / np.diff(knots)
    k = np.searchsorted(t, knots[1])
    slope = (s[0] * h[1] + s[1] * h[0]) / (h[0] + h[1])
    close(np.diff(q[0])[[k - 4, k + 3]] * n, slope, rtol=2e-3)


def test_sketch_bounds_are_symmetric_and_below_the_distance():
    for seed in range(30):
        rng = np.random.default_rng(seed)
        x, y, a = rng.normal(size=(12, 1)), rng.normal(size=(12, 1)) * rng.uniform(0.2, 3), rng.random(12)
        one = st.sliced_sketch(x, a, n_atoms=2, theta=np.ones((1, 1)))
        two = st.sliced_sketch(y, n_atoms=2, theta=np.ones((1, 1)))
        bounds = st.sketch_sliced_wasserstein(one, two, return_bounds=True)
        close(st.sketch_sliced_wasserstein(two, one, return_bounds=True), bounds, atol=1e-9)
        assert bounds[1] <= st.solve_line(x[:, 0], y[:, 0], a / a.sum()).cost ** 0.5 + 1e-9


def test_inverse_map_of_a_repeated_target_point():
    X, Y = np.arange(4.0)[:, None], np.array([[0.0], [0.0], [5.0], [5.0]])
    T = st.SliceMatchingMap(n_steps=1, rng=0).fit(X, Y)
    close(T.inverse_transform(np.array([[0.0], [5.0]])), [[0.5], [2.5]])


def test_map_averages_ties_up_to_rounding():
    from sliced_transport.backends import get_backend
    from sliced_transport.maps import _average_ties
    x, y = np.array([[1.0, np.nextafter(1.0, 2), 2.0]]), np.array([[0.0, 1.0, 3.0]])
    close(_average_ties(get_backend(x), x, y, 1.0), [[0.5, 0.5, 3.0]])


def test_barycenter_with_fewer_projections_than_dimensions():
    X = np.random.default_rng(0).normal(size=(20, 4))
    Z = st.sliced_wasserstein_barycenter([X], n_points=20, init=X[::-1] + 1, n_projections=1, n_iter=1, rng=0)
    theta = Z - X[::-1] - 1
    theta = theta[0] / np.linalg.norm(theta[0])
    close(np.sort(Z @ theta), np.sort(X @ theta), atol=1e-9)


def test_barycenter_starts_from_the_points_with_mass():
    from sliced_transport.backends import get_backend
    from sliced_transport.barycenter import _draw_points
    Xs = [np.zeros((5, 2)), np.ones((5, 2))]

    def draw(a, share):
        return _draw_points(get_backend(Xs[0]), Xs, a, np.array(share), 50, 0)

    assert (draw([None, None], [1.0, 0.0]) == 0).all()
    Xs[0][0] = 7
    assert (draw([np.array([0, 0.25, 0.25, 0.25, 0.25]), None], [1.0, 0.0]) == 0).all()


def test_auto_projections_atol_with_a_power():
    costs = 4.0 + np.tile([-1.0, 1.0], 500)
    auto = st.AutoProjections(rtol=0.0, atol=0.1, power=0.5)
    assert auto.assess(costs).n_required == np.ceil((auto.z * costs.std(ddof=1) / 0.4) ** 2)


def test_auto_projections_equal_costs_have_converged():
    assert st.AutoProjections(n_min=2).assess([1.0, 1.0]).converged


def test_mixture_search_clips_the_gradient():
    rng = np.random.default_rng(0)
    G, H = (st.GaussianMixture(np.full(5, 0.2), 30 * rng.normal(size=(5, 2)), np.tile(np.eye(2), (5, 1, 1)))
            for _ in range(2))
    options = dict(theta=np.array([[0.6, 0.8, 0.6, 0.8]]), n_steps=10, rng=0, noise=0.3)
    still = st.gmm.optimize_mixture_slice(G, H, lr=1e-12, **options)
    close(st.gmm.optimize_mixture_slice(G, H, lr=1.0, max_grad_norm=1e-12, **options).theta, still.theta, atol=1e-6)


def test_slicer_batches_keep_the_weights():
    torch = pytest.importorskip("torch")
    from sliced_transport.slicer import _minibatch
    X, w = torch.arange(6.0)[:, None], torch.arange(6.0) / 15
    x, _, a, _ = _minibatch(torch, X, X, w, None, 4, torch.Generator().manual_seed(0))
    close(a, x[:, 0] / x.sum(), rtol=1e-6)


def test_slicer_does_not_depend_on_the_scale():
    pytest.importorskip("torch")
    X, Y, _, _ = _clouds()
    one, two = (st.LearnedSlicer().fit([(c * X, c * Y)], n_steps=3) for c in (1.0, 1024.0))
    close(two.values(1024 * X), one.values(X), rtol=1e-6)


def test_circle_weight_gradient_with_another_total_mass():
    torch = pytest.importorskip("torch")
    X, Y, a, b = _clouds()
    a, b = (torch.tensor(3 * w, requires_grad=True) for w in (a, b))
    cost = st.solve_circle(torch.tensor(X[:, 0] % 1), torch.tensor(Y[:, 0] % 1), a, b).cost
    cost.backward()
    close((a.grad @ a + b.grad @ b).item(), cost.item())


def test_circle_warns_about_hours():
    with pytest.warns(UserWarning, match="fractions of a turn"):
        st.solve_circle(np.array([10.0, 11.0]), np.array([10.5, 12.0]))


def test_circle_frames_of_the_axes():
    from sliced_transport.samplers.qmc import _frames_from_normals
    F = _frames_from_normals(np.eye(3))
    close(np.swapaxes(F, 1, 2) @ F, np.tile(np.eye(2), (3, 1, 1)), atol=1e-14)


def test_mix_normalizes_the_symmetric_part():
    from sliced_transport.backends import get_backend
    raw = np.random.default_rng(0).normal(size=(4, 2 + 2 + 4))
    A = st.projections.GaussianMix().normalize(get_backend(raw), raw, 2)[:, 4:].reshape(-1, 2, 2)
    close(A, np.swapaxes(A, 1, 2))
    close((A * A).sum((1, 2)), 1)


def test_circular_with_a_direction_of_any_norm():
    X, theta = np.array([[1.0, 2.0]]), np.array([[3.0, -1.0]])
    close(st.projections.Circular(2.0)(X, theta)[0, 0], np.linalg.norm(X[0] - 2 * theta[0]))


def test_log_gradient_with_close_eigenvalues():
    torch = pytest.importorskip("torch")
    from sliced_transport._matrix import _matrix_function
    from sliced_transport.backends import get_backend
    S = torch.tensor([[1.0, 0.03], [0.03, 1.15]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda S: _matrix_function(get_backend(S), S, "log"), S)


def test_stream_summary_holds_no_graph():
    torch = pytest.importorskip("torch")
    x = torch.randn(6, 2, dtype=torch.float64, requires_grad=True)
    s = st.SlicedStream(2, n_projections=5, rng=0, like=x).update(x)
    assert not st.stream_sliced_cost(s, s.twin().update(x + 1)).requires_grad


def test_reference_plan_holds_no_graph():
    torch = pytest.importorskip("torch")
    X, Y, a, _ = (torch.tensor(z) for z in _clouds())
    assert not st.sliced_reference_plan(X, Y, a.requires_grad_(), rng=0, delta=0.1).requires_grad


def test_srot_never_exceeds_n_iter():
    X, Y, _, _ = _clouds()
    options = dict(eps=0.1, n_projections=5, rng=0, n_iter=5, warn=False)
    close(st.sliced_regularized_ot(X, Y, tol=1e-30, check_every=4, **options), st.sliced_regularized_ot(X, Y, **options),
          rtol=1e-12)


def test_srot_warning_is_relative_to_the_mass():
    X, Y, a, b = _clouds()
    with pytest.warns(UserWarning, match="stopped before converging"):
        st.sliced_regularized_ot(X, Y, 1e-6 * a, 1e-6 * b, eps=0.05, n_projections=5, rng=0, n_iter=2)


def test_srot_when_the_kernel_underflows():
    X, Y, a, b = _clouds()
    far = Y + 100
    _, P = st.sliced_regularized_ot(X, far, a, b, eps=1.0, n_projections=5, rng=0, return_plan=True, tol=1e-9)
    close(P.sum(1), a, atol=1e-8)


def test_plain_sinkhorn_potentials():
    from sliced_transport import regularized as reg
    X, Y, a, b = _clouds()
    C, ref = reg.sqeuclidean_cost(X, Y), np.outer(a, b)
    args = reg._prepare_sinkhorn(a, b, C, ref, 2.0, 500, 10)
    P, log, _ = reg._sinkhorn(*args, 2.0, 500, None, 10, False, True, False)
    close(P, ref * np.exp((log["f"][:, None] + log["g"] - C) / 2.0))


def test_unbalanced_warning_is_relative_to_the_mass():
    X, Y, a, b = _clouds()
    with pytest.warns(UserWarning, match="of the mass is left"):
        _, A, _ = st.unbalanced_sliced_ot(X, Y + 10, 1000 * a, 1000 * b, reg_m=5.0, theta=np.eye(3), return_weights=True)
    assert A.sum() > 0.01


def test_partial_matches_a_pair_at_the_exact_price():
    r = st.PartialLineSolver(penalty=0.5, cost=1.0).solve(np.zeros(1), np.ones(1), return_plan=True)
    close(r.plan.w, [1.0])


def test_circle_with_masses_equal_up_to_rounding():
    for seed in range(20):
        rng = np.random.default_rng(seed)
        u, v, a, b = rng.random(5), rng.random(4), rng.random(5) + 0.1, rng.random(4) + 0.1
        a[np.argmax(u)] = 1e-9
        a, b = a / a.sum(), b / b.sum()
        result = st.solve_circle(u, v, a, b / (1 + 3e-8), return_plan=True)
        assert result.plan.w.min() >= 0
        close(result.cost, st.solve_circle(u, v, a, b).cost, atol=1e-6)


def test_sketch_lower_bound_with_an_outlier():
    x, y = np.array([0.0, 0.0, 35.2, 0.0]), np.array([-1.0, -1.0, 4.9, 2.3])
    s, t = (st.sliced_sketch(z[:, None], n_atoms=2, theta=np.ones((1, 1))) for z in (x, y))
    assert st.sketch_sliced_wasserstein(s, t, return_bounds=True)[1] <= st.solve_line(x, y).cost ** 0.5


def test_jax_grad_of_gromov_weights_and_automatic_projections():
    jax = pytest.importorskip("jax")
    torch = pytest.importorskip("torch")
    X, Y, a, b = (np.asarray(z, np.float32) for z in _clouds())
    options = dict(theta=np.eye(3, dtype=np.float32)[:2], init=np.eye(3))
    w = torch.tensor(a, requires_grad=True)
    st.sliced_gromov_wasserstein(*(torch.tensor(z) for z in (X, Y)), w, torch.tensor(b), **options).backward()
    grad = jax.grad(lambda a: st.sliced_gromov_wasserstein(*map(jax.numpy.asarray, (X, Y)), a, jax.numpy.asarray(b),
                                                           **options))(jax.numpy.asarray(a))
    close(grad, w.grad, atol=2e-3)

    auto = st.AutoProjections(rtol=0.2, n_min=32)
    x, y = jax.numpy.asarray(X), jax.numpy.asarray(Y)
    assert np.isfinite(jax.grad(lambda x: st.sliced_wasserstein(x, y, n_projections=auto, rng=0))(x)).all()
