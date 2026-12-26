# SPDX-License-Identifier: MIT
"""Regression tests: zero weights, precisions, scales and inputs that must be refused."""

from functools import partial

import numpy as np
import pytest

import sliced_transport as st

torch = pytest.importorskip("torch")
P = st.projections
F32 = torch.float32


def cloud(seed, n=30, d=4):
    return np.random.default_rng(seed).normal(size=(n, d))


def weights(seed, n=30):
    w = np.random.default_rng(seed).random(n)
    return w / w.sum()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("lib", [np.asarray, torch.as_tensor])
def test_far_atoms_of_zero_weight_change_nothing(dtype, lib):
    """Rounding of the total masses must not send mass to the last sorted atoms when their weight is 0."""
    for seed in range(60):
        rng = np.random.default_rng(seed)
        u, v = rng.normal(size=9).astype(dtype), rng.normal(size=7).astype(dtype)
        a, b = weights(seed, 9).astype(dtype), weights(seed + 1000, 7).astype(dtype)
        far = np.array([-1e4, 1e4, 1e4], dtype)
        U, V, A, B = np.append(u, far), np.append(v, far * 2), np.append(a, 0 * far), np.append(b, 0 * far)
        want = float(st.solve_line(lib(u), lib(v), lib(a), lib(b)).cost)
        res = st.solve_line(lib(U), lib(V), lib(A), lib(B), return_plan=True)
        assert float(res.cost) == pytest.approx(want, rel=20 * float(np.finfo(dtype).eps))
        plan = np.asarray(res.plan.to_dense())
        assert not plan[9:].any() and not plan[:, 7:].any()
        orlicz = [float(st.solve_line(*map(lib, z), cost=st.Orlicz()).cost) for z in ((u, v, a, b), (U, V, A, B))]
        assert orlicz[1] == pytest.approx(orlicz[0], rel=100 * float(np.finfo(dtype).eps))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_zero_weight_atoms_on_the_circle(dtype):
    for seed in range(60):
        rng = np.random.default_rng(seed)
        u, v = (0.9 * rng.random(9)).astype(dtype), (0.9 * rng.random(7)).astype(dtype)
        a, b = weights(seed, 9).astype(dtype), weights(seed + 1000, 7).astype(dtype)
        end = np.array([0.95, 0.99], dtype)
        res = st.solve_circle(np.append(u, end), np.append(v, end), np.append(a, 0 * end), np.append(b, 0 * end),
                              return_plan=True)
        want = float(st.solve_circle(u, v, a, b).cost)
        assert float(res.cost) == pytest.approx(want, rel=1e-3 if dtype == np.float32 else 1e-10, abs=1e-7)
        plan = np.asarray(res.plan.to_dense())
        assert not plan[9:].any() and not plan[:, 7:].any()


def test_weight_gradient_at_a_zero_weight_end():
    """Moving mass eps to the last atom of zero weight changes the cost at the rate given by the gradient."""
    u, v = np.array([0.1, 0.2, 0.45]), np.array([0.15, 0.3])
    a, b = np.array([0.6, 0.4, 0.0]), np.array([0.5, 0.5])
    A, B = torch.tensor(a, requires_grad=True), torch.tensor(b)
    st.solve_line(torch.tensor(u), torch.tensor(v), A, B).cost.backward()
    eps, move = 1e-7, np.array([0.0, -1.0, 1.0])
    slope = (st.solve_line(u, v, a + eps * move, b).cost - st.solve_line(u, v, a, b).cost) / eps
    assert float(A.grad @ torch.tensor(move)) == pytest.approx(float(slope), abs=1e-5)


def test_quantile_at_the_total_mass_ignores_zero_weights():
    w = np.append(weights(0), 0.0)
    assert st.quantile(np.append(np.arange(30.0), 1e6), np.array([1.0 + 1e-15]), w)[0] == 29


def test_barycentric_rows_of_zero_mass_are_zero():
    for seed in range(40):
        X, a = cloud(seed), weights(seed)
        a[:5] = 0
        out = st.sliced_barycentric(X, cloud(seed + 1), a / a.sum(), weights(seed + 2), rng=seed)
        assert not out[:5].any() and np.isfinite(out).all()


@pytest.mark.parametrize("log_domain", [True, False])
def test_srot_gradient_with_zero_weights(log_domain):
    a, b = weights(0), weights(1)
    a[3] = b[7] = 0
    X = torch.tensor(cloud(0, d=2), requires_grad=True)
    A = torch.tensor(a / a.sum(), requires_grad=True)
    val = st.sliced_regularized_ot(X, torch.tensor(cloud(1, d=2)), A, torch.tensor(b / b.sum()), eps=1.0, rng=0,
                                   log_domain=log_domain, delta=0.0)
    val.backward()
    assert torch.isfinite(val) and torch.isfinite(X.grad).all() and not X.grad[3].any()
    if log_domain:
        assert torch.isfinite(A.grad).all()


@pytest.mark.parametrize("log_domain", [False, True])
def test_srot_gradient_with_zero_weights_in_jax(log_domain):
    jax = pytest.importorskip("jax")
    a, b = weights(0), weights(1)
    a[3] = b[7] = 0
    X, Y, a, b = cloud(0, d=2), cloud(1, d=2), a / a.sum(), b / b.sum()
    options = dict(eps=1.0, theta=np.eye(2), log_domain=log_domain, n_iter=20, warn=False)
    grad = jax.grad(lambda X: st.sliced_regularized_ot(X, *map(jax.numpy.asarray, (Y, a, b)), **options))(jax.numpy.asarray(X))
    x = torch.tensor(X, requires_grad=True)
    st.sliced_regularized_ot(x, *map(torch.tensor, (Y, a, b)), **options).backward()
    np.testing.assert_allclose(grad, x.grad, atol=1e-5 if grad.dtype == np.float32 else 1e-12)


@pytest.mark.parametrize("cost", [1, st.Orlicz(st.costs.ExpN(1)), st.Orlicz(st.costs.PowerN(1)), st.Orlicz(lambda t: t + t * t)])
def test_equal_measures_have_a_zero_gradient_in_jax(cost):
    jax = pytest.importorskip("jax")
    u = jax.numpy.asarray([0.0, 1.0, 3.0])
    for a in (None, jax.numpy.asarray([0.2, 0.3, 0.5])):
        grad = jax.grad(lambda u, v: st.solve_line(u, v, a, a, cost=cost).cost)(u, u)
        np.testing.assert_array_equal(grad, 0)


@pytest.mark.parametrize("name", ["cholesky", "affine", "logeuclidean", "mahalanobis"])
def test_float32_in_float32_out(name):
    d = 3
    G = cloud(0, 20, d * d).reshape(20, d, d)
    S = torch.tensor((G @ G.transpose(0, 2, 1) + np.eye(d)).reshape(20, -1), dtype=F32)
    A = np.diag([1.0, 2.0, 3.0])
    proj = {"cholesky": P.SPDLogCholesky(), "affine": P.SPDAffineInvariant(), "logeuclidean": P.SPDLogEuclidean(),
            "mahalanobis": P.Mahalanobis(A)}[name]
    X, Y = (torch.tensor(cloud(1, 20, d), dtype=F32),) * 2 if name == "mahalanobis" else (S[:10], S[10:])
    out = st.sliced_cost_details(X, Y, projection=proj, rng=0, n_projections=5)
    assert out.value.dtype == out.theta.dtype == F32
    assert st.sliced_cost(X, Y, projection=proj, theta=out.theta.double()).dtype == F32


def test_kernels_accept_a_theta_of_another_precision():
    Xs = [torch.tensor(cloud(s), dtype=F32) for s in range(3)]
    theta = torch.as_tensor(st.SphereIID().sample(8, 4, rng=0, like=np.zeros(1)))
    assert st.pairwise_sliced_wasserstein(Xs, theta=theta).dtype == F32
    assert st.sliced_wasserstein_embedding(Xs, theta=theta).dtype == F32


@pytest.mark.parametrize("p", [1, 1.5, 2])
def test_pairwise_presorted_equals_one_by_one(p):
    Xs = np.stack([cloud(s) for s in range(4)])
    D = st.pairwise_sliced_wasserstein(Xs, p=p, rng=0)
    ones = [np.ones(30) / 30] * 4
    np.testing.assert_allclose(D, st.pairwise_sliced_wasserstein(Xs, a=ones, p=p, rng=0), rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("scale", [1e-10, 1e10])
def test_optimized_slices_do_not_depend_on_the_unit(scale):
    X, Y = cloud(0), cloud(1) * 1.5 + 0.3
    one, other = st.optimize_slices(X, Y, n_projections=1), st.optimize_slices(scale * X, scale * Y, n_projections=1)
    assert float(other.value) / scale**2 == pytest.approx(float(one.value), rel=1e-6)


def test_numpy_scalars_are_exponents():
    X, Y = cloud(0), cloud(1)
    want = st.sliced_wasserstein(X, Y, p=2, rng=0)
    assert st.sliced_wasserstein(X, Y, p=np.int64(2), rng=0) == want == st.sliced_wasserstein(X, Y, p=np.float32(2), rng=0)


def test_refused_inputs():
    X, Y, a = cloud(0), cloud(1), weights(0)
    bad = a.copy()
    bad[0] = -bad[0]
    with pytest.raises(ValueError, match="nonnegative"):
        st.sliced_cost(X, Y, bad, bad)
    with pytest.raises(ValueError, match="mass"):
        st.solve_line(X[:, 0], Y[:, 0], 3e-7 * a, 9e-7 * a)
    with pytest.raises(ValueError, match="finite"):
        st.sliced_wasserstein(X, Y, p=np.inf)
    with pytest.raises(ValueError, match="eps"):
        st.sliced_regularized_ot(X, Y, eps=np.float32(-1))
    with pytest.raises(ValueError, match="NaN or infinite"):
        st.sliced_cost(X * np.nan, Y, n_projections="auto", rng=0)
    batch = np.stack([a, a, a])
    lifted = partial(st.lifted_sliced_ot, ground_cost="euclidean")
    for f in (st.sliced_plan, lifted, st.sliced_barycentric):
        with pytest.raises(ValueError, match="vectors of weights"):
            f(X, Y, batch, batch)
    for f in (lambda: st.sliced_barycentric(X, Y, n_projections="auto"), lambda: st.SlicedStream(4, n_projections="auto"),
              lambda: st.pairwise_sliced_wasserstein([X, Y], n_projections="auto")):
        with pytest.raises(TypeError, match="automatic"):
            f()


def test_stream_slices_given_by_the_user():
    X = cloud(0) + 0.5
    ints = st.SlicedStream(4, st.quantile_estimators.StoreAll(), theta=np.eye(4, dtype=int)).update(X)
    floats = st.SlicedStream(4, st.quantile_estimators.StoreAll(), theta=np.eye(4)).update(X)
    np.testing.assert_array_equal(ints.distribution()[0], floats.distribution()[0])
    assert st.SlicedStream(4, theta=np.eye(4).tolist()).theta.shape == (4, 4)
    assert st.SlicedStream(4, theta=torch.eye(4), like=torch.zeros(1, dtype=torch.float64)).theta.dtype == torch.float64
    with pytest.raises(ValueError, match="theta"):
        st.SlicedStream(4, theta=np.eye(3))


def test_streams_with_different_projections_are_refused():
    theta = np.eye(4)
    make = lambda proj: st.SlicedStream(4, projection=proj, theta=theta).update(cloud(0))
    pairs = [(P.Circular(1.0), P.Circular(5.0)), (P.Mahalanobis(np.eye(4)), P.Mahalanobis(2 * np.eye(4)))]
    for one, other in pairs:
        with pytest.raises(ValueError, match="projections"):
            st.stream_sliced_wasserstein(make(one), make(other))
    same = st.stream_sliced_wasserstein(make(P.Mahalanobis(np.eye(4))), make(P.Mahalanobis(np.eye(4))))
    assert same == pytest.approx(0, abs=1e-12)


def test_barycentric_with_frames_matches_the_plan():
    X, Y, a, b = cloud(0), cloud(1, 25), weights(0), weights(1, 25)
    for reduce in ("mean", "softmax"):
        kw = dict(sampler=st.StiefelIID(2), n_projections=6, rng=0, reduce=reduce)
        plan = st.sliced_plan(X, Y, a, b, output="dense", **kw)
        want = plan @ Y / plan.sum(1, keepdims=True)
        np.testing.assert_allclose(st.sliced_barycentric(X, Y, a, b, **kw), want, rtol=1e-10)
        np.testing.assert_allclose(st.sliced_barycentric(X, Y, a, b, chunk_size=4, **kw), want, rtol=1e-10)


def test_srot_takes_images():
    rng = np.random.default_rng(0)
    X, Y = rng.random((12, 1, 8, 8)), rng.random((12, 1, 8, 8))
    for f in (st.sliced_regularized_ot, st.sparse_sliced_regularized_ot):
        assert np.isfinite(f(X, Y, eps=5.0, projection=P.Convolution(), rng=0, warn=False))


def test_nonlinear_osw_inside_no_grad():
    from sliced_transport.nonlinear import nonlinear_osw

    X, Y = torch.tensor(cloud(0), dtype=F32), torch.tensor(cloud(1) + 1, dtype=F32)
    with torch.no_grad():
        assert float(nonlinear_osw(X, Y, max_iter=5).value) > 0


def test_gaussian_mixture_from_lists():
    m = st.gmm.GaussianMixture([0.5, 0.5], [[0.0, 0.0], [1.0, 1.0]], [[[1.0, 0.0], [0.0, 1.0]]] * 2)
    assert m.points.shape == (2, 6)


@pytest.mark.parametrize("name", ["sw", "sw1", "sw3", "energy", "swgg", "est", "max", "osw", "orlicz", "sphere",
                                  "stream", "mixture", "pairwise"])
def test_gradient_at_distance_zero_is_zero(name):
    Z = torch.tensor(cloud(0), requires_grad=True)
    X, Y = Z, Z.detach().clone()
    if name == "sphere":
        X, Y = X / X.norm(dim=1, keepdim=True), Y / Y.norm(dim=1, keepdim=True)
    if name == "mixture":
        w, S = torch.full((30,), 1 / 30, dtype=torch.float64), torch.eye(4, dtype=torch.float64).expand(30, 4, 4)
        X, Y = st.gmm.GaussianMixture(w, X, S), st.gmm.GaussianMixture(w, Y, S)
    if name == "stream":
        Y = st.SlicedStream(4, st.quantile_estimators.StoreAll(), rng=0, like=Y).update(Y)
    f = {"sw": st.sliced_wasserstein, "sw1": partial(st.sliced_wasserstein, p=1),
         "sw3": partial(st.sliced_wasserstein, p=3), "energy": st.energy_based_sliced_wasserstein,
         "swgg": st.min_swgg, "est": st.expected_sliced_transport, "max": st.max_sliced_wasserstein,
         "osw": st.optimal_sliced_wasserstein, "orlicz": st.sliced_orlicz_wasserstein,
         "sphere": st.spherical_sliced_wasserstein, "stream": st.stream_sliced_wasserstein,
         "mixture": st.gmm.sliced_mixture_wasserstein,
         "pairwise": lambda X, Y: st.pairwise_sliced_wasserstein([X, Y], rng=0).sum()}[name]
    value = f(X, Y)
    value.backward()
    assert float(value.detach()) == pytest.approx(0, abs=1e-7)
    assert torch.isfinite(Z.grad).all()
    if float(value.detach()) == 0 and name != "sw1":
        assert not Z.grad.any()


def test_mismatched_choices_are_refused():
    X, Y = cloud(0), cloud(1)
    S = X / np.linalg.norm(X, axis=1, keepdims=True)
    with pytest.raises(ValueError, match="circle"):
        st.sliced_cost(S, S, projection=st.SphereToCircle(), solver=st.LineSolver(2))
    with pytest.raises(ValueError, match="line"):
        st.sliced_plan(X, Y, solver=st.CircleSolver(2))
    for kw in (dict(solver=st.LineSolver(1)), dict(ground_cost=st.lifted.Euclidean(1))):
        with pytest.raises(ValueError, match="exponent"):
            st.sliced_wasserstein(X, Y, p=2, **kw)
    with pytest.raises(ValueError, match="exponent"):
        st.Lifted(st.Linear(), "min", st.lifted.BuresWasserstein(), p=1)
    assert st.sliced_wasserstein(X, Y, p=1, solver=st.LineSolver(1), rng=0) == st.sliced_wasserstein(X, Y, p=1, rng=0)
    assert st.sliced_cost(X, Y, cost=2, ground_cost=st.lifted.Euclidean(1), rng=0) > 0


@pytest.mark.parametrize("solve", [partial(st.sliced_regularized_ot, delta=0.0), st.sparse_sliced_regularized_ot])
def test_srot_weight_gradient_is_finite_at_a_zero_weight(solve):
    X, Y = (torch.tensor(np.random.default_rng(s).normal(size=(5, 2))) for s in (0, 1))
    a = torch.tensor([0, 0.25, 0.25, 0.25, 0.25], dtype=torch.float64, requires_grad=True)
    solve(X, Y, a, eps=1.0, n_projections=8, rng=0, n_iter=200).backward()
    assert a.grad[0] == 0 and torch.isfinite(a.grad).all() and a.grad.abs().max() > 0


@pytest.mark.parametrize("power", [0.5, 1.0, 2.0])
def test_orlicz_gradient_of_equal_measures_is_zero(power):
    u = torch.arange(4.0, dtype=torch.float64, requires_grad=True)
    cost = st.solve_line(u, u.detach(), cost=st.costs.Orlicz(power=power)).cost
    cost.backward()
    assert cost.item() == 0 and (u.grad == 0).all()


def test_optimize_slices_accepts_a_list_as_start():
    X, Y = torch.randn(6, 2), torch.randn(6, 2) + 1
    res = st.optimize_slices(X, Y, init=[[1.0, 0.0]], n_projections=1, constraint="sphere", max_iter=3)
    assert res.theta.shape == (1, 2)


def _pair(seed=0, n=60):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 3)), rng.normal(size=(n, 3)) + 0.5


def test_split_mean_accepts_numpy_booleans():
    X, Y = _pair()
    kw = dict(rng=0, n_projections=10)
    assert st.sliced_cost(X, Y, split_mean=np.False_, **kw) == st.sliced_cost(X, Y, split_mean=False, **kw)
    assert st.sliced_cost(X, Y, split_mean=np.True_, **kw) == st.sliced_cost(X, Y, split_mean=True, **kw)


def test_stream_cost_does_not_depend_on_the_order_of_the_streams():
    X, Y = _pair()
    nu = st.SlicedStream(3, n_projections=20, rng=0).update(Y)
    mu = st.SlicedStream(3, theta=nu.theta).update(X)
    np.testing.assert_allclose(st.stream_sliced_cost(mu, nu), st.stream_sliced_cost(nu, mu), rtol=1e-12)


def test_frames_are_rejected_where_one_direction_per_slice_is_needed():
    X, _ = _pair()
    with pytest.raises(ValueError, match="one direction per projection"):
        st.SlicedStream(3, sampler=st.StiefelIID(2), n_projections=5, rng=0)
    with pytest.raises(ValueError, match="theta must have shape"):
        st.pairwise_sliced_wasserstein([X, X + 1], sampler=st.StiefelIID(2), rng=0)


def test_automatic_number_of_projections_counts_frames():
    X, Y = _pair()
    auto = st.AutoProjections(rtol=1e-3, n_max=100, warn=False)
    res = st.sliced_cost_details(X, Y, sampler=st.StiefelIID(3), n_projections=auto, rng=0, split_mean=False)
    assert res.costs.shape == (300,)
    est = st.estimate_n_projections(X, Y, sampler=st.StiefelIID(3), rtol=0.03, rng=0, n_pilot=64, split_mean=False)
    assert est.n_used == 64
    alone = st.estimate_n_projections(X, Y, rtol=0.03, rng=0, n_pilot=64, split_mean=False)
    assert 3 * est.n_projections < alone.n_projections


def test_lifted_checks_the_call_options_with_and_without_the_plan():
    X, Y = _pair()
    distance = st.Lifted(st.Linear(), "mean", "euclidean")
    for return_plan in (False, True):
        with pytest.raises(ValueError, match="exponent"):
            distance(X, Y, rng=0, solver=st.LineSolver(1), return_plan=return_plan)
        with pytest.raises(ValueError, match="split_mean"):
            distance(X, Y, rng=0, split_mean=True, return_plan=return_plan)
        distance(X, Y, rng=0, split_mean="auto", return_plan=return_plan)


def test_mixture_distance_is_the_sliced_distance_of_the_encoded_gaussians():
    rng = np.random.default_rng(0)
    make = lambda: st.GaussianMixture(np.full(4, 0.25), rng.normal(size=(4, 2)), np.stack([np.eye(2)] * 4))
    s, t = make(), make()
    kw = dict(projection=st.projections.GaussianBusemann1D(), n_projections="auto", rng=0)
    want = st.sliced_wasserstein(s.points, t.points, s.weights, t.weights, **kw)
    assert st.gmm.sliced_mixture_wasserstein(s, t, projection="b1d", n_projections="auto", rng=0) == want
    plan = st.gmm.lifted_sliced_mixture_transport(s, t, rng=0)[1]
    assert st.gmm.mixture_map(s, t, plan)(np.zeros((0, 2))).shape == (0, 2)


@pytest.mark.parametrize("kind", ["uniform", "softmax", "zeros"])
@pytest.mark.parametrize("p", [1, 2, 3])
def test_line_weight_gradient_is_a_subgradient_at_tied_levels(kind, p):
    """C is convex in the weights: C(a + d) >= C(a) + <grad, d> for every mass-preserving d, also at ties."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    for _ in range(12):
        n, m = (int(k) for k in rng.integers(2, 7, 2))
        u, v = torch.tensor(rng.random(n)), torch.tensor(rng.random(m))
        b = torch.ones(m, dtype=torch.float64) / m
        if kind == "zeros":
            a, b = (torch.tensor(rng.integers(0, 3, k) + np.eye(k)[rng.integers(k)]) for k in (n, m))
            a, b = a / a.sum(), b / b.sum()
        else:
            a = torch.softmax(torch.zeros(n, dtype=torch.float64), 0)
            b = None if kind == "softmax" else b
        a.requires_grad_()
        cost = st.solve_line(u, v, a, b, cost=p).cost
        grad, = torch.autograd.grad(cost, a)
        for step in (1e-3, 0.1, 1.0):
            d = step * (torch.tensor(rng.dirichlet(np.ones(n))) - a.detach())
            assert st.solve_line(u, v, a.detach() + d, b, cost=p).cost >= cost.detach() + grad @ d - 1e-12


def test_quantile_finds_the_atom_of_a_float32_level():
    x = np.arange(1, 11, dtype=np.float32)
    np.testing.assert_array_equal(st.quantile(x, np.arange(1, 11, dtype=np.float32) / 10), x)


def test_numpy_stream_refuses_torch_points_clearly():
    torch = pytest.importorskip("torch")
    stream = st.SlicedStream(2, rng=0).update(np.zeros((5, 2)))
    for call in (stream.update, lambda Y: st.stream_sliced_wasserstein(stream, Y)):
        with pytest.raises(TypeError, match="like=X"):
            call(torch.zeros(4, 2))


def test_hybrid_ground_cost_has_the_common_exponent():
    E, H = st.lifted.Euclidean, st.lifted.HybridDistance
    assert H([(E(2), 2), (E(2), 1)]).p == 2 and np.isnan(H([(E(1), 2), (E(2), 1)]).p)
    assert H([(E(1), 2), (lambda x, y: abs(x - y).sum(-1), 1)]).p is None
    projection = st.projections.HierarchicalHybrid([(st.Linear(), 2), (st.Linear(), 2)])
    X = np.random.default_rng(0).normal(size=(6, 4))
    with pytest.raises(ValueError, match="exponent 1"):
        st.Lifted(projection, "min", H([(E(1), 2), (E(1), 2)]), p=2)(X, X + 1, rng=0)
