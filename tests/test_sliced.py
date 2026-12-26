# SPDX-License-Identifier: MIT
"""Sliced pipeline: samplers, projections, reducers, sliced_cost / sliced_wasserstein, sliced_plan.

References: POT (sliced_wasserstein_distance, max_sliced_wasserstein_distance,
sliced_wasserstein_sphere, sliced_wasserstein_sphere_unif, emd2, emd_1d) with
the same projections, a reference torch ISEBSW, and explicit dense plans.
"""

import numpy as np
import ot
import pytest
from _arrays import BACKENDS, HAS_CUDA, jax, jnp, needs_cuda, needs_jax, needs_torch, to_b, to_np, torch

import sliced_transport as st
from sliced_transport import (
    CircleSolver,
    Convex,
    Linear,
    SlicedPlan,
    SlicedResult,
    SphereIID,
    SphereToCircle,
    StiefelIID,
    semidiscrete_w2_uniform_circle,
    sliced_cost,
    sliced_cost_details,
    sliced_plan,
    sliced_wasserstein,
    solve_circle,
    solve_line,
)

REDUCES = ["mean", "max", "softmax"]


def problem(seed, n=30, m=20, d=5, L=25, weighted=True, sphere=False):
    """Point clouds X (n, d), Y (m, d), weights (or None) and explicit directions or frames."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    Y = rng.normal(size=(m, d)) * 0.7 + 0.5
    if sphere:
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Y = rng.normal(size=(m, d)) + 1.5 * np.eye(d)[0]
        Y /= np.linalg.norm(Y, axis=1, keepdims=True)
    a = b = None
    if weighted:
        a, b = rng.random(n) + 0.1, rng.random(m) + 0.1
        a, b = a / a.sum(), b / b.sum()
    theta = (StiefelIID(2) if sphere else SphereIID()).sample(L, d, rng=seed, like=X)
    return X, Y, a, b, theta


def uniform(w, n):
    return np.full(n, 1.0 / n) if w is None else w


def slice_dense_plans(X, Y, a, b, theta, p, circle=False):
    """Dense optimal 1D plans (L, n, m) of each slice, solved one slice at a time with numpy."""
    proj = SphereToCircle() if circle else Linear()
    u, v = proj(X, theta), proj(Y, theta)
    solve = solve_circle if circle else solve_line
    return np.stack([solve(u[l], v[l], a, b, cost=p, return_plan=True).plan.to_dense() for l in range(len(u))])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("p", [1, 2, 3])
def test_sliced_wasserstein_matches_pot(backend, weighted, p):
    X, Y, a, b, theta = problem(1, weighted=weighted)
    ref = ot.sliced_wasserstein_distance(X, Y, a, b, p=p, projections=theta.T)
    B = lambda z: to_b(z, backend)
    out = sliced_wasserstein(B(X), B(Y), B(a), B(b), p=p, theta=B(theta))
    np.testing.assert_allclose(to_np(out), ref, rtol=1e-10)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("p", [1, 2, 3])
def test_max_sliced_matches_pot(backend, weighted, p):
    X, Y, a, b, theta = problem(2, weighted=weighted)
    ref = ot.max_sliced_wasserstein_distance(X, Y, a, b, p=p, projections=theta.T)
    B = lambda z: to_b(z, backend)
    out = sliced_wasserstein(B(X), B(Y), B(a), B(b), p=p, theta=B(theta), reduce="max")
    np.testing.assert_allclose(to_np(out), ref, rtol=1e-10)


def test_uniform_equal_sizes_matches_pot():
    X, Y, _, _, theta = problem(3, n=25, m=25, weighted=False)
    for p in [1, 2, 3]:
        ref = ot.sliced_wasserstein_distance(X, Y, p=p, projections=theta.T)
        np.testing.assert_allclose(sliced_wasserstein(X, Y, p=p, theta=theta), ref, rtol=1e-10)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("p", [1, 2])
def test_spherical_sliced_matches_pot(backend, weighted, p):
    X, Y, a, b, frames = problem(4, weighted=weighted, sphere=True)
    ref = ot.sliced_wasserstein_sphere(X, Y, a, b, p=p, projections=frames, n_projections=len(frames))
    B = lambda z: to_b(z, backend)
    out = sliced_wasserstein(B(X), B(Y), B(a), B(b), p=p, theta=B(frames), projection=SphereToCircle())
    np.testing.assert_allclose(to_np(out), ref, rtol=1e-9)


def test_sphere_projection_matches_pot_coordinates():
    X, _, _, _, frames = problem(5, sphere=True)
    ref, _ = ot.sliced.projection_sphere_to_circle(X, n_projections=len(frames), projections=frames)
    out = SphereToCircle()(X, frames)
    assert out.shape == (len(frames), len(X))
    np.testing.assert_allclose(out, ref, rtol=1e-14, atol=1e-15)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("weighted", [False, True])
def test_sphere_unif_matches_pot(backend, weighted):
    """Projection + semidiscrete solver reproduce POT's sliced_wasserstein_sphere_unif."""
    X, _, a, _, frames = problem(6, weighted=weighted, sphere=True)
    ref = ot.sliced_wasserstein_sphere_unif(X, a, projections=frames, n_projections=len(frames))
    if weighted:
        coords, _ = ot.sliced.projection_sphere_to_circle(X, n_projections=len(frames), projections=frames)
        order = np.argsort(coords, axis=1)
        ref = np.mean([ot.semidiscrete_wasserstein2_unif_circle(coords[l, o], a[o]) for l, o in enumerate(order)])
        ref = ref ** 0.5
    u = SphereToCircle()(to_b(X, backend), to_b(frames, backend))
    out = st.Mean()(semidiscrete_w2_uniform_circle(u, to_b(a, backend))) ** 0.5
    np.testing.assert_allclose(to_np(out), ref, rtol=1e-10)


def _isebsw_reference(X, Y, theta, p):
    """Reference ISEBSW with the projections passed in (sums over points)."""
    L = theta.shape[0]
    X_prod = torch.matmul(X, theta.transpose(0, 1))
    Y_prod = torch.matmul(Y, theta.transpose(0, 1))
    wd = torch.abs(torch.sort(X_prod, dim=0)[0] - torch.sort(Y_prod, dim=0)[0])
    wd = torch.sum(torch.pow(wd, p), dim=0, keepdim=True).view(1, L)
    weights = torch.softmax(wd, dim=1)
    return torch.pow(torch.sum(weights * wd, dim=1).mean(), 1. / p)


@needs_torch
@pytest.mark.parametrize("p", [1, 2, 3])
def test_energy_matches_isebsw_values_and_grads(p):
    n = 40
    X, Y, _, _, theta = problem(7, n=n, m=n, d=4, L=30, weighted=False)
    X, Y, theta = (torch.as_tensor(z) for z in (X, Y, theta))
    X1, X2 = X.clone().requires_grad_(), X.clone().requires_grad_()
    ref = _isebsw_reference(X1, Y, theta, p)
    h = Convex(lambda z: n * abs(z) ** p)
    out = sliced_cost(X2, Y, theta=theta, cost=h, reduce="softmax") ** (1.0 / p)
    np.testing.assert_allclose(to_np(out), to_np(ref), rtol=1e-10)
    g_ref, = torch.autograd.grad(ref, X1)
    g, = torch.autograd.grad(out, X2)
    np.testing.assert_allclose(to_np(g), to_np(g_ref), rtol=1e-10, atol=1e-14)


def test_reducer_weights_and_values():
    c = np.array([[0.3, 2.0, 2.0, -1.0], [1.0, 1.0, 1.0, 1.0]])
    for name in REDUCES:
        r = st.reducers.as_reducer(name)
        w = r.weights(c)
        np.testing.assert_allclose(w.sum(-1), 1.0, rtol=1e-15)
        assert (w >= 0).all()
        np.testing.assert_allclose(r(c), (w * c).sum(-1), rtol=1e-15)
    np.testing.assert_array_equal(st.Max().weights(c)[0], [0, 1, 0, 0])
    np.testing.assert_allclose(st.Softmax().weights(c)[0], np.exp(c[0]) / np.exp(c[0]).sum(), rtol=1e-15)
    with pytest.raises(ValueError):
        st.reducers.as_reducer("median")


def _l1(x, y):
    return abs(x - y).sum(-1)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("reduce", REDUCES)
@pytest.mark.parametrize("p", [1, 2])
def test_lifted_equals_explicit_plan_cost(backend, reduce, p):
    X, Y, a, b, theta = problem(8, weighted=True)
    G = slice_dense_plans(X, Y, a, b, theta, p)
    diff = X[:, None, :] - Y[None, :, :]
    B = lambda z: to_b(z, backend)
    for lifted, C in [("euclidean", np.linalg.norm(diff, axis=-1) ** p), (_l1, np.abs(diff).sum(-1))]:
        per_slice = (G * C).sum((1, 2))
        res = sliced_cost_details(B(X), B(Y), B(a), B(b), theta=B(theta), cost=p, ground_cost=lifted, reduce=reduce)
        np.testing.assert_allclose(to_np(res.costs), per_slice, rtol=1e-12)
        w = st.reducers.as_reducer(reduce).weights(per_slice)
        np.testing.assert_allclose(to_np(res.value), (w * per_slice).sum(), rtol=1e-12)
        if lifted == "euclidean":
            exact = ot.emd2(a, b, C)
            assert (per_slice >= exact * (1 - 1e-12)).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_lifted_sphere_geodesic_with_circle_plans(backend):
    X, Y, a, b, frames = problem(9, weighted=True, sphere=True)
    G = slice_dense_plans(X, Y, a, b, frames, 2, circle=True)
    C = np.arccos(np.clip(X @ Y.T, -1, 1)) ** 2
    B = lambda z: to_b(z, backend)
    out = sliced_cost(B(X), B(Y), B(a), B(b), theta=B(frames), projection=SphereToCircle(), cost=2,
                      ground_cost="sphere_geodesic")
    np.testing.assert_allclose(to_np(out), (G * C).sum((1, 2)).mean(), rtol=1e-9)
    assert to_np(out) >= ot.emd2(a, b, C) * (1 - 1e-12)


def test_lifted_named_metrics_need_power_cost():
    X, Y, _, _, theta = problem(10)
    with pytest.raises(ValueError, match="exponent"):
        sliced_cost(X, Y, theta=theta, cost=lambda z: z * z, ground_cost="euclidean")
    with pytest.raises(ValueError):
        sliced_cost(X, Y, theta=theta, ground_cost="cosine")


def test_lifted_metric_edge_gradients_are_finite():
    if torch is None:
        pytest.skip("no torch")
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.float64)
    for f in [st.Euclidean(1), st.Euclidean(3), st.SphereGeodesic(1), st.SphereGeodesic(2)]:
        g, = torch.autograd.grad(f(x, y).sum(), x)
        assert torch.isfinite(g).all(), f
    np.testing.assert_allclose(to_np(st.SphereGeodesic(1)(x, y)), [0.0, np.pi])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("reduce", REDUCES)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("circle", [False, True])
def test_sliced_plan_marginals_and_average(backend, reduce, weighted, circle):
    X, Y, a, b, theta = problem(11, weighted=weighted, sphere=circle)
    kw = dict(theta=to_b(theta, backend), reduce=reduce, projection=SphereToCircle() if circle else Linear())
    B = lambda z: to_b(z, backend)
    plan = sliced_plan(B(X), B(Y), B(a), B(b), **kw)
    assert isinstance(plan, SlicedPlan) and plan.i.shape == (len(theta) * (len(X) + len(Y)),)
    P = to_np(plan.to_dense())
    np.testing.assert_allclose(P.sum(1), uniform(a, len(X)), atol=1e-12)
    np.testing.assert_allclose(P.sum(0), uniform(b, len(Y)), atol=1e-12)
    G = slice_dense_plans(X, Y, a, b, theta, 2, circle=circle)
    costs = to_np(sliced_cost_details(B(X), B(Y), B(a), B(b), **kw).costs)
    w = st.reducers.as_reducer(reduce).weights(costs)
    np.testing.assert_allclose(P, np.einsum("l,lnm->nm", w, G), atol=1e-12)
    np.testing.assert_allclose(to_np(sliced_plan(B(X), B(Y), B(a), B(b), output="dense", **kw)), P, atol=1e-15)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("weighted", [False, True])
def test_sliced_plan_1d_equals_emd_1d(backend, weighted):
    rng = np.random.default_rng(12)
    x, y = rng.normal(size=(17, 1)), rng.normal(size=(23, 1))
    a, b = (rng.random(17) + 0.1, rng.random(23) + 0.1) if weighted else (None, None)
    if weighted:
        a, b = a / a.sum(), b / b.sum()
    ref = ot.emd_1d(x[:, 0], y[:, 0], a, b, metric="sqeuclidean")
    B = lambda z: to_b(z, backend)
    P = sliced_plan(B(x), B(y), B(a), B(b), theta=B([[1.0]]), output="dense")
    np.testing.assert_allclose(to_np(P), ref, atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_coalesce(backend):
    X, Y, a, b, theta = problem(13, weighted=True)
    B = lambda z: to_b(z, backend)
    for reduce in ["mean", "max"]:
        plan = sliced_plan(B(X), B(Y), B(a), B(b), theta=B(theta), reduce=reduce)
        c = plan.coalesce()
        i, j, w = to_np(c.i), to_np(c.j), to_np(c.w)
        key = i * len(Y) + j
        assert (np.diff(key) > 0).all() and (w != 0).all()
        assert len(w) < len(to_np(plan.w))
        np.testing.assert_allclose(to_np(c.to_dense()), to_np(plan.to_dense()), atol=1e-15)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("reduce", REDUCES)
@pytest.mark.parametrize("weighted", [False, True])
def test_sliced_plan_per_slice_access(backend, reduce, weighted):
    X, Y, a, b, theta = problem(14, m=30 if not weighted else 20, weighted=weighted)
    B = lambda z: to_b(z, backend)
    plan = sliced_plan(B(X), B(Y), B(a), B(b), theta=B(theta), reduce=reduce, return_slices=True)
    L = len(theta)
    costs = solve_line(theta @ X.T, theta @ Y.T, a, b).cost
    np.testing.assert_array_equal(to_np(plan.theta), theta)
    np.testing.assert_allclose(to_np(plan.costs), costs, rtol=1e-12)
    np.testing.assert_allclose(to_np(plan.slice_weights), st.reducers.as_reducer(reduce).weights(costs),
                               rtol=1e-12, atol=1e-300)
    S = plan.slices
    assert S.batch_shape == (L,) and len(S) == L
    K = S.i.shape[-1]
    assert plan.i.shape == (L * K,)
    G = slice_dense_plans(X, Y, a, b, theta, 2)
    for l in [0, 7, L - 1]:
        np.testing.assert_allclose(to_np(S[l].to_dense()), G[l], atol=1e-14)
        np.testing.assert_array_equal(to_np(plan.i[l * K:(l + 1) * K]), to_np(S[l].i))
        np.testing.assert_allclose(to_np(plan.w[l * K:(l + 1) * K]),
                                   to_np(S[l].w) * to_np(plan.slice_weights)[l], rtol=1e-15)
    P = np.einsum("l,lnm->nm", to_np(plan.slice_weights), to_np(S.to_dense()))
    np.testing.assert_allclose(P, to_np(plan.to_dense()), atol=1e-14)
    assert sliced_plan(B(X), B(Y), B(a), B(b), theta=B(theta), reduce=reduce).slices is None


@pytest.mark.parametrize("backend", BACKENDS)
def test_sliced_plan_exposes_sampled_theta(backend):
    X, Y, _, _, _ = problem(15)
    B = lambda z: to_b(z, backend)
    rng = jax.random.key(3) if backend == "jax" else 3
    plan = sliced_plan(B(X), B(Y), n_projections=12, rng=rng)
    assert tuple(plan.theta.shape) == (12, X.shape[1])
    np.testing.assert_array_equal(to_np(plan.theta), to_np(SphereIID().sample(12, X.shape[1], rng=rng, like=B(X))))
    np.testing.assert_allclose(to_np(plan.slice_weights), 1 / 12)
    c = plan.coalesce()
    assert c.theta is plan.theta and c.slice_weights is plan.slice_weights


def test_sliced_plan_return_slices_needs_coo():
    X, Y, _, _, theta = problem(16)
    with pytest.raises(ValueError, match="return_slices"):
        sliced_plan(X, Y, theta=theta, output="dense", return_slices=True)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("circle", [False, True])
def test_sliced_plan_index_dtype(backend, circle):
    X, Y, a, b, theta = problem(17, sphere=circle)
    kw = dict(theta=to_b(theta, backend), projection=SphereToCircle() if circle else Linear())
    B = lambda z: to_b(z, backend)
    p32 = sliced_plan(B(X), B(Y), B(a), B(b), index_dtype="int32", return_slices=True, **kw)
    p64 = sliced_plan(B(X), B(Y), B(a), B(b), return_slices=True, **kw)
    assert str(p32.i.dtype).endswith("int32") and str(p32.slices.j.dtype).endswith("int32")
    assert str(p64.i.dtype).endswith("int64") and str(p64.slices.j.dtype).endswith("int64")
    np.testing.assert_allclose(to_np(p32.to_dense()), to_np(p64.to_dense()), rtol=1e-14)
    c = p32.coalesce()
    assert str(c.i.dtype).endswith("int32")
    np.testing.assert_allclose(to_np(c.to_dense()), to_np(p32.to_dense()), atol=1e-15)


@pytest.mark.parametrize("backend", BACKENDS)
def test_coalesce_int32_no_overflow(backend):
    """i * m + j exceeds 2^31 for large n, m: coalesce must linearize in int64."""
    n = m = 100_000
    i = np.array([99_999, 5, 99_999, 7], dtype=np.int32)
    j = np.array([99_998, 3, 99_998, 99_999], dtype=np.int32)
    w = np.array([0.25, 0.25, 0.25, 0.25])
    if backend == "torch":
        i, j, w = torch.as_tensor(i), torch.as_tensor(j), torch.as_tensor(w)
    elif backend == "jax":
        i, j, w = jnp.asarray(i), jnp.asarray(j), jnp.asarray(w)
    c = SlicedPlan(i, j, w, n, m).coalesce()
    np.testing.assert_array_equal(to_np(c.i), [5, 7, 99_999])
    np.testing.assert_array_equal(to_np(c.j), [3, 99_999, 99_998])
    np.testing.assert_allclose(to_np(c.w), [0.25, 0.25, 0.5])


def dense_barycentric(P, values, transpose=False):
    P = P.T if transpose else P
    num = (P @ values.reshape(len(values), -1)).reshape((len(P),) + values.shape[1:])
    with np.errstate(invalid="ignore"):
        return num / P.sum(1).reshape((-1,) + (1,) * (values.ndim - 1))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("weighted", [False, True])
def test_plan1d_barycentric_matches_dense(backend, weighted):
    rng = np.random.default_rng(40)
    L, n = 4, 9
    m = 7 if weighted else n
    U, V = rng.normal(size=(L, n)), rng.normal(size=(L, m))
    a = b = None
    if weighted:
        a, b = rng.random(n) + 0.1, rng.random(m) + 0.1
        a[2] = 0.0
        a, b = a / a.sum(), b / b.sum()
    B = lambda z: to_b(z, backend)
    plan = solve_line(B(U), B(V), B(a), B(b), return_plan=True).plan
    G = to_np(plan.to_dense())
    for transpose, size in [(False, m), (True, n)]:
        for vals in (rng.normal(size=(size, 3)), rng.normal(size=size), rng.normal(size=(size, 2, 2))):
            out = to_np(plan.barycentric(B(vals), transpose=transpose))
            ref = np.stack([dense_barycentric(G[l], vals, transpose) for l in range(L)])
            ref = np.nan_to_num(ref, nan=0.0)
            assert out.shape == ref.shape
            np.testing.assert_allclose(out, ref, atol=1e-13)
            np.testing.assert_allclose(to_np(plan[1].barycentric(B(vals), transpose=transpose)), ref[1], atol=1e-13)
    with pytest.raises(ValueError, match="values must have shape"):
        plan.barycentric(B(rng.normal(size=(m + 1, 3))))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("reduce", REDUCES)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("circle", [False, True])
def test_sliced_barycentric_matches_plan(backend, reduce, weighted, circle):
    X, Y, a, b, theta = problem(41, m=30 if not weighted else 20, weighted=weighted, sphere=circle)
    kw = dict(theta=to_b(theta, backend), reduce=reduce, projection=SphereToCircle() if circle else Linear())
    B = lambda z: to_b(z, backend)
    plan = sliced_plan(B(X), B(Y), B(a), B(b), **kw)
    P = to_np(plan.to_dense())
    for transpose in [False, True]:
        ref = dense_barycentric(P, X if transpose else Y, transpose)
        np.testing.assert_allclose(to_np(plan.barycentric(B(X if transpose else Y), transpose=transpose)), ref,
                                   atol=1e-13)
        for chunk_size in [None, 1, 7]:
            out = st.sliced_barycentric(B(X), B(Y), B(a), B(b), transpose=transpose, chunk_size=chunk_size, **kw)
            np.testing.assert_allclose(to_np(out), ref, atol=1e-13, err_msg=f"{transpose} {chunk_size}")
    colors = np.random.default_rng(0).random((len(Y), 3))
    out = st.sliced_barycentric(B(X), B(Y), B(a), B(b), values=B(colors), chunk_size=4, **kw)
    np.testing.assert_allclose(to_np(out), dense_barycentric(P, colors), atol=1e-13)


def test_sliced_barycentric_sampling_and_errors():
    X, Y, _, _, _ = problem(42)
    plan = sliced_plan(X, Y, n_projections=13, rng=5)
    out = st.sliced_barycentric(X, Y, n_projections=13, rng=5, chunk_size=3)
    np.testing.assert_allclose(out, plan.barycentric(Y), atol=1e-13)
    with pytest.raises(ValueError, match="chunk_size"):
        st.sliced_barycentric(X, Y, n_projections=3, rng=0, chunk_size=0)
    with pytest.raises(ValueError, match="shapes"):
        st.sliced_barycentric(X[:, 0], Y, n_projections=3, rng=0)


@needs_torch
def test_barycentric_gradient_flows_to_values():
    X, Y, a, b, theta = problem(43)
    Yt = torch.tensor(Y, requires_grad=True)
    for f in (lambda y: st.sliced_barycentric(torch.tensor(X), y, torch.tensor(a), torch.tensor(b),
                                              theta=torch.tensor(theta), chunk_size=4),
              lambda y: sliced_plan(torch.tensor(X), y, torch.tensor(a), torch.tensor(b),
                                    theta=torch.tensor(theta)).barycentric(y)):
        g, = torch.autograd.grad(f(Yt)[:, 0].sum(), Yt)
        P = sliced_plan(X, Y, a, b, theta=theta, output="dense")
        np.testing.assert_allclose(to_np(g)[:, 0], (P / P.sum(1, keepdims=True)).sum(0), rtol=1e-12)
        np.testing.assert_array_equal(to_np(g)[:, 1:], 0.0)


@needs_jax
def test_jax_jit_sliced_barycentric_with_traced_key():
    X, Y, a, b, _ = problem(44)
    J = jnp.asarray
    f = jax.jit(lambda x, y, k: st.sliced_barycentric(x, y, J(a), J(b), n_projections=12, rng=k, chunk_size=5,
                                                      reduce="softmax"))
    out = f(J(X), J(Y), jax.random.key(1))
    ref = sliced_plan(J(X), J(Y), J(a), J(b), n_projections=12, rng=jax.random.key(1), reduce="softmax")
    np.testing.assert_allclose(out, ref.barycentric(J(Y)), atol=1e-13)
    g = jax.grad(lambda y: f(J(X), y, jax.random.key(1)).sum())(J(Y))
    assert np.isfinite(np.asarray(g)).all()


@needs_torch
def test_barycentric_projection_contracts_but_iterated_flow_does_not():
    """Documented behavior: T(X) collapses toward mean(Y); iterated 1D displacements reach Y."""
    g = torch.Generator().manual_seed(0)
    n, d = 400, 8
    X = torch.randn(n, d, generator=g, dtype=torch.float64)
    Y = torch.randn(300, d, generator=g, dtype=torch.float64) * 1.5 + 3.0
    T = st.sliced_barycentric(X, Y, n_projections=100, rng=0)
    assert T.var(0).mean() < 0.1 * Y.var(0).mean()
    np.testing.assert_allclose(to_np(T.mean(0)), to_np(Y.mean(0)), atol=0.1)
    Z = X.clone()
    for t in range(60):
        Z.requires_grad_(True)
        loss = sliced_cost(Z, Y, sampler=st.SphereOrthogonal(), n_projections=d, rng=t)
        grad, = torch.autograd.grad(loss, Z)
        Z = (Z - 0.5 * n * d * grad).detach()
    np.testing.assert_allclose(to_np(Z.var(0).mean()), to_np(Y.var(0).mean()), rtol=0.1)
    sw = lambda A: sliced_wasserstein(A, Y, n_projections=200, rng=99)
    assert sw(Z) < 0.1 * sw(T) and sw(Z) < 0.05 * sw(X)


@needs_cuda
def test_sliced_barycentric_memory_is_chunked():
    if torch.cuda.mem_get_info()[0] < 3e9:
        pytest.skip("other programs use the GPU memory")
    g = torch.Generator().manual_seed(0)
    n, m, d, L = 20000, 15000, 3, 64
    X = torch.randn(n, d, generator=g, dtype=torch.float64).cuda()
    Y = torch.randn(m, d, generator=g, dtype=torch.float64).cuda()

    def peak(f):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        out = f()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base, out

    p_plan, ref = peak(lambda: sliced_plan(X, Y, n_projections=L, rng=0).barycentric(Y))
    p_fused, out = peak(lambda: st.sliced_barycentric(X, Y, n_projections=L, rng=0, chunk_size=4))
    torch.testing.assert_close(out, ref, rtol=1e-8, atol=1e-8)
    assert p_fused < 0.25 * p_plan, (p_fused, p_plan)


@pytest.mark.parametrize("backend", BACKENDS)
def test_samplers_shapes_norms_reproducible(backend):
    like = to_b(np.zeros(1), backend)
    seeds = {"numpy": (5, 6), "torch": (5, 6), "jax": (jax.random.key(5), jax.random.key(6)) if jax else None}[backend]
    th = to_np(SphereIID().sample(50, 7, rng=seeds[0], like=like))
    assert th.shape == (50, 7) and th.dtype == np.float64
    np.testing.assert_allclose(np.linalg.norm(th, axis=1), 1.0, rtol=1e-14)
    np.testing.assert_array_equal(th, to_np(SphereIID().sample(50, 7, rng=seeds[0], like=like)))
    assert not np.array_equal(th, to_np(SphereIID().sample(50, 7, rng=seeds[1], like=like)))
    for k in [1, 2, 3]:
        U = to_np(StiefelIID(k).sample(40, 5, rng=seeds[0], like=like))
        assert U.shape == (40, 5, k)
        np.testing.assert_allclose(np.swapaxes(U, 1, 2) @ U, np.broadcast_to(np.eye(k), (40, k, k)), atol=1e-14)
        np.testing.assert_array_equal(U, to_np(StiefelIID(k).sample(40, 5, rng=seeds[0], like=like)))
    with pytest.raises(ValueError):
        StiefelIID(3).sample(2, 2, rng=seeds[0], like=like)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("sampler", ["sphere", "stiefel"])
def test_sampler_uniformity_smoke(backend, sampler):
    L, d = 40000, 4
    like = to_b(np.zeros(1), backend)
    rng = jax.random.key(1) if backend == "jax" else 1
    if sampler == "sphere":
        cols = [to_np(SphereIID().sample(L, d, rng=rng, like=like))]
    else:
        U = to_np(StiefelIID(2).sample(L, d, rng=rng, like=like))
        cols = [U[..., 0], U[..., 1]]
    for th in cols:
        np.testing.assert_allclose(th.mean(0), 0.0, atol=0.02)
        np.testing.assert_allclose(np.cov(th.T, bias=True), np.eye(d) / d, atol=0.01)


@needs_torch
def test_torch_sampler_dtype_device_and_generator():
    devices = ["cpu"] + (["cuda"] if HAS_CUDA else [])
    for dev in devices:
        like = torch.zeros(1, dtype=torch.float32, device=dev)
        th = SphereIID().sample(10, 3, rng=0, like=like)
        assert th.dtype == torch.float32 and th.device.type == dev
        U = StiefelIID(2).sample(10, 3, rng=torch.Generator(device=dev).manual_seed(0), like=like)
        assert U.dtype == torch.float32 and U.device.type == dev
        assert SphereIID().sample(4, 3, like=like).device.type == dev
    if HAS_CUDA:
        c = SphereIID().sample(10, 3, rng=0, like=torch.zeros(1, dtype=torch.float64, device="cuda"))
        np.testing.assert_allclose(to_np(c), to_np(SphereIID().sample(10, 3, rng=0, like=torch.zeros(1, dtype=torch.float64))),
                                   rtol=1e-15)


@needs_jax
def test_jax_requires_key():
    X = jnp.ones((3, 2))
    with pytest.raises(ValueError, match="PRNG key"):
        sliced_cost(X, X)


def test_sampling_inside_sliced_cost_is_reproducible():
    X, Y, _, _, _ = problem(14)
    r1 = sliced_cost_details(X, Y, n_projections=20, rng=3)
    r2 = sliced_cost_details(X, Y, n_projections=20, rng=3)
    assert r1.theta.shape == (20, 5)
    np.testing.assert_array_equal(r1.theta, r2.theta)
    np.testing.assert_array_equal(r1.value, r2.value)
    np.testing.assert_allclose(r1.value, sliced_cost(X, Y, theta=r1.theta, split_mean="estimated"), rtol=1e-15)
    a, b = (sliced_cost_details(X, Y, n_projections=20, rng=np.random.default_rng(3)).theta for _ in range(2))
    np.testing.assert_array_equal(a, b)


def test_input_validation():
    X, Y, _, _, theta = problem(15)
    with pytest.raises(ValueError, match="theta must have shape"):
        sliced_cost(X, Y, theta=theta[:, :3])
    with pytest.raises(ValueError, match="theta must have shape"):
        sliced_cost(*(Z / np.linalg.norm(Z, axis=-1, keepdims=True) for Z in (X, Y)), theta=theta,
                    projection=SphereToCircle())
    with pytest.raises(ValueError, match="shapes"):
        sliced_cost(X, Y[:, :3], theta=theta)
    with pytest.raises(TypeError):
        sliced_wasserstein(X, Y, theta=theta, cost=2)
    with pytest.raises(ValueError, match="output"):
        sliced_plan(X, Y, theta=theta, output="csr")


def test_details_and_explicit_solver():
    X, Y, a, b, frames = problem(16, sphere=True)
    res = sliced_cost_details(X, Y, a, b, cost=2, theta=frames, projection=SphereToCircle())
    assert isinstance(res, SlicedResult) and res.costs.shape == (len(frames),)
    np.testing.assert_allclose(res.value, res.costs.mean(), rtol=1e-15)
    np.testing.assert_allclose(res.slice_weights, 1.0 / len(frames))
    sw = sliced_wasserstein(X, Y, a, b, p=2, theta=frames, projection=SphereToCircle())
    np.testing.assert_allclose(sw, res.value ** 0.5, rtol=1e-15)
    dss = sliced_cost(X, Y, a, b, theta=frames, projection=SphereToCircle(), solver=CircleSolver(2, method="dss"))
    np.testing.assert_allclose(dss, res.value, rtol=1e-9)
    with pytest.raises(TypeError):
        sliced_cost(X, Y, theta=frames, projection=SphereToCircle(), **{"return_details": True})


@needs_torch
@pytest.mark.parametrize("mode", ["mean", "softmax", "lifted", "circle"])
def test_torch_gradcheck_wrt_X(mode):
    X, Y, a, b, theta = problem(17, n=8, m=6, d=3, L=5, weighted=True, sphere=mode == "circle")
    X, Y, a, b, theta = (torch.as_tensor(z) for z in (X, Y, a, b, theta))
    kw = dict(theta=theta, reduce="softmax" if mode == "softmax" else "mean",
              ground_cost="euclidean" if mode == "lifted" else None,
              projection=SphereToCircle() if mode == "circle" else Linear())
    torch.autograd.gradcheck(lambda x: sliced_cost(x, Y, a, b, **kw), (X.clone().requires_grad_(),))


@needs_torch
@pytest.mark.parametrize("reduce", ["mean", "softmax"])
@pytest.mark.parametrize("circle", [False, True])
def test_theta_gradient_matches_finite_differences(reduce, circle):
    X, Y, a, b, theta = problem(18, n=10, m=7, d=3, L=4, weighted=True, sphere=circle)
    proj = SphereToCircle() if circle else Linear()

    def f(th):
        return sliced_cost(torch.as_tensor(X), torch.as_tensor(Y), torch.as_tensor(a), torch.as_tensor(b),
                           theta=th, reduce=reduce, projection=proj)

    th = torch.as_tensor(theta).requires_grad_()
    g, = torch.autograd.grad(f(th), th)
    assert g.abs().max() > 0
    eps = 1e-6
    fd = np.zeros(theta.shape)
    for idx in np.ndindex(*theta.shape):
        e = np.zeros(theta.shape)
        e[idx] = eps
        fd[idx] = (to_np(f(torch.as_tensor(theta + e))) - to_np(f(torch.as_tensor(theta - e)))) / (2 * eps)
    np.testing.assert_allclose(to_np(g), fd, rtol=1e-5, atol=1e-8)


@needs_torch
@needs_jax
@pytest.mark.parametrize("mode", ["mean", "max", "softmax", "lifted", "circle"])
def test_jax_grad_matches_torch(mode):
    X, Y, a, b, theta = problem(19, weighted=True, sphere=mode == "circle")
    kw = dict(reduce=mode if mode in REDUCES else "mean", ground_cost="euclidean" if mode == "lifted" else None,
              projection=SphereToCircle() if mode == "circle" else Linear())
    Xt, Tt = torch.as_tensor(X).requires_grad_(), torch.as_tensor(theta).requires_grad_()
    out = sliced_cost(Xt, torch.as_tensor(Y), torch.as_tensor(a), torch.as_tensor(b), theta=Tt, **kw)
    gX, gT = torch.autograd.grad(out, (Xt, Tt), allow_unused=True)
    jf = jax.jit(jax.grad(lambda x, t: sliced_cost(x, jnp.asarray(Y), jnp.asarray(a), jnp.asarray(b), theta=t, **kw),
                          argnums=(0, 1)))
    jX, jT = jf(jnp.asarray(X), jnp.asarray(theta))
    np.testing.assert_allclose(np.asarray(jX), to_np(gX), rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(np.asarray(jT), 0.0 if gT is None else to_np(gT), rtol=1e-10, atol=1e-13)


CROSS_CASES = [
    dict(reduce="mean"), dict(reduce="max"), dict(reduce="softmax"), dict(ground_cost="euclidean", cost=3),
    dict(reduce="mean", weighted=False), dict(reduce="mean", weighted=False, equal=True),
    dict(circle=True, cost=2), dict(circle=True, cost=1), dict(circle=True, cost=2, weighted=False, equal=True),
]


@pytest.mark.parametrize("case", range(len(CROSS_CASES)))
def test_cross_backend_values(case):
    c = dict(CROSS_CASES[case])
    weighted, equal, circle = c.pop("weighted", True), c.pop("equal", False), c.pop("circle", False)
    X, Y, a, b, theta = problem(20 + case, n=30, m=30 if equal else 20, weighted=weighted, sphere=circle)
    if circle:
        c["projection"] = SphereToCircle()
    ref = sliced_cost_details(X, Y, a, b, theta=theta, **c)
    targets = [(bk, "cpu") for bk in BACKENDS if bk != "numpy"] + ([("torch", "cuda")] if HAS_CUDA else [])
    for backend, dev in targets:
        B = lambda z: to_b(z, backend, dev)
        out = sliced_cost_details(B(X), B(Y), B(a), B(b), theta=B(theta), **c)
        msg = f"{backend}/{dev} {CROSS_CASES[case]}"
        np.testing.assert_allclose(to_np(out.value), ref.value, rtol=1e-12, err_msg=msg)
        np.testing.assert_allclose(to_np(out.costs), ref.costs, rtol=1e-12, err_msg=msg)
        np.testing.assert_allclose(to_np(out.slice_weights), ref.slice_weights, rtol=1e-12, atol=1e-15, err_msg=msg)
        P = sliced_plan(B(X), B(Y), B(a), B(b), theta=B(theta), output="dense",
                        **{k: v for k, v in c.items() if k != "ground_cost"})
        Pref = sliced_plan(X, Y, a, b, theta=theta, output="dense", **{k: v for k, v in c.items() if k != "ground_cost"})
        np.testing.assert_allclose(to_np(P), Pref, atol=1e-14, err_msg=msg)


@needs_cuda
def test_cuda_outputs_stay_on_device():
    X, Y, a, b, _ = problem(30)
    B = lambda z: to_b(z, "torch", "cuda")
    res = sliced_cost_details(B(X), B(Y), B(a), b, n_projections=8, rng=0)
    assert res.value.device.type == "cuda" and res.theta.device.type == "cuda"
    plan = sliced_plan(B(X), B(Y), B(a), b, n_projections=8, rng=0, reduce="softmax")
    assert plan.w.device.type == "cuda" and plan.to_dense().device.type == "cuda"


@needs_jax
def test_jax_jit_sliced_cost_and_sampling_with_traced_key():
    X, Y, a, b, theta = problem(31)
    J = jnp.asarray
    f = jax.jit(lambda x, y, t: sliced_cost(x, y, J(a), J(b), theta=t, reduce="softmax"))
    np.testing.assert_allclose(f(J(X), J(Y), J(theta)), sliced_cost(X, Y, a, b, theta=theta, reduce="softmax"),
                               rtol=1e-12)
    g = jax.jit(lambda x, y, k: sliced_cost_details(x, y, n_projections=16, rng=k))
    r1 = g(J(X), J(Y), jax.random.key(0))
    r2 = sliced_cost_details(J(X), J(Y), n_projections=16, rng=jax.random.key(0))
    assert isinstance(r1, SlicedResult) and r1.theta.shape == (16, 5)
    np.testing.assert_allclose(r1.theta, r2.theta, rtol=1e-14)
    np.testing.assert_allclose(r1.value, r2.value, rtol=1e-12)


@needs_jax
@pytest.mark.parametrize("output", ["coo", "dense"])
def test_jax_jit_sliced_plan(output):
    X, Y, a, b, theta = problem(32)
    J = jnp.asarray
    f = jax.jit(lambda x, y, t: sliced_plan(x, y, J(a), J(b), theta=t, reduce="softmax", output=output))
    out = f(J(X), J(Y), J(theta))
    ref = sliced_plan(X, Y, a, b, theta=theta, reduce="softmax", output="dense")
    if output == "coo":
        assert isinstance(out, SlicedPlan) and out.i.shape == (len(theta) * (len(X) + len(Y)),)
        out = out.to_dense()
    np.testing.assert_allclose(np.asarray(out), ref, atol=1e-14)


@needs_jax
def test_jax_jit_sliced_plan_with_slices():
    X, Y, a, b, theta = problem(35)
    J = jnp.asarray
    f = jax.jit(lambda x, y, t: sliced_plan(x, y, J(a), J(b), theta=t, reduce="softmax", return_slices=True))
    out = f(J(X), J(Y), J(theta))
    ref = sliced_plan(X, Y, a, b, theta=theta, reduce="softmax", return_slices=True)
    assert out.slices.batch_shape == (len(theta),)
    np.testing.assert_allclose(np.asarray(out.slices[3].to_dense()), ref.slices[3].to_dense(), atol=1e-14)
    np.testing.assert_allclose(np.asarray(out.slice_weights), ref.slice_weights, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(out.theta), theta)


@needs_jax
def test_jax_vmap_over_measure_pairs_and_grad():
    rng = np.random.default_rng(33)
    B, n, m, d = 4, 12, 9, 3
    Xs, Ys = rng.normal(size=(B, n, d)), rng.normal(size=(B, m, d)) + 0.5
    theta = SphereIID().sample(10, d, rng=0, like=Xs)
    J = jnp.asarray
    for kw in [dict(), dict(reduce="max"), dict(ground_cost="euclidean")]:
        f = jax.jit(jax.vmap(lambda x, y: sliced_cost(x, y, theta=J(theta), **kw)))
        out = f(J(Xs), J(Ys))
        ref = [sliced_cost(Xs[k], Ys[k], theta=theta, **kw) for k in range(B)]
        np.testing.assert_allclose(out, ref, rtol=1e-12)
    P = jax.vmap(lambda x, y: sliced_plan(x, y, theta=J(theta), output="dense"))(J(Xs), J(Ys))
    assert P.shape == (B, n, m)
    np.testing.assert_allclose(P.sum(-1), 1.0 / n, atol=1e-12)
    g = jax.grad(lambda x: sliced_wasserstein(x, J(Ys[0]), theta=J(theta)))(J(Xs[0]))
    assert g.shape == (n, d) and np.isfinite(np.asarray(g)).all() and np.abs(np.asarray(g)).max() > 0


@needs_jax
def test_jax_coalesce_under_jit_raises():
    X, Y, _, _, theta = problem(34)
    with pytest.raises(ValueError, match="jax transformations"):
        jax.jit(lambda x: sliced_plan(x, jnp.asarray(Y), theta=jnp.asarray(theta)).coalesce().w)(jnp.asarray(X))
