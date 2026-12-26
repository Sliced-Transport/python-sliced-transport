# SPDX-License-Identifier: MIT
"""Automatic number of projections: slices are added until the estimated Monte Carlo error meets a tolerance."""

import math
import warnings

import numpy as np
import pytest
from _arrays import BACKENDS, jax, jnp, needs_jax, needs_torch, to_b, to_np, torch

import sliced_transport as st


def clouds(seed=0, n=120, d=8):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)), rng.normal(size=(n, d)) * 1.5 + 0.3


def test_assess_formula():
    costs = np.random.default_rng(0).gamma(2.0, size=50)
    auto = st.AutoProjections(rtol=0.1, confidence=0.9)
    z = 1.6448536269514722
    est = auto.assess(costs)
    m, s = costs.mean(), costs.std(ddof=1)
    assert abs(auto.z - z) < 1e-12
    assert est.n_required == math.ceil((z * s / (0.1 * m)) ** 2) and est.n_used == 50
    np.testing.assert_allclose([est.mean, est.std, est.half_width], [m, s, z * s / np.sqrt(50)], rtol=1e-12)
    half = st.AutoProjections(rtol=0.1, confidence=0.9, power=0.5).assess(costs)
    assert half.n_required == math.ceil((z * s / (0.2 * m)) ** 2)
    np.testing.assert_allclose(half.half_width, 0.5 * m ** -0.5 * est.half_width, rtol=1e-12)
    assert st.AutoProjections(rtol=0, atol=0.2).assess(costs).n_required == math.ceil((1.959963984540054 * s / 0.2) ** 2)
    both = st.AutoProjections(rtol=0.1, confidence=0.9).assess(np.stack([costs, 3 * costs + 5, np.ones(50)]))
    assert both.n_required == est.n_required
    zero = auto.assess(np.zeros(10))
    assert zero.converged and zero.n_required == 2 and zero.value == 0
    centred = auto.assess(costs - costs.mean())
    assert centred.n_required == math.inf or centred.n_required > 1e20
    for bad in (dict(rtol=0), dict(rtol=-1), dict(confidence=1.0), dict(n_min=1), dict(n_min=50, n_max=10),
                dict(power=0)):
        with pytest.raises(ValueError):
            st.AutoProjections(**bad)
    with pytest.raises(ValueError):
        st.sliced_cost(np.zeros((3, 2)), np.zeros((3, 2)), n_projections="automatic")


def test_tolerance_sets_the_number_and_the_error():
    X, Y = clouds()
    ref = st.sliced_wasserstein(X, Y, n_projections=100_000, rng=123, chunk_size=10_000)
    sizes = []
    for rtol in (0.1, 0.03, 0.01):
        res = st.sliced_cost_details(X, Y, n_projections=st.AutoProjections(rtol=rtol, power=0.5), rng=0)
        L = res.costs.shape[-1]
        sizes.append(L)
        assert res.theta.shape == (L, 8) and res.slice_weights.shape == (L,)
        np.testing.assert_allclose(res.value, res.costs.mean(), rtol=1e-13)
        np.testing.assert_allclose(res.value, st.sliced_cost(X, Y, theta=res.theta, split_mean="estimated"), rtol=1e-12)
        assert abs(np.sqrt(res.value) - ref) <= 2 * rtol * ref
        assert st.AutoProjections(rtol=rtol, power=0.5).assess(res.costs).converged
    assert sizes[0] < sizes[1] < sizes[2]
    assert 4 < sizes[2] / sizes[1] < 16
    r = st.sliced_cost_details(X, Y, n_projections=st.AutoProjections(power=0.5), rng=0)
    np.testing.assert_allclose(st.sliced_wasserstein(X, Y, n_projections="auto", rng=0), np.sqrt(r.value), rtol=1e-13)
    assert st.sliced_cost_details(X, Y, n_projections="auto", rng=0).costs.shape[-1] > r.costs.shape[-1]


def test_coverage():
    X, Y = clouds(1)
    ref = st.sliced_cost(X, Y, n_projections=200_000, rng=7, chunk_size=10_000)
    auto = st.AutoProjections(rtol=0.05, confidence=0.9)
    hits = [abs(st.sliced_cost(X, Y, n_projections=auto, rng=s) - ref) <= 0.05 * ref for s in range(200)]
    assert 0.83 <= np.mean(hits) <= 0.97


def test_estimate_n_projections():
    X, Y = clouds(2)
    est = st.estimate_n_projections(X, Y, rtol=0.005, p=2, rng=0, n_pilot=200)
    assert isinstance(est, st.ProjectionEstimate) and est.n_used == 200 and not est.converged
    costs = st.sliced_cost_details(X, Y, n_projections=200, rng=0).costs
    want = st.AutoProjections(rtol=0.005, power=0.5).assess(costs)
    assert est.n_projections == want.n_required == est.n_required
    used = st.sliced_cost_details(X, Y, n_projections=st.AutoProjections(rtol=0.005, power=0.5), rng=1).costs.shape[-1]
    assert 0.6 < used / est.n_projections < 1.6
    assert st.estimate_n_projections(X, Y, rtol=1e-4, rng=0, n_max=500).n_projections == 500
    assert st.estimate_n_projections(X, Y, rtol=0.9, rng=0).converged
    orl = st.estimate_n_projections(X, Y, cost=st.Orlicz(), rng=0)
    assert orl.n_projections >= 2 and orl.value > 0
    lifted = st.estimate_n_projections(X, Y, ground_cost="euclidean", rng=0)
    assert lifted.mean > est.mean


def test_seeds_generators_and_equal_measures():
    X, Y = clouds(3)
    a1 = st.sliced_cost_details(X, Y, n_projections="auto", rng=5)
    a2 = st.sliced_cost_details(X, Y, n_projections="auto", rng=5)
    np.testing.assert_array_equal(a1.theta, a2.theta)
    assert len(np.unique(a1.theta.round(12), axis=0)) == len(a1.theta)
    np.testing.assert_array_equal(a1.theta[:32], st.SphereIID().sample(32, 8, rng=5, like=X))
    gen = np.random.default_rng(0)
    b1, b2 = (st.sliced_cost(X, Y, n_projections="auto", rng=gen) for _ in range(2))
    assert b1 != b2
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert st.sliced_cost(X, X.copy(), n_projections="auto", rng=0) == 0
    with pytest.warns(UserWarning, match="n_max=64"):
        res = st.sliced_cost_details(X, Y, n_projections=st.AutoProjections(rtol=1e-4, n_max=64), rng=0)
    assert res.costs.shape[-1] == 64
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        st.sliced_cost(X, Y, n_projections=st.AutoProjections(rtol=1e-4, n_max=64, warn=False), rng=0)


def test_batches_chunks_and_other_metrics():
    X, Y = clouds(4)
    Xb = np.stack([X, X * 3.0])
    res = st.sliced_cost_details(Xb, Y, n_projections="auto", rng=0)
    L = res.costs.shape[-1]
    assert res.costs.shape == (2, L) and res.value.shape == (2,)
    singles = [st.sliced_cost_details(x, Y, n_projections="auto", rng=0).costs.shape[-1] for x in Xb]
    assert L >= max(singles) - 32 and L >= min(singles)
    chunked = st.sliced_cost_details(X, Y, n_projections="auto", rng=0, chunk_size=7)
    plain = st.sliced_cost_details(X, Y, n_projections="auto", rng=0)
    np.testing.assert_allclose(chunked.costs, plain.costs, rtol=1e-12)
    assert st.sliced_orlicz_wasserstein(X, Y, n_projections="auto", rng=0) > 0
    S = X / np.linalg.norm(X, axis=1, keepdims=True)
    T = Y / np.linalg.norm(Y, axis=1, keepdims=True)
    sph = st.sliced_cost_details(S, T, projection=st.SphereToCircle(), n_projections="auto", rng=0)
    assert sph.costs.shape[-1] >= 32 and sph.value > 0
    assert st.sliced_cost_details(X, Y, theta=plain.theta[:5], n_projections="auto").costs.shape == (5,)


def test_errors():
    X, Y = clouds(n=20)
    with pytest.raises(ValueError, match="reduce='mean'"):
        st.sliced_cost(X, Y, n_projections="auto", reduce="max")
    with pytest.raises(ValueError, match="independent"):
        st.sliced_cost(X, Y, n_projections="auto", sampler=st.GaussianQMC())
    with pytest.raises(ValueError, match="independent"):
        st.estimate_n_projections(X, Y, sampler=st.SpiralQMC())
    with pytest.raises(TypeError, match="estimate_n_projections"):
        st.sliced_plan(X, Y, n_projections="auto")

    class MySampler(st.SphereIID):
        iid = True

    assert st.sliced_cost(X, Y, n_projections="auto", sampler=MySampler(), rng=0) > 0


@pytest.mark.parametrize("backend", [b for b in BACKENDS if b != "numpy"])
def test_backends(backend):
    X, Y = clouds(5)
    ref = st.sliced_wasserstein(X, Y, n_projections=50_000, rng=3)
    rng = jax.random.key(0) if backend == "jax" else 0
    res = st.sliced_cost_details(to_b(X, backend), to_b(Y, backend), n_projections=st.AutoProjections(rtol=0.02, power=0.5),
                                 rng=rng)
    assert type(res.theta).__module__.split(".")[0] in (backend, "jaxlib")
    assert res.theta.shape[0] == res.costs.shape[-1] > 32
    assert len(np.unique(to_np(res.theta).round(12), axis=0)) == res.theta.shape[0]
    assert abs(float(to_np(res.value)) ** 0.5 - ref) <= 0.04 * ref
    est = st.estimate_n_projections(to_b(X, backend), to_b(Y, backend), p=2, rtol=0.02, rng=rng)
    assert 0.4 < est.n_projections / res.theta.shape[0] < 2.5


@needs_torch
def test_torch_gradient_and_generator():
    X, Y = clouds(6)
    Xt = torch.tensor(X, requires_grad=True)
    gen = torch.Generator().manual_seed(0)
    res = st.sliced_cost_details(Xt, torch.tensor(Y), n_projections="auto", rng=gen)
    (g,) = torch.autograd.grad(res.value, Xt)
    Xr = torch.tensor(X, requires_grad=True)
    (want,) = torch.autograd.grad(st.sliced_cost(Xr, torch.tensor(Y), theta=res.theta, split_mean="estimated"), Xr)
    np.testing.assert_allclose(g.numpy(), want.numpy(), rtol=1e-10, atol=1e-14)
    assert not res.theta.requires_grad


@needs_jax
def test_jax_needs_a_key_and_concrete_arrays():
    X, Y = (jnp.asarray(z) for z in clouds(n=20))
    with pytest.raises(ValueError, match="PRNG key"):
        st.sliced_cost(X, Y, n_projections="auto")
    with pytest.raises(ValueError, match="concrete"):
        jax.jit(lambda X: st.sliced_cost(X, Y, n_projections="auto", rng=0))(X)
    L = st.estimate_n_projections(X, Y, rng=jax.random.key(0)).n_projections
    f = jax.jit(lambda X, key: st.sliced_cost(X, Y, n_projections=L, rng=key))
    assert np.isfinite(float(f(X, jax.random.key(1))))


@pytest.mark.parametrize("name", ["circular", "mahalanobis", "sphere", "poincare", "lifted", "orlicz", "images"])
def test_auto_with_any_projection(name):
    """The automatic number of slices reaches the asked error for averages other than linear SW."""
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(60, 3)), rng.normal(size=(50, 3)) + 0.7
    unit = lambda Z: Z / np.linalg.norm(Z, axis=1, keepdims=True)
    P = st.projections
    kw = {}
    if name == "circular":
        kw = {"projection": P.Circular(1.0)}
    elif name == "mahalanobis":
        kw = {"projection": P.Mahalanobis(np.diag([1.0, 2.0, 3.0]))}
    elif name == "sphere":
        X, Y, kw = unit(X), unit(Y), {"projection": st.SphereToCircle()}
    elif name == "poincare":
        X, Y, kw = 0.4 * unit(X), 0.6 * unit(Y), {"projection": P.Poincare()}
    elif name == "lifted":
        kw = {"ground_cost": "euclidean"}
    elif name == "orlicz":
        kw = {"cost": st.Orlicz(st.costs.HuberN(1.0))}
    else:
        X, Y, kw = rng.normal(size=(40, 1, 6, 6)), rng.normal(size=(30, 1, 6, 6)) * 2, {"projection": P.Convolution()}
    exact = st.sliced_cost(X, Y, n_projections=20000, rng=99, chunk_size=2000, **kw)
    auto = st.AutoProjections(rtol=0.05)
    res = [st.sliced_cost_details(X, Y, n_projections=auto, rng=s, **kw) for s in range(12)]
    errors = np.array([abs(r.value / exact - 1) for r in res])
    assert (errors < 0.05).sum() >= 9 and errors.max() < 0.15


def test_suggested_number_has_a_minimum():
    X, Y = np.random.default_rng(0).normal(size=(2, 200, 3))
    est = st.estimate_n_projections(X, Y + 5, p=2, rtol=0.05, rng=0)
    assert est.n_required < 32 and est.n_projections == 32


@pytest.mark.parametrize("d", [2, 7, 8])
def test_orthogonal_directions_come_in_whole_blocks(d):
    X, Y = clouds(7, d=d)
    auto = st.AutoProjections(rtol=0.01)
    res = st.sliced_cost_details(X, Y, n_projections=auto, sampler=st.SphereOrthogonal(), rng=0)
    L = len(res.theta)
    assert L % d == 0 and L >= max(10 * d, auto.n_min) and res.costs.shape == (L,)
    blocks = res.theta.reshape(-1, d, d)
    np.testing.assert_allclose(blocks @ blocks.swapaxes(1, 2), np.broadcast_to(np.eye(d), blocks.shape), atol=1e-12)
    np.testing.assert_allclose(res.value, res.costs.mean(), rtol=1e-12)
    np.testing.assert_allclose(res.value, st.sliced_cost(X, Y, theta=res.theta, split_mean="estimated"), rtol=1e-12)
    assert auto.assess(res.costs.reshape(-1, d).mean(-1)).converged


def test_orthogonal_coverage():
    X, Y = clouds(1, n=60, d=4)
    Y[:, 0] *= 4
    kw = dict(sampler=st.SphereOrthogonal(), split_mean=False)
    ref = st.sliced_cost(X, Y, n_projections=100_000, rng=7, chunk_size=10_000, **kw)
    auto = st.AutoProjections(rtol=0.03, confidence=0.9)
    hits = []
    for seed in range(200):
        costs = st.sliced_cost_details(X, Y, n_projections=auto, rng=seed, **kw).costs
        est = auto.assess(costs.reshape(-1, 4).mean(-1))
        hits.append(abs(est.value - ref) <= est.half_width)
    assert 0.82 <= np.mean(hits) <= 0.97


def test_orthogonal_blocks_must_fit_in_n_max():
    X, Y = clouds(n=20)
    with pytest.raises(ValueError, match="10 blocks of 8 .*n_max=79"):
        st.sliced_cost(X, Y, n_projections=st.AutoProjections(n_max=79), sampler=st.SphereOrthogonal(), rng=0)
    auto = st.AutoProjections(rtol=1e-6, n_max=87, warn=False)
    res = st.sliced_cost_details(X, Y, n_projections=auto, sampler=st.SphereOrthogonal(), rng=0)
    assert len(res.theta) == 80


def test_estimate_returns_whole_orthogonal_blocks():
    X, Y = clouds(2, d=7)
    kw = dict(sampler=st.SphereOrthogonal(), rng=0)
    est = st.estimate_n_projections(X, Y, rtol=0.003, **kw)
    assert est.n_used == 70 and est.n_projections % 7 == 0 and est.n_projections >= est.n_required > 70
    assert st.estimate_n_projections(X, Y, rtol=1e-5, n_max=500, **kw).n_projections == 497
    assert st.estimate_n_projections(X, Y, rtol=0.9, **kw).n_projections == 35


def test_estimate_respects_n_max_with_orthogonal_blocks():
    X = np.random.default_rng(0).normal(size=(3, 50))
    with pytest.raises(ValueError, match="n_max"):
        st.estimate_n_projections(X, X + 1, sampler=st.SphereOrthogonal(), n_max=30)


@pytest.mark.parametrize("name", ["partial", "unbalanced", "trimmed", "sphere", "linear sphere", "images", "orlicz", "lifted"])
def test_auto_works_for_every_kind_of_average(name):
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(40, 3)), rng.normal(size=(40, 3)) + 1
    S, T = (Z / np.linalg.norm(Z, axis=1, keepdims=True) for Z in (X, Y))
    images = rng.normal(size=(2, 10, 1, 8, 8))
    call = {
        "partial": lambda **k: st.sliced_partial_ot(X, Y, n_matched=30, **k),
        "unbalanced": lambda **k: st.sliced_unbalanced_ot(X, Y, reg_m=1.0, **k),
        "trimmed": lambda **k: st.sliced_wasserstein(X, Y, quantile=st.TrimmedQuantile(0.05), **k),
        "sphere": lambda **k: st.spherical_sliced_wasserstein(S, T, **k),
        "linear sphere": lambda **k: st.linear_spherical_sliced_ot(S, T, **k),
        "images": lambda **k: st.convolution_sliced_wasserstein(images[0], images[1] + 0.5, **k),
        "orlicz": lambda **k: st.sliced_orlicz_wasserstein(X, Y, **k),
        "lifted": lambda **k: st.expected_sliced_transport(X, Y, **k),
    }[name]
    chosen = call(n_projections=st.AutoProjections(rtol=0.1, n_max=2000), rng=0)
    assert abs(chosen - call(n_projections=1000, rng=1)) < 0.25 * chosen
