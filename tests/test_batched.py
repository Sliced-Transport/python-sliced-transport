# SPDX-License-Identifier: MIT
"""Batched sliced costs: X (..., n, d), Y (..., m, d), weights batched or shared, one theta.

Batched results are compared with a Python loop over the batch (bit for bit
on numpy, to rounding of the projection matmul on torch / jax) and with
torch.func.vmap / jax.vmap (bit for bit on jax), for values, details, gradients and
sliced_cost_from_projections.
"""

import numpy as np
import pytest
from _arrays import BACKENDS, HAS_CUDA, jax, jnp, needs_jax, needs_torch, to_b, to_np, torch

import sliced_transport as st
from sliced_transport import CircleSolver, SphereIID, SphereToCircle, StiefelIID

RTOL = {"numpy": 0.0, "torch": 1e-13, "jax": 1e-13}


def _normalize(w):
    return w / w.sum(-1, keepdims=True)


def batch_problem(seed, xb=(3,), yb=(3,), n=12, m=9, d=4, L=7, weights="none", sphere=False, equal=False):
    rng = np.random.default_rng(seed)
    m = n if equal else m
    X = rng.normal(size=xb + (n, d))
    Y = rng.normal(size=yb + (m, d)) * 0.8 + 0.3
    if sphere:
        X /= np.linalg.norm(X, axis=-1, keepdims=True)
        Y /= np.linalg.norm(Y, axis=-1, keepdims=True)
    a = b = None
    batch = np.broadcast_shapes(xb, yb) if weights != "none" else None
    if weights == "batched":
        a, b = _normalize(rng.random(batch + (n,)) + 0.1), _normalize(rng.random(batch + (m,)) + 0.1)
    elif weights == "shared_a":
        a, b = _normalize(rng.random(n) + 0.1), _normalize(rng.random(batch + (m,)) + 0.1)
    theta = (StiefelIID(2) if sphere else SphereIID()).sample(L, d, rng=seed, like=X)
    return X, Y, a, b, theta


def loop_reference(fn, X, Y, a, b, **kw):
    """fn applied to each item of the broadcast batch, stacked to batch + out shape (numpy)."""
    batch = np.broadcast_shapes(X.shape[:-2], Y.shape[:-2], *[w.shape[:-1] for w in (a, b) if w is not None])
    out = []
    for idx in np.ndindex(*batch):
        def item(z, core):
            if z is None:
                return None
            z = np.broadcast_to(z, batch + z.shape[-core:]) if z.ndim > core else z
            return np.array(z[idx]) if z.ndim > core else z
        out.append(fn(item(X, 2), item(Y, 2), item(a, 1), item(b, 1), **kw))
    return out, batch


CASES = [
    dict(), dict(reduce="max"), dict(reduce="softmax"), dict(reduce="min"), dict(ground_cost="euclidean"),
    dict(ground_cost=lambda x, y: abs(x - y).sum(-1)), dict(cost=3), dict(sphere=True), dict(sphere=True, cost=1),
    dict(sphere=True, ground_cost="sphere_geodesic"), dict(equal=True), dict(sphere=True, equal=True),
]
WEIGHTS = ["none", "batched", "shared_a"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case, weights", [(c, w) for c in range(len(CASES)) for w in WEIGHTS
                                           if w == "none" or not CASES[c].get("equal")])
def test_batched_equals_loop(backend, case, weights):
    kw = dict(CASES[case])
    sphere, equal = kw.pop("sphere", False), kw.pop("equal", False)
    X, Y, a, b, theta = batch_problem(case, weights=weights, sphere=sphere, equal=equal)
    if sphere:
        kw["projection"] = SphereToCircle()
    B = lambda z: to_b(z, backend)
    res = st.sliced_cost_details(B(X), B(Y), B(a), B(b), theta=B(theta), **kw)
    refs, batch = loop_reference(
        lambda x, y, aa, bb: st.sliced_cost_details(B(x), B(y), B(aa), B(bb), theta=B(theta), **kw), X, Y, a, b)
    assert to_np(res.value).shape == batch and to_np(res.costs).shape == batch + (len(theta),)
    assert to_np(res.theta).shape == theta.shape
    for field in ["value", "costs", "slice_weights"]:
        ref = np.stack([to_np(getattr(r, field)) for r in refs]).reshape(to_np(getattr(res, field)).shape)
        np.testing.assert_allclose(to_np(getattr(res, field)), ref, rtol=RTOL[backend], atol=0, err_msg=field)
    np.testing.assert_array_equal(to_np(st.sliced_cost(B(X), B(Y), B(a), B(b), theta=B(theta), **kw)),
                                  to_np(res.value))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("shapes", [((2, 1), (3,)), ((), (4,)), ((4,), ()), ((2, 3), (2, 3))])
def test_broadcast_batch_axes(backend, shapes):
    xb, yb = shapes
    X, Y, a, b, theta = batch_problem(5, xb=xb, yb=yb, weights="none")
    B = lambda z: to_b(z, backend)
    out = to_np(st.sliced_wasserstein(B(X), B(Y), p=2, theta=B(theta)))
    refs, batch = loop_reference(lambda x, y, aa, bb: to_np(st.sliced_wasserstein(B(x), B(y), p=2, theta=B(theta))),
                                 X, Y, a, b)
    assert out.shape == batch
    np.testing.assert_allclose(out, np.reshape(refs, batch), rtol=RTOL[backend], atol=0)


def test_batched_weights_with_unbatched_points():
    """X (n, d) and Y (m, d) shared, weights (B, n): a batch of reweightings."""
    rng = np.random.default_rng(6)
    X, Y = rng.normal(size=(10, 3)), rng.normal(size=(8, 3))
    a = _normalize(rng.random((5, 10)) + 0.1)
    theta = SphereIID().sample(6, 3, rng=0, like=X)
    out = st.sliced_cost(X, Y, a, theta=theta, ground_cost="euclidean")
    np.testing.assert_array_equal(out, [st.sliced_cost(X, Y, a[k], theta=theta, ground_cost="euclidean") for k in range(5)])


def test_one_theta_for_the_whole_batch():
    X, Y, _, _, _ = batch_problem(7, xb=(4,), yb=(4,))
    res = st.sliced_cost_details(X, Y, n_projections=11, rng=3, split_mean=False)
    assert res.theta.shape == (11, X.shape[-1])
    np.testing.assert_array_equal(res.theta, SphereIID().sample(11, X.shape[-1], rng=3, like=X))
    np.testing.assert_array_equal(res.value, [st.sliced_cost(X[k], Y[k], theta=res.theta) for k in range(4)])


def test_batch_validation():
    X, Y, a, b, theta = batch_problem(8, xb=(3,), yb=(2,))
    with pytest.raises(ValueError, match="do not broadcast"):
        st.sliced_cost(X, Y, theta=theta)
    with pytest.raises(ValueError, match="do not broadcast"):
        st.sliced_cost(X[:2], Y, np.full((3, X.shape[-2]), 1 / X.shape[-2]), theta=theta)
    with pytest.raises(ValueError, match="shapes"):
        st.sliced_cost(X, Y[..., :2], theta=theta)
    with pytest.raises(ValueError, match="weights"):
        st.sliced_cost(X[:2], Y, np.ones(5), theta=theta)
    with pytest.raises(ValueError, match="shapes"):
        st.sliced_cost(X[0, 0], Y[0], theta=theta)
    with pytest.raises(ValueError, match=r"\(n, d\)"):
        st.sliced_plan(X[:2], Y, theta=theta)


@needs_torch
@pytest.mark.parametrize("kw", [dict(), dict(reduce="softmax"), dict(ground_cost="euclidean"), dict(sphere=True)])
def test_torch_batched_equals_vmap_and_gradients(kw):
    kw = dict(kw)
    sphere = kw.pop("sphere", False)
    if sphere:
        kw["projection"] = SphereToCircle()
    X, Y, a, b, theta = batch_problem(9, weights="batched", sphere=sphere)
    devices = ["cpu"] + (["cuda"] if HAS_CUDA else [])
    for dev in devices:
        T = lambda z: to_b(z, "torch", dev)
        Xt, Th = T(X).requires_grad_(), T(theta).requires_grad_()
        out = st.sliced_cost(Xt, T(Y), T(a), T(b), theta=Th, **kw)
        vm = torch.func.vmap(lambda x, y, aa, bb: st.sliced_cost(x, y, aa, bb, theta=T(theta), **kw))(
            T(X), T(Y), T(a), T(b))
        np.testing.assert_allclose(to_np(out), to_np(vm), rtol=1e-13, atol=0, err_msg=dev)
        gX, gT = torch.autograd.grad(out.sum(), (Xt, Th), allow_unused=True)
        Xl = T(X).requires_grad_()
        Tl = T(theta).requires_grad_()
        loop = sum(st.sliced_cost(Xl[k], T(Y[k]), T(a[k]), T(b[k]), theta=Tl, **kw) for k in range(len(X)))
        gXl, gTl = torch.autograd.grad(loop, (Xl, Tl), allow_unused=True)
        np.testing.assert_allclose(to_np(gX), to_np(gXl), rtol=1e-12, atol=1e-15)
        if gTl is not None:
            np.testing.assert_allclose(to_np(gT), to_np(gTl), rtol=1e-12, atol=1e-15)


@needs_jax
@pytest.mark.parametrize("kw", [dict(), dict(reduce="max"), dict(ground_cost="euclidean"), dict(sphere=True)])
def test_jax_batched_equals_vmap_jit_and_grad(kw):
    kw = dict(kw)
    sphere = kw.pop("sphere", False)
    if sphere:
        kw["projection"] = SphereToCircle()
    X, Y, a, b, theta = batch_problem(10, weights="batched", sphere=sphere)
    J = jnp.asarray
    out = st.sliced_cost(J(X), J(Y), J(a), J(b), theta=J(theta), **kw)
    vm = jax.vmap(lambda x, y, aa, bb: st.sliced_cost(x, y, aa, bb, theta=J(theta), **kw))(J(X), J(Y), J(a), J(b))
    np.testing.assert_array_equal(out, vm)
    jf = jax.jit(lambda x, t: st.sliced_cost(x, J(Y), J(a), J(b), theta=t, **kw))
    np.testing.assert_allclose(jf(J(X), J(theta)), out, rtol=1e-13)
    g = jax.grad(lambda x: st.sliced_cost(x, J(Y), J(a), J(b), theta=J(theta), **kw).sum())(J(X))
    gl = np.stack([jax.grad(lambda x: st.sliced_cost(x, J(Y[k]), J(a[k]), J(b[k]), theta=J(theta), **kw))(J(X[k]))
                   for k in range(len(X))])
    np.testing.assert_allclose(g, gl, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("reduce", ["mean", "max", "softmax"])
@pytest.mark.parametrize("weights", WEIGHTS)
def test_from_projections_equals_sliced_cost(backend, reduce, weights):
    X, Y, a, b, theta = batch_problem(11, weights=weights)
    B = lambda z: to_b(z, backend)
    U, V = st.Linear()(B(X), B(theta)), st.Linear()(B(Y), B(theta))
    out = st.sliced_cost_from_projections(U, V, B(a), B(b), cost=3, reduce=reduce)
    ref = st.sliced_cost(B(X), B(Y), B(a), B(b), theta=B(theta), cost=3, reduce=reduce)
    np.testing.assert_array_equal(to_np(out), to_np(ref))


def test_from_projections_circle_and_permutation_test():
    X, Y, _, _, frames = batch_problem(12, xb=(), yb=(), sphere=True)
    U, V = SphereToCircle()(X, frames), SphereToCircle()(Y, frames)
    np.testing.assert_array_equal(
        st.sliced_cost_from_projections(U, V, cost=1, solver=CircleSolver(1)),
        st.sliced_cost(X, Y, theta=frames, cost=1, projection=SphereToCircle()))
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(20, 3)), rng.normal(size=(15, 3))
    n = len(X)
    Z = np.concatenate([X, Y])
    theta = SphereIID().sample(30, 3, rng=0, like=Z)
    P = st.Linear()(Z, theta)
    perms = np.stack([rng.permutation(len(Z)) for _ in range(6)])
    Pp = np.moveaxis(P[:, perms], 1, 0)
    null = st.sliced_cost_from_projections(Pp[..., :n], Pp[..., n:])
    ref = [st.sliced_cost(Z[p[:n]], Z[p[n:]], theta=theta) for p in perms]
    np.testing.assert_allclose(null, ref, rtol=1e-14)
    with pytest.raises(ValueError, match="U and V"):
        st.sliced_cost_from_projections(P[0], P[0])
