# SPDX-License-Identifier: MIT
"""Public API consistency: names, return types, pytrees, frames in Linear."""

import dataclasses
import inspect
import typing

import numpy as np
import pytest
from _arrays import BACKENDS, jax, jnp, needs_jax, needs_torch, to_b, to_np, torch

import sliced_transport as st
from sliced_transport import Linear, SlicedResult, SphereIID, SphereToCircle, StiefelIID


def clouds(seed=0, n=15, m=11, d=4):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)), rng.normal(size=(m, d)) + 0.4


def test_topology_on_projections_and_solvers():
    assert Linear().topology == st.LineSolver().topology == "line"
    assert SphereToCircle().topology == st.CircleSolver().topology == "circle"
    assert not hasattr(Linear(), "target")
    assert isinstance(Linear(), st.Projection) and isinstance(SphereToCircle(), st.Projection)


def test_details_function_and_fields():
    X, Y = clouds()
    theta = SphereIID().sample(9, 4, rng=0, like=X)
    for reduce in ["mean", "max", "min", "softmax", "softmin"]:
        res = st.sliced_cost_details(X, Y, theta=theta, reduce=reduce)
        assert isinstance(res, SlicedResult)
        assert [f for f in res.__dataclass_fields__] == ["value", "costs", "theta", "slice_weights"]
        np.testing.assert_array_equal(res.value, st.sliced_cost(X, Y, theta=theta, reduce=reduce))
        np.testing.assert_allclose(res.value, (res.slice_weights * res.costs).sum(), rtol=1e-14)
        assert res.theta is theta or np.array_equal(res.theta, theta)
    with pytest.raises(TypeError):
        st.sliced_cost(X, Y, theta=theta, return_details=True)
    with pytest.raises(TypeError):
        st.sliced_wasserstein(X, Y, theta=theta, return_details=True)


@pytest.mark.parametrize("backend", BACKENDS)
def test_linear_accepts_stiefel_frames(backend):
    X, Y = clouds(1)
    k = 3
    frames = StiefelIID(k).sample(6, 4, rng=0, like=X)
    dirs = np.concatenate([frames[l].T for l in range(6)])
    np.testing.assert_array_equal(Linear.directions(frames), dirs)
    B = lambda z: to_b(z, backend)
    U = to_np(Linear()(B(X), B(frames)))
    assert U.shape == (6 * k, len(X))
    np.testing.assert_allclose(U, dirs @ X.T, rtol=1e-13, atol=1e-14)
    res = st.sliced_cost_details(B(X), B(Y), theta=B(frames))
    ref = st.sliced_cost_details(X, Y, theta=dirs)
    assert to_np(res.costs).shape == (6 * k,) and to_np(res.theta).shape == (6, 4, k)
    np.testing.assert_allclose(to_np(res.costs), ref.costs, rtol=1e-12)
    np.testing.assert_allclose(to_np(res.value), ref.value, rtol=1e-12)
    with pytest.raises(ValueError, match="theta must have shape"):
        Linear()(X, frames[:, :3])


@needs_torch
def test_linear_frames_gradient():
    X, Y = clouds(2)
    frames = torch.as_tensor(StiefelIID(2).sample(5, 4, rng=0, like=X)).requires_grad_()
    st.sliced_cost(torch.as_tensor(X), torch.as_tensor(Y), theta=frames).backward()
    assert frames.grad.shape == (5, 4, 2) and frames.grad.abs().max() > 0


@needs_torch
def test_sliced_result_is_a_torch_pytree():
    from torch.utils import _pytree

    rng = np.random.default_rng(3)
    Xs, Ys = torch.as_tensor(rng.normal(size=(4, 10, 3))), torch.as_tensor(rng.normal(size=(4, 8, 3)))
    theta = SphereIID().sample(5, 3, rng=0, like=Xs[0])
    out = torch.func.vmap(lambda x, y: st.sliced_cost_details(x, y, theta=theta, reduce="softmax"))(Xs, Ys)
    assert isinstance(out, SlicedResult)
    assert out.value.shape == (4,) and out.costs.shape == (4, 5) and out.slice_weights.shape == (4, 5)
    for k in range(4):
        ref = st.sliced_cost_details(Xs[k], Ys[k], theta=theta, reduce="softmax")
        np.testing.assert_allclose(to_np(out.value[k]), to_np(ref.value), rtol=1e-13)
        np.testing.assert_allclose(to_np(out.slice_weights[k]), to_np(ref.slice_weights), rtol=1e-13)
    leaves, spec = _pytree.tree_flatten(ref)
    back = _pytree.tree_unflatten(leaves, spec)
    assert len(leaves) == 4 and isinstance(back, SlicedResult)
    assert all(getattr(back, f.name) is getattr(ref, f.name) for f in dataclasses.fields(ref))


@needs_jax
def test_sliced_result_is_a_jax_pytree():
    rng = np.random.default_rng(4)
    Xs, Ys = jnp.asarray(rng.normal(size=(3, 10, 3))), jnp.asarray(rng.normal(size=(3, 8, 3)))
    theta = jnp.asarray(SphereIID().sample(5, 3, rng=0, like=np.zeros(1)))
    out = jax.jit(jax.vmap(lambda x, y: st.sliced_cost_details(x, y, theta=theta, reduce="max")))(Xs, Ys)
    assert isinstance(out, SlicedResult) and out.slice_weights.shape == (3, 5)
    np.testing.assert_allclose(out.slice_weights.sum(-1), 1.0)
    assert len(jax.tree_util.tree_leaves(out)) == 4


@pytest.mark.parametrize("backend", BACKENDS)
def test_fresh_projections_each_step(backend):
    """The documented recipes: int seed -> same theta; one generator / split keys -> fresh theta."""
    X, Y = clouds(5)
    B = lambda z: to_b(z, backend)

    def theta(rng):
        return to_np(st.sliced_cost_details(B(X), B(Y), n_projections=8, rng=rng).theta)

    if backend == "jax":
        np.testing.assert_array_equal(theta(jax.random.key(3)), theta(jax.random.key(3)))
        key, thetas = jax.random.key(0), []
        for _ in range(3):
            key, sub = jax.random.split(key)
            thetas.append(theta(sub))
        f = jax.jit(lambda k: st.sliced_cost_details(B(X), B(Y), n_projections=8, rng=k).theta)
        np.testing.assert_allclose(np.asarray(f(sub)), thetas[-1], rtol=1e-14, atol=1e-15)
    else:
        np.testing.assert_array_equal(theta(3), theta(3))
        gen = np.random.default_rng(0) if backend == "numpy" else torch.Generator().manual_seed(0)
        thetas = [theta(gen) for _ in range(3)]
        gen2 = np.random.default_rng(0) if backend == "numpy" else torch.Generator().manual_seed(0)
        np.testing.assert_array_equal(thetas[0], theta(gen2))
    assert not np.array_equal(thetas[0], thetas[1]) and not np.array_equal(thetas[1], thetas[2])


def test_every_public_function_states_what_it_returns():
    functions = [getattr(st, name) for name in st.__all__ if inspect.isfunction(getattr(st, name))]
    assert not [f.__name__ for f in functions if "return" not in typing.get_type_hints(f)]
    plans = [f.__name__ for f in functions if "SlicedPlan" in str(f.__annotations__["return"])]
    assert {"lifted_sliced_ot", "lifted_partial_ot"} <= set(plans)


def test_return_types_are_usable():
    """With "Array | tuple[...]", type checkers refuse valid code such as ``st.min_swgg(x, y).backward()``."""
    for name in st.__all__:
        if inspect.isfunction(getattr(st, name)):
            kinds = str(inspect.signature(getattr(st, name)).return_annotation).split(" | ")
            assert "Array" not in kinds or len(kinds) == 1, name
    for result in (st.SlicedPlan, st.Solve1DResult):
        assert "| None" not in " ".join(str(f.type) for f in dataclasses.fields(result))
