# SPDX-License-Identifier: MIT
"""The extension guide (docs/user_guide/extending.md) runs, and its objects work on every backend.

The ```python blocks of the guide are executed in order (on numpy); the
custom reducer, projection, sampler and lifted cost are then checked on
torch and jax against explicit numpy formulas, with gradients, jit, batches
and chunk_size.
"""

import re
from pathlib import Path

import numpy as np
import pytest
from _arrays import BACKENDS, jax, jnp, to_b, to_np, torch

import sliced_transport as st

GUIDE = Path(__file__).resolve().parents[1] / "docs" / "user_guide" / "extending.md"


@pytest.fixture(scope="module")
def guide():
    blocks = re.findall(r"```python\n(.*?)```", GUIDE.read_text(encoding="utf-8"), flags=re.S)
    assert len(blocks) >= 4
    ns = {}
    for code in blocks:
        exec(compile(code, str(GUIDE), "exec"), ns)
    return ns


def test_guide_runs(guide):
    assert np.isfinite(guide["value"]) and guide["value"] > 0


@pytest.mark.parametrize("backend", BACKENDS)
def test_topk_reducer(guide, backend):
    TopK = guide["TopK"]
    c = np.array([[0.3, 2.0, 2.0, -1.0, 5.0], [1.0, 1.0, 1.0, 1.0, 1.0]])
    for k, expect in [(1, [[0, 0, 0, 0, 1], [0, 0, 0, 0, 1]]), (2, [[0, 0, 1, 0, 1], [0, 0, 0, 1, 1]]),
                      (5, np.ones((2, 5))), (9, np.ones((2, 5)))]:
        expect = np.asarray(expect, dtype=float) / min(k, 5)
        w = to_np(TopK(k).weights(to_b(c, backend)))
        np.testing.assert_allclose(w, expect, err_msg=f"k={k}")
        np.testing.assert_allclose(to_np(TopK(k)(to_b(c, backend))), (expect * c).sum(-1), rtol=1e-15)
    np.testing.assert_allclose(to_np(TopK(5)(to_b(c, backend))), c.mean(-1), rtol=1e-15)


@pytest.mark.parametrize("backend", BACKENDS)
def test_custom_pipeline_across_backends(guide, backend):
    QF, TopK, manhattan = guide["QuadraticFeatures"], guide["TopK"], guide["manhattan"]
    rng = np.random.default_rng(1)
    X, Y = rng.normal(size=(2, 20, 3)), rng.normal(size=(2, 15, 3)) + 0.5
    theta = guide["FeatureSphere"]().sample(12, 3, rng=0, like=X)
    assert theta.shape == (12, 6)
    U = np.concatenate([X, X * X], -1) @ theta.T
    np.testing.assert_allclose(to_np(QF()(to_b(X, backend), to_b(theta, backend))), np.swapaxes(U, -1, -2),
                               rtol=1e-13, atol=1e-14)
    B = lambda z: to_b(z, backend)
    kw = dict(projection=QF(), theta=B(theta), reduce=TopK(4), ground_cost=manhattan)
    out = to_np(st.sliced_cost(B(X), B(Y), **kw))
    ref = [st.sliced_cost(X[k], Y[k], projection=QF(), theta=theta, reduce=TopK(4), ground_cost=manhattan)
           for k in range(2)]
    np.testing.assert_allclose(out, ref, rtol=1e-12)
    np.testing.assert_allclose(to_np(st.sliced_cost(B(X), B(Y), chunk_size=5, **kw)), out, rtol=1e-12)
    res = st.sliced_cost_details(X[0], Y[0], projection=QF(), theta=theta, reduce=TopK(4), ground_cost=manhattan)
    np.testing.assert_allclose(res.value, np.sort(res.costs)[-4:].mean(), rtol=1e-14)


@pytest.mark.skipif(torch is None, reason="no torch")
def test_custom_pipeline_torch_grad(guide):
    QF, TopK = guide["QuadraticFeatures"], guide["TopK"]
    rng = np.random.default_rng(2)
    X = torch.as_tensor(rng.normal(size=(9, 2))).requires_grad_()
    Y = torch.as_tensor(rng.normal(size=(7, 2)))
    theta = guide["FeatureSphere"]().sample(5, 2, rng=0, like=Y)
    torch.autograd.gradcheck(lambda x: st.sliced_cost(x, Y, projection=QF(), theta=theta, reduce=TopK(2)), (X,))


@pytest.mark.skipif(jax is None, reason="no jax")
def test_custom_pipeline_jax_jit_grad(guide):
    QF, TopK, manhattan = guide["QuadraticFeatures"], guide["TopK"], guide["manhattan"]
    rng = np.random.default_rng(3)
    X, Y = jnp.asarray(rng.normal(size=(9, 2))), jnp.asarray(rng.normal(size=(7, 2)))

    def f(x, key):
        return st.sliced_cost(x, Y, projection=QF(), rng=key, n_projections=8, reduce=TopK(3), ground_cost=manhattan)

    v = jax.jit(f)(X, jax.random.key(0))
    np.testing.assert_allclose(v, f(X, jax.random.key(0)), rtol=1e-12)
    g = jax.jit(jax.grad(f))(X, jax.random.key(0))
    assert g.shape == X.shape and np.isfinite(np.asarray(g)).all()


def test_wrong_shapes_of_user_pieces_are_refused():
    """A swapped axis raises an error instead of giving a number."""
    X, Y = np.random.default_rng(0).normal(size=(2, 50, 3))

    class Deciles:
        def distribution(self, u, a=None):
            return np.quantile(u, np.linspace(0.1, 0.9, 9), axis=-1), None

    class Swapped:
        topology = "line"

        def solve(self, u, v, a=None, b=None, *, return_plan=False):
            return st.Solve1DResult(((np.sort(u) - np.sort(v)) ** 2).mean(0))

    class NoPlan(Swapped):
        def solve(self, u, v, a=None, b=None, *, return_plan=False):
            return st.Solve1DResult(((np.sort(u) - np.sort(v)) ** 2).mean(1))

    with pytest.raises(ValueError, match="one row per projection"):
        st.sliced_wasserstein(X, Y, quantile=Deciles(), rng=0)
    for call in (st.sliced_cost, st.sliced_plan):
        with pytest.raises(ValueError, match="one cost per projection"):
            call(X, Y, solver=Swapped(), n_projections=20, rng=0)
    value = st.sliced_cost(X, Y, solver=NoPlan(), split_mean=False, rng=0)
    assert np.isclose(value, st.sliced_cost(X, Y, split_mean=False, rng=0))
    for call in (lambda: st.sliced_plan(X, Y, solver=NoPlan()),
                 lambda: st.sliced_cost(X, Y, solver=NoPlan(), ground_cost="euclidean")):
        with pytest.raises(ValueError, match="NoPlan returns no plan"):
            call()
    with pytest.raises(TypeError, match="give a cost function as cost="):
        st.Sliced(st.Linear(), st.Mean(), p=abs)


def test_streams_with_a_projection_that_holds_a_dictionary():
    class Weighted(st.Linear):
        def __init__(self, **weights):
            self.weights = {k: np.asarray(w) for k, w in weights.items()}

        def __call__(self, X, theta):
            return super().__call__(X * self.weights["w"], theta)

    X = np.random.default_rng(0).normal(size=(40, 2))
    one, two, other = (st.SlicedStream(2, projection=Weighted(w=w), n_projections=5, rng=0).update(X)
                       for w in ([1.0, 2.0], [1.0, 2.0], [1.0, 3.0]))
    assert one.merge(two).n == 80
    with pytest.raises(ValueError):
        one.merge(other)
