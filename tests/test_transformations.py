# SPDX-License-Identifier: MIT
"""Plans and slicers inside vmap and jit equal a loop over the pairs."""

import numpy as np
import pytest

import sliced_transport as st

rng = np.random.default_rng(0)
Xs, Y = rng.normal(size=(3, 12, 3)), rng.normal(size=(9, 3))
theta = np.asarray(st.SphereIID().sample(8, 3, rng=0, like=Y))

CALLS = {
    "lifted": lambda x, y, t: st.lifted_sliced_ot(x, y, theta=t, ground_cost="euclidean")[0],
    "min_swgg": lambda x, y, t: st.min_swgg(x, y, theta=t, return_plan=True)[1].to_dense(),
    "est": lambda x, y, t: st.expected_sliced_transport(x, y, theta=t, return_plan=True)[1].to_dense(),
    "sparse": lambda x, y, t: st.sparse_sliced_regularized_ot(x, y, eps=0.5, theta=t, n_iter=20),
    "plan": lambda x, y, t: st.sliced_plan(x, y, theta=t, reduce="min", chunk_size=4).to_dense(),
    "barycentric": lambda x, y, t: st.sliced_barycentric(x, y, theta=t, reduce="min", chunk_size=4),
}


@pytest.mark.parametrize("name", CALLS)
@pytest.mark.parametrize("library", ["torch", "jax"])
def test_vmap(library, name):
    call = CALLS[name]
    want = [np.asarray(call(x, Y, theta)) for x in Xs]
    if library == "torch":
        torch = pytest.importorskip("torch")
        y, t = torch.tensor(Y), torch.tensor(theta)
        got = torch.func.vmap(lambda x: call(x, y, t))(torch.tensor(Xs))
    else:
        jax = pytest.importorskip("jax")
        y, t = jax.numpy.asarray(Y), jax.numpy.asarray(theta)
        got = jax.vmap(lambda x: call(x, y, t))(jax.numpy.asarray(Xs))
    single = np.asarray(got).dtype == np.float32
    np.testing.assert_allclose(np.asarray(got), want, atol=1e-5 if single else 1e-10)


def test_vmap_of_a_learned_slicer():
    pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    slicer = st.LearnedSlicer().fit([(Xs[0], Y)], n_steps=2)
    got = jax.vmap(slicer.values)(jax.numpy.asarray(Xs))
    np.testing.assert_allclose(got, [slicer.values(x) for x in Xs], rtol=1e-5, atol=1e-5)


def test_sparse_second_derivative_has_no_nan():
    jax = pytest.importorskip("jax")
    x, y, t = (jax.numpy.asarray(z) for z in (Xs[0], Y, theta))

    def value(s):
        return st.sparse_sliced_regularized_ot(x * s, y, eps=0.5, theta=t, n_iter=20, coalesce=False)

    assert np.isfinite(jax.grad(jax.grad(value))(1.0))


@pytest.mark.parametrize("function", [lambda x, y: st.min_swgg(x, y, rng=0, return_plan=True)[1],
                                      lambda x, y: st.sliced_plan(x, y, n_projections=5, rng=0)])
def test_plans_of_a_batch(function):
    """Plans computed with vmap are those of the pairs, and are never merged into one."""
    jax = pytest.importorskip("jax")
    X, Y = np.random.default_rng(0).normal(size=(2, 3, 9, 2)).astype(np.float32)
    plans = jax.vmap(function)(jax.numpy.asarray(X), jax.numpy.asarray(Y))
    single = [function(jax.numpy.asarray(x), jax.numpy.asarray(y)) for x, y in zip(X, Y)]
    np.testing.assert_allclose(plans.to_dense(), np.stack([p.to_dense() for p in single]), atol=1e-6)
    with pytest.raises(ValueError, match="coalesce takes one plan"):
        plans.coalesce()
    second = jax.tree_util.tree_map(lambda z: z[1], plans).coalesce()
    np.testing.assert_allclose(second.to_dense(), single[1].to_dense(), atol=1e-6)
    assert "batch=(3,)" in repr(plans) and "batch" not in repr(second)
    assert "SlicedPlan" in repr(jax.tree_util.tree_map(np.shape, plans))


def test_a_traced_integer_is_a_seed():
    """The step of a loop as rng gives the numbers of that integer; keys stay keys."""
    jax = pytest.importorskip("jax")
    x, y = (jax.numpy.asarray(z, "float32") for z in np.random.default_rng(0).normal(size=(2, 12, 3)))
    f = lambda rng: st.sliced_cost(x, y, n_projections=4, rng=rng)
    expected = [f(i) for i in range(3)]
    np.testing.assert_allclose(jax.lax.scan(lambda c, i: (c, f(i)), 0, jax.numpy.arange(3))[1], expected, rtol=1e-5)
    np.testing.assert_allclose([jax.jit(f)(2), f(np.asarray(2)), f(jax.numpy.asarray(2))], expected[2], rtol=1e-5)
    for key in (jax.random.key(2), jax.random.PRNGKey(2)):
        np.testing.assert_allclose(jax.jit(f)(key), f(key), rtol=1e-5)
        assert abs(f(key) - expected[2]) > 1e-4
