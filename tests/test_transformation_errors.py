# SPDX-License-Identifier: MIT
"""Functions inside the transformations of JAX and PyTorch: the same values, or a clear error."""

import numpy as np
import pytest

import sliced_transport as st

rng = np.random.default_rng(0)
X, Y, Ys = rng.normal(size=(12, 2)), rng.normal(size=(9, 2)) + 1, rng.normal(size=(3, 9, 2))


def test_functions_that_read_values_say_so_when_only_one_input_is_mapped():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    x, y, ys = jnp.asarray(X), jnp.asarray(Y), jnp.asarray(Ys)
    theta = st.SphereIID().sample(4, 2, rng=0, like=x)
    calls = (lambda z: st.sliced_cost(x, z, n_projections="auto", rng=0),
             lambda z: st.sliced_regularized_ot(x, y, eps=0.5 + z.sum() ** 2, theta=theta, tol=1e-3),
             lambda z: st.sliced_wasserstein_barycenter([x, y], init=z, n_iter=2, rng=0),
             lambda z: st.sliced_plan(x, z, theta=theta).coalesce().w.sum())
    for call in calls:
        with pytest.raises(ValueError, match="jax"):
            jax.vmap(call)(ys)


def test_circle_potentials_with_constant_weights():
    jax, torch = pytest.importorskip("jax"), pytest.importorskip("torch")
    u, v, a = np.array([0.1, 0.4, 0.7]), np.array([0.2, 0.9]), np.array([0.5, 0.2, 0.3])
    f = st.circle_potentials(u, v, a)[0]
    ju, jv, ja = map(jax.numpy.asarray, (u, v, a))
    np.testing.assert_allclose(jax.jit(lambda z: st.circle_potentials(z, jv, ja)[0])(ju), f, atol=1e-5)
    tu, tv, ta = map(torch.tensor, (u, v, a))
    batch = torch.func.vmap(lambda w: st.circle_potentials(tu, tv, w)[0])(torch.stack([ta, ta]))
    np.testing.assert_allclose(batch, np.stack([f, f]), atol=1e-12)


@pytest.mark.parametrize("estimator", [st.GridQuantile(16), st.LinearQuantile(16), st.SplineQuantile(8)], ids=repr)
def test_quantile_estimators_compile_as_one_graph(estimator):
    torch = pytest.importorskip("torch")
    if tuple(map(int, torch.__version__.split(".")[:2])) <= (2, 1):
        pytest.skip("fullgraph needs a newer PyTorch")
    x, y = torch.tensor(X), torch.tensor(Y)
    theta = st.SphereIID().sample(4, 2, rng=0, like=x)

    def loss(x):
        return st.sliced_cost(x, y, theta=theta, quantile=estimator)

    np.testing.assert_allclose(torch.compile(loss, backend="eager", fullgraph=True)(x), loss(x), rtol=1e-12)
