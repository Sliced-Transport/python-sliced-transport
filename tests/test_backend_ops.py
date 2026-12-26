# SPDX-License-Identifier: MIT
"""Cross-backend tests of the backend ops added for batched and chunked sliced costs.

Each op is checked on numpy, torch (CPU and CUDA) and jax (eager and jit)
against the numpy implementation, with gradients where they apply.
"""

import numpy as np
import pytest
from _arrays import HAS_CUDA, jax, jnp, to_np, torch

from sliced_transport.backends import get_backend

TARGETS = (["numpy"] + (["torch-cpu"] if torch else []) + (["torch-cuda"] if HAS_CUDA else [])
           + (["jax"] if jax else []))


def to_b(x, target):
    x = np.asarray(x)
    if target.startswith("torch"):
        return torch.as_tensor(x, device=target.split("-")[1])
    if target == "jax":
        return jnp.asarray(x)
    return x


@pytest.mark.parametrize("target", TARGETS)
def test_matrix_transpose(target):
    x = np.arange(2 * 3 * 4 * 5, dtype=np.float64).reshape(2, 3, 4, 5)
    nx = get_backend(to_b(x, target))
    for z in [x, x[0], x[0, 0]]:
        out = nx.matrix_transpose(to_b(z, target))
        np.testing.assert_array_equal(to_np(out), np.swapaxes(z, -1, -2))
    if target == "jax":
        np.testing.assert_array_equal(jax.jit(nx.matrix_transpose)(jnp.asarray(x)), np.swapaxes(x, -1, -2))


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("size", [1, 3, 4, 7, 12])
def test_map_chunks(target, size):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(7, 2))
    w = rng.normal(size=(5, 2))

    def fn_np(c):
        return np.concatenate([w @ c.T, np.exp(w @ c.T)], axis=-1)

    ref = np.concatenate([fn_np(x[s:s + size]) for s in range(0, 7, size)], axis=-1)
    xb, wb = to_b(x, target), to_b(w, target)
    nx = get_backend(xb)

    def fn(c):
        z = wb @ nx.matrix_transpose(c)
        return nx.concat([z, nx.exp(z)])

    out = nx.map_chunks(fn, xb, size)
    np.testing.assert_allclose(to_np(out), ref, rtol=1e-14, atol=1e-15)
    if target == "jax":
        np.testing.assert_allclose(jax.jit(lambda z: nx.map_chunks(fn, z, size))(xb), ref, rtol=1e-14, atol=1e-15)
        g = jax.grad(lambda z: nx.map_chunks(fn, z, size).sum())(xb)
        g0 = jax.grad(lambda z: fn(z).sum())(xb)
        np.testing.assert_allclose(g, g0, rtol=1e-13)
    if target.startswith("torch"):
        xg = xb.clone().requires_grad_()
        g, = torch.autograd.grad(nx.map_chunks(fn, xg, size).sum(), xg)
        x0 = xb.clone().requires_grad_()
        g0, = torch.autograd.grad(fn(x0).sum(), x0)
        np.testing.assert_allclose(to_np(g), to_np(g0), rtol=1e-13)
        gf = torch.func.grad(lambda z: nx.map_chunks(fn, z, size).sum())(xb)
        np.testing.assert_allclose(to_np(gf), to_np(g0), rtol=1e-13)
