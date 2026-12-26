# SPDX-License-Identifier: MIT
"""The Sinkhorn loop with absorbed potentials gives the iterates of the log-domain loop."""

import numpy as np
import pytest

import sliced_transport as st
from sliced_transport import regularized

RNG = np.random.default_rng(0)
X, Y = RNG.normal(size=(60, 3)), RNG.normal(size=(50, 3)) + 0.5
A, B = RNG.uniform(size=60), RNG.uniform(size=50)
A[:4] = 0
A, B = A / A.sum(), B / B.sum()


def _log_loop(nx, entries, a, b, body, plan, k, state):
    for _ in range(k):
        state = body(0, state)
    return state


@pytest.mark.parametrize("library", ["float64", "float32", "torch"])
@pytest.mark.parametrize("eps", [5.0, 0.1, 0.002, 0.0002])
@pytest.mark.parametrize("delta", [0.0, 1e-8])
def test_same_iterates(monkeypatch, library, eps, delta):
    arrays, tol = (X, Y, A, B), 1e-10
    if library == "float32":
        arrays, tol = [z.astype(np.float32) for z in arrays], 2e-4
    elif library == "torch":
        torch = pytest.importorskip("torch")
        arrays = [torch.tensor(z) for z in arrays]
    options = dict(eps=eps, delta=delta, n_iter=70, rng=0, warn=False, return_plan=True)
    value, plan = st.sliced_regularized_ot(*arrays, **options)
    monkeypatch.setattr(regularized, "_absorbing_loop", _log_loop)
    expected, expected_plan = st.sliced_regularized_ot(*arrays, **options)
    np.testing.assert_allclose(value, expected, rtol=tol, atol=tol)
    np.testing.assert_allclose(plan, expected_plan, atol=tol / 10)
    assert not np.asarray(plan)[:4].any()


def test_same_gradient(monkeypatch):
    torch = pytest.importorskip("torch")

    def gradients():
        arrays = [torch.tensor(z, requires_grad=True) for z in (X, Y, A[4:] / A.sum(), B)]
        st.sliced_regularized_ot(arrays[0][4:], *arrays[1:], eps=0.3, n_iter=60, rng=0, warn=False).backward()
        return [z.grad for z in arrays]

    fast = gradients()
    monkeypatch.setattr(regularized, "_absorbing_loop", _log_loop)
    for g, h in zip(fast, gradients()):
        assert torch.isfinite(g).all()
        torch.testing.assert_close(g, h, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("delta", [1e-8, 0.3])
def test_gradient_with_tiny_weights_in_float32(delta):
    torch = pytest.importorskip("torch")
    a = A[4:].copy()
    a[:5] = [1e-10, 1e-20, 1e-30, 1e-35, 1e-30]
    arrays = [torch.tensor(z, dtype=torch.float32, requires_grad=True) for z in (X[4:], Y, a / a.sum(), B)]
    st.sliced_regularized_ot(*arrays, eps=0.01, delta=delta, n_iter=60, rng=0, warn=False).backward()
    assert all(torch.isfinite(z.grad).all() for z in arrays)


def test_vmap_over_eps():
    torch = pytest.importorskip("torch")
    x, y = torch.tensor(X), torch.tensor(Y)
    theta = st.SphereIID().sample(20, 3, rng=0, like=x)

    def value(eps):
        return st.sliced_regularized_ot(x, y, eps=eps, theta=theta, n_iter=30)

    eps = torch.tensor([0.5, 1.0], dtype=x.dtype)
    torch.testing.assert_close(torch.func.vmap(value)(eps), torch.stack([value(e) for e in eps]))
