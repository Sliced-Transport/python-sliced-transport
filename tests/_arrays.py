# SPDX-License-Identifier: MIT
"""The installed libraries, and arrays for each of them. Asking for arrays of a missing library skips the test."""

import numpy as np
import pytest

try:
    import torch
except ImportError:
    torch = None

try:
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
except ImportError:
    jax = jnp = None

HAS_CUDA = torch is not None and torch.cuda.is_available()
BACKENDS = ["numpy"] + (["torch"] if torch else []) + (["jax"] if jax else [])
needs_torch = pytest.mark.skipif(torch is None, reason="no torch")
needs_jax = pytest.mark.skipif(jax is None, reason="no jax")
needs_cuda = pytest.mark.skipif(not HAS_CUDA, reason="no CUDA")


def as_b(x, backend, device="cpu"):
    """An array of a library, with the number type of x."""
    if x is None:
        return None
    if backend != "numpy":
        pytest.importorskip(backend)
    if backend == "torch":
        return torch.as_tensor(np.asarray(x), device=device)
    return jnp.asarray(x) if backend == "jax" else np.asarray(x)


def to_b(x, backend, device="cpu", dtype="float64"):
    """An array of a library, in double precision by default."""
    return None if x is None else as_b(np.asarray(x, dtype=dtype), backend, device)


def convert(backend, *arrays):
    """Copies of the arrays for a library."""
    if backend == "numpy":
        return arrays
    pytest.importorskip(backend)
    copy = torch.tensor if backend == "torch" else jnp.asarray
    return [None if x is None else copy(x) for x in arrays]


def to_np(x):
    if torch is not None and isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def random_measure(rng, n, weighted, ties=False, zeros=False):
    """Points on the line and their weights, of sum 1."""
    x = rng.normal(size=n)
    if ties:
        x = np.round(x, 1)
    w = rng.random(n) + 0.05 if weighted else np.ones(n)
    if zeros and n > 1:
        w[rng.random(n) < 0.3] = 0.0
        if w.sum() == 0:
            w[0] = 1.0
    return x, w / w.sum()
