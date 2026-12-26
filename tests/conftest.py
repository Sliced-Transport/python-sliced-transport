# SPDX-License-Identifier: MIT
"""Shared test settings."""

import itertools
import sys

import pytest

_COUNT = itertools.count(1)


@pytest.fixture(autouse=True)
def _free_jax_memory():
    """JAX keeps every compiled function, which adds up to several GB: forget them from time to time."""
    yield
    if next(_COUNT) % 25 == 0 and "jax" in sys.modules:
        sys.modules["jax"].clear_caches()


@pytest.fixture(autouse=True)
def _same_random_numbers():
    """Tests that draw with torch.randn give the same numbers in every order."""
    if "torch" in sys.modules:
        sys.modules["torch"].manual_seed(0)


@pytest.fixture
def jax_on_cpu():
    """New JAX arrays on the CPU, where the values of the inputs are checked."""
    try:
        import jax
    except ImportError:
        yield
        return
    with jax.default_device(jax.devices("cpu")[0]):
        yield
