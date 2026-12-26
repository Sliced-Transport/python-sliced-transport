# SPDX-License-Identifier: MIT
"""Sampler protocol.

A sampler draws the L projection parameters of a sliced pipeline:
``sample(n_projections, d, rng=..., like=X)`` returns theta of shape
``(L, *param_shape(d))`` with the backend, dtype and device of ``like``.

Randomness goes through the backend hook ``rng_normal(rng, shape, like)``:

- numpy: ``rng`` is None (unseeded), an int seed or a ``np.random.Generator``;
- torch: None (global RNG), an int seed (CPU generator, so the same seed gives
  the same theta on every device) or a ``torch.Generator``;
- jax: a PRNG key (``jax.random.key(seed)``; an int is accepted as a seed).
  jax has no global RNG, so None is an error; the key may be traced (jit-safe).

Three optional attributes: ``iid = True`` (independent draws, enables
``n_projections="auto"``), ``block_size(d)`` (the same, for draws that are
independent in blocks of that many consecutive rows) and ``uniform = True``
(directions uniform on the sphere, enables ``split_mean``).
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from .sphere import _check_sizes

Array = Any


@runtime_checkable
class Sampler(Protocol):
    """Draws the projection parameters theta (L, ...), in the library, precision and device of ``like``.

    Examples
    --------
    >>> import numpy as np, sliced_transport as st
    >>> sampler = st.StiefelIID(k=2)
    >>> isinstance(sampler, st.Sampler), sampler.param_shape(5)
    (True, (5, 2))
    >>> sampler.sample(10, 5, rng=0, like=np.zeros(1)).shape
    (10, 5, 2)
    """

    def param_shape(self, d: int) -> tuple:
        """Shape of one projection parameter for data in dimension d."""
        ...

    def sample(self, n_projections: int, d: int, *, rng=None, like: Array) -> Array:
        """Draw theta of shape ``(n_projections, *param_shape(d))``."""
        ...


class ProjectionSampler:
    """Independent parameters drawn by a projection's own ``draw(L, d, *, rng, like)``."""

    iid = True

    def __init__(self, projection):
        self.projection = projection

    def param_shape(self, d: int) -> tuple:
        return self.projection.param_shape(d)

    def sample(self, n_projections, d, *, rng=None, like):
        L, d = _check_sizes(n_projections, d)
        return self.projection.draw(L, d, rng=rng, like=like)

    def __repr__(self):
        return f"ProjectionSampler({self.projection!r})"
