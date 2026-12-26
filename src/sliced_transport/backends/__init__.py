# SPDX-License-Identifier: MIT
"""Backend dispatch (public): :func:`get_backend` returns the op set of an array's library.

Algorithms in ``sliced_transport`` are written once against a small op set.
Each backend (numpy, torch, jax) implements the same ops with its native
functions, so code runs natively on each framework (GPU, autograd, jit).
User extensions (reducers, projections, lifted costs, samplers) can use the
same ops to work on every backend::

    from sliced_transport.backends import get_backend

    def l1(x, y):
        nx = get_backend(x, y)
        return nx.sum(abs(x - y))          # sum over the last axis

Conventions shared by all ops:
- reductions and sorts act on the last axis (``axis=-1``), leading axes are
  batch axes;
- sorts are stable, so ties are broken by index and results are deterministic;
- arrays created by an op take the dtype (and device) of a ``like`` argument.

Commonly used ops (``nx = get_backend(x)``): ``sum``, ``mean``, ``amax``,
``cumsum``, ``sort`` (values, indices), ``argsort``, ``argmax``, ``argmin``,
``take`` (gather along the last axis), ``concat`` (along the last axis),
``where``, ``maximum``, ``exp``, ``log``, ``softmax``, ``logsumexp``,
``matmul``, ``matrix_transpose``, ``full(shape, value, like)``, ``zeros(shape, like)``,
``astype``, ``dtype``, ``stop_gradient``, ``asarray(x, like)`` and
``rng_normal(rng, shape, like)``. These ops are stable; others that you find
in the code can change. Python
operators (``+``, ``*``, ``**``, ``abs``) and ``x.reshape`` work on every
backend directly. Prefer ``nx.matmul`` to ``@``: on GPUs, JAX rounds float32
products written with ``@`` to about three digits.
"""

from __future__ import annotations

import numpy as np

from ._numpy import NumpyBackend, refuse_unsupported
from .checks import check_values


def _make(name):
    if name == "numpy":
        return NumpyBackend()
    if name == "torch":
        from ._torch import BACKEND
        return BACKEND
    if name == "jax":
        from ._jax import JaxBackend
        return JaxBackend()
    raise ValueError(f"unknown backend {name!r}")


_BACKENDS: dict[str, object] = {}


def _backend_by_name(name: str):
    if name not in _BACKENDS:
        _BACKENDS.setdefault(name, _make(name))
    return _BACKENDS[name]


def _array_kind(x) -> str:
    if type(x) is np.ndarray:
        return "numpy"
    mod = type(x).__module__
    if mod.startswith("torch"):
        return "torch"
    if mod.startswith("jax"):
        return "jax"
    if any(c.__module__.startswith("torch") for c in type(x).__mro__):
        return "torch"
    refuse_unsupported(x)
    return "numpy"


__all__ = ["check_values", "get_backend"]


def get_backend(*arrays):
    """Return the backend (op set) owning ``arrays``.

    Parameters
    ----------
    *arrays : numpy arrays, torch tensors, jax arrays or None
        ``None`` entries are ignored. numpy arrays, lists and scalars next to
        torch or jax arrays are allowed (that backend converts them).

    Returns
    -------
    backend
        An object with the ops listed in :mod:`sliced_transport.backends`
        (``name`` is ``"numpy"``, ``"torch"`` or ``"jax"``).

    Raises
    ------
    TypeError
        If torch and jax arrays are mixed.
    """
    kinds = {_array_kind(x) for x in arrays if x is not None}
    if len(kinds) > 1:
        kinds.discard("numpy")
    if len(kinds) > 1:
        raise TypeError(f"inputs mix array libraries: {sorted(kinds)}. Convert them to the same library first")
    return _backend_by_name(kinds.pop() if kinds else "numpy")
