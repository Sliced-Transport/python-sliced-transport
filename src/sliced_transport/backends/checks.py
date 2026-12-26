# SPDX-License-Identifier: MIT
"""The switch :class:`check_values`: whether the values of arrays on a GPU are read to check them."""

from __future__ import annotations

__all__ = ["check_values"]

_ON_DEVICES = False


class check_values:
    """Check the values of the inputs on a GPU too, or stop checking them.

    Arrays on the CPU are always checked: missing values, negative or unequal weights, points outside the space of a
    projection, costs that are not convex. On a GPU, these checks are off by default, because each one waits for the
    device. Turn them on while you write or debug a program. Nothing is checked inside ``jax.jit``, ``jax.vmap``,
    ``torch.func`` and ``torch.compile``, where the values cannot be read. All threads share the switch, so do not use
    ``with`` blocks that overlap in several threads.

    Parameters
    ----------
    on : bool
        True to check the values on every device, False for the default.

    Examples
    --------
    >>> import sliced_transport as st
    >>> _ = st.check_values(True)             # from now on, in all threads
    >>> _ = st.check_values(False)
    >>> with st.check_values(True):           # only inside the block
    ...     pass
    """

    def __init__(self, on: bool = True):
        global _ON_DEVICES
        if not isinstance(on, bool):
            raise TypeError(f"check_values takes True or False, got {on!r}")
        self.on, self.previous = on, [_ON_DEVICES]
        self.entered = False
        _ON_DEVICES = on

    def __repr__(self) -> str:
        return f"check_values({self.on})"

    def __enter__(self) -> None:
        global _ON_DEVICES
        if self.entered:
            self.previous.append(_ON_DEVICES)
        self.entered, _ON_DEVICES = True, self.on

    def __exit__(self, *_) -> None:
        global _ON_DEVICES
        _ON_DEVICES = self.previous.pop()


def on_devices() -> bool:
    return _ON_DEVICES


def broadcast_shapes(*shapes):
    """Pure-Python broadcast of shape tuples (np.broadcast_shapes breaks torch.compile, and
    torch.broadcast_shapes imports sympy, which takes about a second)."""
    nd = max(len(s) for s in shapes)
    out = []
    for dims in zip(*[(1,) * (nd - len(s)) + tuple(s) for s in shapes]):
        big = {d for d in dims if d != 1}
        if len(big) > 1:
            raise ValueError(f"shapes {shapes} do not broadcast")
        out.append(big.pop() if big else 1)
    return tuple(out)
