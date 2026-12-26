# SPDX-License-Identifier: MIT
"""PyTorch backend: CPU/GPU, autograd.

All ops keep tensors on the device of their inputs and never synchronize with
the host, so ``solve_line`` on CUDA runs asynchronously end to end.
"""

from __future__ import annotations

import dataclasses
import functools

import numpy as np
import torch

from ._numpy import _mixed_seed, as_numbers
from .checks import broadcast_shapes, on_devices

_FAST_SORT = int(np.__version__.split(".")[0]) >= 2


def full_precision(fn):
    """``fn`` outside ``torch.autocast``, which would compute its matrix products in half precision."""

    @functools.wraps(fn)
    def run(*args, **kw):
        device = [x.device.type for x in (*args, *kw.values()) if isinstance(x, torch.Tensor)][:1] or ["cpu"]
        if device[0] not in ("cpu", "cuda"):
            return fn(*args, **kw)
        with torch.autocast(device[0], enabled=False):
            return fn(*args, **kw)

    return run


class TorchBackend:
    name = "torch"

    def __init__(self):
        self.torch = torch

    def asarray(self, x, like=None):
        """Tensor view of ``x``; with ``like``, placed on ``like``'s device.

        Non-tensors go through numpy first so Python float lists keep float64
        precision (``torch.as_tensor([0.1])`` would round to float32).
        """
        if not isinstance(x, self.torch.Tensor):
            x = as_numbers(x)
            if not x.flags.writeable or not x.dtype.isnative or min(x.strides, default=0) < 0:
                x = x.astype(x.dtype.newbyteorder("="))
            x = self.torch.as_tensor(x, device=None if like is None else "cpu")
        if like is None or x.device == like.device:
            return x
        if like.device.type == "mps" and x.dtype == self.torch.float64:
            x = x.to(self.torch.float32)
        return x.to(like.device)

    def is_floating(self, x):
        return x.is_floating_point()

    def to_float(self, x):
        if x.is_complex():
            raise TypeError("complex numbers are not supported: pass the real and imaginary parts as two coordinates")
        return x.to(self.torch.get_default_dtype())

    def single(self, x):
        """x in float32."""
        return x.float()

    def acc_dtype(self, x):
        return self.torch.float32 if x.device.type == "mps" else self.torch.float64

    def astype(self, x, dtype):
        return x.to(dtype)

    def dtype(self, x):
        return x.dtype

    def int_dtype(self, bits):
        """Integer dtype with ``bits`` (32 or 64) bits."""
        return {32: self.torch.int32, 64: self.torch.int64}[int(bits)]

    def sort(self, x):
        return self.torch.sort(x, dim=-1, stable=True)

    def sort_values(self, x):
        """Sorted values over the last axis, without the indices."""
        if (_FAST_SORT and x.dtype in (self.torch.float32, self.torch.float64) and self.on_host(x)
                and not self.tracks_gradient(x)):
            return self.torch.from_numpy(np.sort(x.numpy(), axis=-1))
        return self.sort(x)[0]

    def argsort(self, x):
        return self.torch.argsort(x, dim=-1, stable=True)

    def take(self, x, idx):
        if idx.dtype != self.torch.int64:
            idx = idx.long()
        if x.shape[:-1] != idx.shape[:-1]:
            batch = broadcast_shapes(x.shape[:-1], idx.shape[:-1])
            x = x.expand(batch + x.shape[-1:])
            idx = idx.expand(batch + idx.shape[-1:])
        return self.torch.gather(x, -1, idx)

    def uniform_levels(self, n, dtype, like):
        kw = {"dtype": dtype, "device": like.device}
        return self.torch.arange(1, n + 1, **kw) / self.torch.full((), float(n), **kw)

    def cumsum(self, x):
        torch = self.torch
        if (x.is_cuda and x.is_floating_point() and torch.are_deterministic_algorithms_enabled()
                and not torch.is_deterministic_algorithms_warn_only_enabled()):
            return torch.cumsum(x.cpu(), dim=-1).to(x.device)
        return torch.cumsum(x, dim=-1)

    cumsum_weights = cumsum

    def concat(self, xs):
        return self.torch.cat(xs, dim=-1)

    def concat_rows(self, xs):
        """Concatenate along the first axis."""
        return self.torch.cat(xs, dim=0)

    def rng_stream(self, rng):
        """``next_rng()`` giving the rng of successive independent draws (an int seed is expanded once)."""
        rng = self._generator(rng)
        return lambda: rng

    def clip_max(self, x, hi):
        return self.torch.clamp_max(x, hi)

    def sum(self, x):
        return self.torch.sum(x, dim=-1)

    def mean(self, x):
        return self.torch.mean(x, dim=-1)

    def broadcast_to(self, x, shape):
        return x.expand(shape)

    def full(self, shape, value, like):
        return self.torch.full(shape, value, dtype=like.dtype, device=like.device)

    def zeros(self, shape, like):
        return self.torch.zeros(shape, dtype=like.dtype, device=like.device)

    def stop_gradient(self, x):
        return self.asarray(x).detach()

    def tracks_gradient(self, x):
        """Whether a derivative with respect to ``x`` may be asked for (in forward mode: maybe)."""
        forward_level = getattr(self.torch.autograd.forward_ad, "_current_level", 0)
        return x.requires_grad or forward_level >= 0

    def searchsorted(self, sorted_seq, values, side="left"):
        """Batched searchsorted over the last axis (``side`` as in numpy)."""
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        if sorted_seq.dim() == 1:
            return self.torch.searchsorted(sorted_seq.contiguous(), values.contiguous(), side=side)
        batch = broadcast_shapes(sorted_seq.shape[:-1], values.shape[:-1])
        s = sorted_seq.expand(batch + sorted_seq.shape[-1:]).contiguous()
        v = values.expand(batch + values.shape[-1:]).contiguous()
        return self.torch.searchsorted(s, v, side=side)

    def merge_ranks(self, ca, cb):
        """Cross ranks of two sorted sequences with equal batch shape.

        Returns ``(#{j : cb_j < ca_i}, #{i : ca_i <= cb_j})``, i.e. for each
        entry the number of entries of the other sequence that precede it in
        the stable merge of ``concat([ca, cb])`` (a-entries first on ties).
        """
        return self.searchsorted(cb, ca), self.searchsorted(ca, cb, side="right")

    def where(self, cond, x, y):
        return self.torch.where(cond, x, y)

    def floor(self, x):
        return self.torch.floor(x)

    def abs(self, x):
        return x.abs()

    def fori_loop(self, n, body, init, reused=False):
        """``for i in range(n): state = body(i, state)`` (jax.lax.fori_loop semantics). ``reused`` is for JAX."""
        state = init
        for i in range(n):
            state = body(i, state)
        return state

    def finfo_eps(self, x):
        """Machine epsilon of x's floating dtype, as a Python float (static)."""
        return float(self.torch.finfo(x.dtype).eps)

    def argmin(self, x):
        """Index of the first minimum over the last axis, shape (...,)."""
        return self.torch.argmin(x, dim=-1)

    def maximum(self, x, y):
        return self.torch.maximum(x, y)

    def is_concrete(self, x):
        """False while torch.compile traces (values are symbolic there), True in eager mode."""
        is_compiling = getattr(self.torch.compiler, "is_compiling", None)
        if is_compiling is None:
            is_compiling = self.torch._utils.is_compiling
        return not is_compiling()

    def on_host(self, x):
        """True if the values of x can be read without waiting for a device: on the CPU, outside transformations."""
        return self.is_concrete(x) and x.device.type == "cpu" and not self.in_transform(x)

    def can_check(self, x):
        """Whether the values of x are read to check them: on the CPU, or everywhere with ``check_values(True)``."""
        return self.on_host(x) or (on_devices() and not self.static_shapes(x))

    def static_shapes(self, x):
        """Whether the shapes of results may not depend on the values of x, as inside jit and vmap."""
        return not self.is_concrete(x) or self.in_transform(x)

    def in_transform(self, x):
        """True for the tensors of torch.func.vmap, grad..., whose values cannot be read."""
        wrapped = getattr(getattr(self.torch._C, "_functorch", None), "is_functorch_wrapped_tensor", None)
        return wrapped is not None and wrapped(x)

    def add_at(self, out, i, j, w):
        """``out[i[k], j[k]] += w[k]`` for a dense plan ``out`` (n, m), in place outside transformations."""
        index = i.long() * out.shape[1] + j
        if self.static_shapes(index) or self.in_transform(w):
            return out.reshape(-1).scatter_add(0, index, w).reshape(out.shape)
        out.view(-1).scatter_add_(0, index, w)
        return out

    def scatter_add_2d(self, shape, i, j, w):
        n, m = shape[-2], shape[-1]
        w = w.expand(i.shape)
        out = self.torch.zeros(tuple(shape[:-2]) + (n * m,), dtype=w.dtype, device=w.device)
        index = i.long() * m + j
        wrapped = self.static_shapes(index) or self.in_transform(w)
        out = out.scatter_add(-1, index, w) if wrapped else out.scatter_add_(-1, index, w)
        return out.reshape(shape)

    def scatter_add_rows(self, n_rows, idx, vals):
        """Rows ``out[r] = sum_{k : idx[k] = r} vals[k]``: idx (K,) int, vals (K, ...) -> (n_rows, ...).

        Out-of-place ``index_add`` (differentiable with respect to ``vals``).
        """
        out = self.torch.zeros((n_rows,) + tuple(vals.shape[1:]), dtype=vals.dtype, device=vals.device)
        return out.index_add(0, idx, vals)

    def to_numpy(self, x):
        if self.in_transform(x):
            raise ValueError("this function reads the values of its arrays: it cannot run inside torch.func.vmap or "
                             "torch.func.grad; use a loop over the batch, and torch.autograd for gradients")
        return x.detach().cpu().numpy()

    def rng_normal(self, rng, shape, like):
        """Standard normal samples of ``shape`` with ``like``'s dtype and device.

        ``rng`` is None (torch's global RNG, on ``like``'s device), an int seed
        (a fresh CPU generator: the same seed gives the same samples on every
        device), or a ``torch.Generator`` (sampled on its device, then moved).
        """
        rng = self._generator(rng)
        device = like.device if rng is None else rng.device
        dtype = like.dtype if like.is_floating_point() else self.torch.get_default_dtype()
        return self.torch.randn(tuple(shape), generator=rng, dtype=dtype, device=device).to(like.device)

    def draw_seed(self, rng) -> int:
        """A nonnegative integer below 2^63 drawn from ``rng``, to seed a numpy generator."""
        rng = self._generator(rng)
        device = "cpu" if rng is None else rng.device
        return int(self.torch.randint(0, 2 ** 63 - 1, (1,), generator=rng, device=device).item())

    def _generator(self, rng):
        """The torch generator of an ``rng`` argument (None: the global one)."""
        if isinstance(rng, (int, np.integer)):
            return self.torch.Generator(device="cpu").manual_seed(_mixed_seed(rng))
        if rng is not None and not isinstance(rng, self.torch.Generator):
            raise TypeError(f"torch rng must be None, an int seed or a torch.Generator, got {type(rng)!r}")
        return rng

    def cholesky(self, x):
        """Lower triangular Cholesky factors (..., d, d)."""
        return self.torch.linalg.cholesky(x)

    def eigh(self, x):
        """Eigenvalues (..., d) ascending and eigenvectors (..., d, d) of symmetric matrices."""
        w, v = self.torch.linalg.eigh(x)
        return w, v

    def qr(self, x):
        """Reduced QR of the last two axes, (..., d, k) -> Q (..., d, k) with diag(R) >= 0."""
        small = x.is_cuda and x.shape[:-2].numel() >= 4 and x.shape[-2] * x.shape[-1] ** 2 <= 2**18
        q, r = self.torch.linalg.qr(x.cpu() if small else x, mode="reduced")
        d = self.torch.diagonal(r, dim1=-2, dim2=-1)
        return (q * self.torch.where(d < 0, -1.0, 1.0).to(q.dtype)[..., None, :]).to(x.device)

    def atan2(self, y, x):
        return self.torch.atan2(y, x)

    def cos(self, x):
        return self.torch.cos(x)

    def sin(self, x):
        return self.torch.sin(x)

    def arccos(self, x):
        return self.torch.arccos(x)

    def exp(self, x):
        return self.torch.exp(x)

    def softmax(self, x):
        """Softmax over the last axis (one fused kernel, differentiable)."""
        return self.torch.softmax(x, dim=-1)

    def argmax(self, x):
        """Index of the first maximum over the last axis, shape (...,)."""
        return self.torch.argmax(x, dim=-1)

    def take_rows(self, x, idx):
        """Rows of a 2D ``x`` (n, d) at integer ``idx`` (...,) -> (..., d)."""
        return self.torch.index_select(x, 0, idx.reshape(-1)).reshape(tuple(idx.shape) + tuple(x.shape[1:]))

    def coalesce(self, key, w):
        """Sum ``w`` over equal integer keys (1D); returns (sorted unique keys, sums). Eager only."""
        uniq, inv = self.torch.unique(key.reshape(-1), sorted=True, return_inverse=True)
        out = self.torch.zeros(uniq.shape[0], dtype=w.dtype, device=w.device)
        return uniq, out.index_add_(0, inv, w.reshape(-1))

    @full_precision
    def conv2d(self, x, k, stride, dilation):
        """Grouped 2D convolution without padding: x (N, G, c, h, w), k (G, c', c, p, q) -> (N, G, c', h', w')."""
        N, G = x.shape[:2]
        y = self.torch.nn.functional.conv2d(x.reshape((N, -1) + tuple(x.shape[-2:])), k.flatten(0, 1),
                                            stride=stride, dilation=dilation, groups=G)
        return y.reshape((N, G, -1) + tuple(y.shape[-2:]))

    @full_precision
    def conv2d_transpose(self, g, k, size, stride, dilation):
        """Adjoint of :meth:`conv2d` for one image per group: g (G, c', h', w'), k (G, c', c, p, q) -> (G, c, *size)."""
        extra = [n - (s * (h - 1) + e * (p - 1) + 1)
                 for n, s, h, e, p in zip(size, stride, g.shape[-2:], dilation, k.shape[-2:])]
        F = self.torch.nn.functional
        y = F.conv_transpose2d(g.reshape((1, -1) + tuple(g.shape[-2:])), k.flatten(0, 1), stride=stride,
                               dilation=dilation, groups=k.shape[0])
        return F.pad(y, (0, extra[1], 0, extra[0])).reshape((k.shape[0], k.shape[2]) + tuple(size))

    @full_precision
    def matmul(self, *xs):
        """Matrix product ``x1 @ x2 @ ...``. Tensors of ``torch.inference_mode()`` are copied, for the gradients."""
        if self.is_concrete(xs[0]) and not self.torch.is_inference_mode_enabled():
            xs = [x.clone() if x.is_inference() else x for x in xs]
        return functools.reduce(self.torch.matmul, xs)

    def matrix_transpose(self, x):
        """Swap the last two axes, (..., p, q) -> (..., q, p) (a view)."""
        return x.transpose(-1, -2)

    def map_chunks(self, fn, x, size):
        """Concatenate ``fn`` over consecutive chunks of ``x`` along its first axis.

        ``x`` (L, ...) is split into chunks of ``size`` rows (the last one may be
        shorter); ``fn(chunk)`` returns an array (..., c) and the results are
        concatenated along their last axis. Only one chunk's intermediates are
        alive at a time: with autograd enabled each chunk is
        checkpointed (``torch.utils.checkpoint``, recomputed in the backward
        pass), so the backward memory is bounded by one chunk too. Inside
        ``torch.func`` transforms (no saved-tensor hooks) and ``torch.compile``
        chunks run plainly.
        """
        torch = self.torch
        ckpt = torch.is_grad_enabled() and self.is_concrete(x) and not self.in_functorch()
        if ckpt and x.is_inference():
            x = x.clone()
        if ckpt:
            fn = self._unchanged(fn)
        out = []
        for s in range(0, x.shape[0], size):
            chunk = x[s:s + size]
            if ckpt:
                from torch.utils.checkpoint import checkpoint

                out.append(checkpoint(fn, chunk, use_reentrant=False))
            else:
                out.append(fn(chunk))
        return torch.cat(out, dim=-1)

    def _unchanged(self, fn):
        """``fn``, with an error if a tensor that it uses was changed in place since now."""
        from torch.utils._pytree import tree_flatten

        cells = [c.cell_contents for c in getattr(fn, "__closure__", None) or ()]
        used = [z for z in tree_flatten(cells)[0] if isinstance(z, self.torch.Tensor) and not z.is_inference()]
        versions = [z._version for z in used]

        def run(chunk):
            if [z._version for z in used] != versions:
                raise RuntimeError("the points or weights were changed in place before backward(). With chunk_size, "
                                   "backward() computes every chunk again: change them after it, or pass a copy")
            return fn(chunk)

        return run

    def in_functorch(self):
        """True inside a ``torch.func`` transform (vmap, grad, ...)."""
        peek = getattr(getattr(self.torch._C, "_functorch", None), "peek_interpreter_stack", None)
        return peek is not None and peek() is not None

    def ndtr(self, x):
        """Distribution function of the standard normal law."""
        return self.torch.special.ndtr(x)

    def log(self, x):
        """Natural log; log(0) = -inf."""
        return self.torch.log(x)

    def log1p(self, x):
        """log(1 + x), precise for small x."""
        return self.torch.log1p(x)

    def logsumexp(self, x):
        """log(sum(exp(x))) over the last axis; rows of -inf give -inf (differentiable)."""
        return self.torch.logsumexp(x, dim=-1)

    def segment_logsumexp(self, n_rows, idx, x):
        """``out[r] = log(sum_{k : idx[k] = r} exp(x[k]))``: idx (K,) int, x (K,) -> (n_rows,).

        Max-shifted per row (the shift carries no gradient); rows without a
        finite entry give -inf, with zero gradient.
        """
        torch = self.torch
        idx = idx.to(torch.int64)
        m = torch.full((n_rows,), float("-inf"), dtype=x.dtype, device=x.device)
        m = m.scatter_reduce(0, idx, x.detach(), "amax", include_self=True)
        m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
        s = torch.zeros((n_rows,), dtype=x.dtype, device=x.device).index_add(0, idx, torch.exp(x - m[idx]))
        pos = s > 0
        return torch.where(pos, torch.log(torch.where(pos, s, torch.ones_like(s))) + m,
                           torch.full_like(s, float("-inf")))

    def amax(self, x):
        """Maximum over the last axis, shape (...,)."""
        return self.torch.amax(x, dim=-1)

    def finfo_tiny(self, x):
        """Smallest positive normal number of x's floating dtype, as a Python float (static)."""
        return float(self.torch.finfo(x.dtype).tiny)


def _register_pytrees():
    """Register the result dataclass with ``torch.utils._pytree``.

    This lets ``torch.func.vmap`` (and other pytree-aware torch APIs) return
    it. All fields are array leaves.
    """
    from torch.utils import _pytree

    from ..metric import SlicedResult

    names = [f.name for f in dataclasses.fields(SlicedResult)]
    register = getattr(_pytree, "register_pytree_node", None) or _pytree._register_pytree_node
    register(SlicedResult, lambda obj: ([getattr(obj, k) for k in names], None),
             lambda values, _: SlicedResult(*values))


_register_pytrees()
BACKEND = TorchBackend()
