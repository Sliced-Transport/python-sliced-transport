# SPDX-License-Identifier: MIT
"""JAX backend: CPU/GPU/TPU, jax.grad, jit, vmap."""

from __future__ import annotations

import functools
import inspect
import math
import threading
from dataclasses import fields

import numpy as np

from ._numpy import STREAM, as_numbers, refuse_unsupported
from .checks import on_devices


class JaxBackend:
    name = "jax"

    def __init__(self):
        import jax
        import jax.numpy as jnp

        self.jax = jax
        self.jnp = jnp
        _register_pytrees(jax)

    def asarray(self, x, like=None):
        refuse_unsupported(x)
        return self.jnp.asarray(as_numbers(x) if hasattr(x, "to_numpy") or isinstance(x, np.ndarray) else x)

    def is_floating(self, x):
        return self.jnp.issubdtype(x.dtype, self.jnp.floating)

    def to_float(self, x):
        if self.jnp.issubdtype(x.dtype, self.jnp.complexfloating):
            raise TypeError("complex numbers are not supported: pass the real and imaginary parts as two coordinates")
        return x.astype(self.jnp.result_type(float))

    def single(self, x):
        """x in float32."""
        return x.astype(self.jnp.float32)

    def acc_dtype(self, x):
        return self.jnp.result_type(float)

    def astype(self, x, dtype):
        return x.astype(dtype)

    def dtype(self, x):
        return x.dtype

    def int_dtype(self, bits):
        """Integer dtype with ``bits`` (32 or 64) bits; 64 needs ``jax_enable_x64``."""
        if int(bits) == 64:
            if self.jnp.dtype(self.jnp.result_type(int)).itemsize < 8:
                raise ValueError("int64 arrays need jax_enable_x64 (jax.config.update('jax_enable_x64', True))")
            return self.jnp.int64
        return {32: self.jnp.int32}[int(bits)]

    def sort(self, x):
        axis = x.ndim - 1
        idx_dtype = self.jnp.result_type(int)
        iota = self.jax.lax.broadcasted_iota(idx_dtype, x.shape, axis)
        xs, idx = self.jax.lax.sort((x, iota), dimension=axis, is_stable=True, num_keys=1)
        return xs, idx

    def sort_values(self, x):
        """Sorted values over the last axis, without the indices."""
        return self.jnp.sort(x, axis=-1)

    def argsort(self, x):
        return self.jnp.argsort(x, axis=-1, stable=True)

    def take(self, x, idx):
        batch = self.jnp.broadcast_shapes(x.shape[:-1], idx.shape[:-1])
        x = self.jnp.broadcast_to(x, batch + x.shape[-1:])
        idx = self.jnp.broadcast_to(idx, batch + idx.shape[-1:])
        return self.jnp.take_along_axis(x, idx, axis=-1)

    def uniform_levels(self, n, dtype, like):
        return self.jnp.asarray(np.arange(1, n + 1, dtype=dtype) / np.asarray(n, dtype))

    def cumsum(self, x):
        return self.jnp.cumsum(x, axis=-1)

    def cumsum_weights(self, w):
        """Running sum of nonnegative weights: nondecreasing, and a zero weight adds exactly 0.

        XLA adds in parallel, so a plain cumsum can also move by a rounding error at a zero weight.
        """
        c = self.cumsum(w)
        level = self.jax.lax.cummax(self.jnp.where(w > 0.0, c, 0.0 * c), axis=c.ndim - 1)
        return c + self.jax.lax.stop_gradient(level - c)

    def concat(self, xs):
        return self.jnp.concatenate(xs, axis=-1)

    def concat_rows(self, xs):
        """Concatenate along the first axis."""
        return self.jnp.concatenate(xs, axis=0)

    def rng_stream(self, rng):
        """``next_rng()`` giving the keys of successive independent draws (the key folded with 0, 1, ...)."""
        rng = self._key(rng)
        count = iter(range(1 << 30))
        return lambda: self.jax.random.fold_in(rng, next(count))

    def clip_max(self, x, hi):
        return self.jnp.minimum(x, hi)

    def sum(self, x):
        return self.jnp.sum(x, axis=-1)

    def mean(self, x):
        return self.jnp.mean(x, axis=-1)

    def broadcast_to(self, x, shape):
        return self.jnp.broadcast_to(x, shape)

    def full(self, shape, value, like):
        return self.jnp.full(shape, value, dtype=like.dtype)

    def zeros(self, shape, like):
        return self.jnp.zeros(shape, dtype=like.dtype)

    def stop_gradient(self, x):
        return self.jax.lax.stop_gradient(x)

    def tracks_gradient(self, x):
        """Whether a derivative with respect to ``x`` may be asked for (inside any transformation: maybe)."""
        return isinstance(x, self.jax.core.Tracer)

    def searchsorted(self, sorted_seq, values, side="left"):
        """Batched searchsorted over the last axis (``side`` as in numpy)."""
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        batch = self.jnp.broadcast_shapes(sorted_seq.shape[:-1], values.shape[:-1])
        s, v = (self.jnp.broadcast_to(x, batch + x.shape[-1:]).reshape(math.prod(batch), x.shape[-1])
                for x in (sorted_seq, values))
        out = self.jax.vmap(lambda a, b: self.jnp.searchsorted(a, b, side=side))(s, v)
        return out.reshape(batch + values.shape[-1:])

    def merge_ranks(self, ca, cb):
        """``(#{j : cb_j < ca_i}, #{i : ca_i <= cb_j})`` for sorted ca, cb with equal batch shape."""
        return self.searchsorted(cb, ca), self.searchsorted(ca, cb, side="right")

    def where(self, cond, x, y):
        return self.jnp.where(cond, x, y)

    def floor(self, x):
        return self.jnp.floor(x)

    def abs(self, x):
        """|x| with derivative 0 at 0, as in PyTorch (that of ``jnp.abs`` is 1)."""
        return x * self.jax.lax.stop_gradient(self.jnp.sign(x))

    def fori_loop(self, n, body, init, reused=False):
        """``jax.lax.fori_loop``, or a Python loop for a short one outside jit, where compiling takes longer.

        With ``reused``, the same ``body`` object runs in several loops, so compiling it once is worth it.
        """
        def concrete(state):
            return all(self.is_concrete(z) for z in self.jax.tree_util.tree_leaves(state))

        if reused or n > 64 or not concrete(init):
            return self.jax.lax.fori_loop(0, n, body, init)
        for i in range(n):
            init = body(i, init)
            if not concrete(init):
                return self.jax.lax.fori_loop(i + 1, n, body, init)
        return init

    def finfo_eps(self, x):
        """Machine epsilon of x's floating dtype, as a Python float (static)."""
        return float(self.jnp.finfo(x.dtype).eps)

    def argmin(self, x):
        """Index of the first minimum over the last axis, shape (...,)."""
        return self.jnp.argmin(x, axis=-1)

    def maximum(self, x, y):
        return self.jnp.maximum(x, y)

    def is_concrete(self, x):
        return not isinstance(x, self.jax.core.Tracer)

    def static_shapes(self, x):
        """Whether the shapes of results may not depend on the values of x, as inside jit and vmap."""
        return not self.is_concrete(x)

    def on_host(self, x):
        """True if the values of x can be read without waiting for a device: on the CPU, outside transformations."""
        return self.is_concrete(x) and all(device.platform == "cpu" for device in x.devices())

    def can_check(self, x):
        """Whether the values of x are read to check them: on the CPU, or everywhere with ``check_values(True)``."""
        return self.on_host(x) or (on_devices() and self.is_concrete(x))

    def host_map(self, function, x, shape):
        """``function`` of the numpy values of x, an array of this shape and of the dtype of x, without gradient."""
        def host(z):
            return np.asarray(function(np.array(z)), dtype=x.dtype)

        call = self.jax.pure_callback
        options = inspect.signature(call).parameters
        how = {"vmap_method": "sequential"} if "vmap_method" in options else {}
        return call(host, self.jax.ShapeDtypeStruct(shape, x.dtype), self.stop_gradient(x), **how)

    def add_at(self, out, i, j, w):
        """``out[i[k], j[k]] += w[k]`` for a dense plan ``out`` (n, m)."""
        return out.at[i, j].add(w)

    def scatter_add_2d(self, shape, i, j, w):
        n, m = shape[-2], shape[-1]
        w = self.jnp.broadcast_to(w, i.shape)
        i = i.astype(self.jnp.result_type(int))
        lin = (i * m + j).reshape(math.prod(i.shape[:-1]), i.shape[-1])
        flat = self.jnp.zeros((lin.shape[0], n * m), dtype=w.dtype)
        rows = self.jnp.arange(lin.shape[0])[:, None]
        flat = flat.at[rows, lin].add(w.reshape(lin.shape))
        return flat.reshape(shape)

    def scatter_add_rows(self, n_rows, idx, vals):
        """Rows ``out[r] = sum_{k : idx[k] = r} vals[k]``: idx (K,) int, vals (K, ...) -> (n_rows, ...). jit-safe."""
        out = self.jnp.zeros((n_rows,) + tuple(vals.shape[1:]), dtype=vals.dtype)
        return out.at[idx].add(vals)

    def to_numpy(self, x):
        if not self.is_concrete(x):
            raise ValueError("this function reads the values of its arrays: they cannot come from jax.jit, jax.vmap or "
                             "jax.grad; use a loop over the batch")
        return np.asarray(x)

    def rng_normal(self, rng, shape, like):
        """Standard normal samples of ``shape`` with ``like``'s dtype.

        ``rng`` must be a jax PRNG key (``jax.random.key(0)`` or
        ``jax.random.PRNGKey(0)``); a Python int is accepted as a seed. jax has
        no global RNG state, so ``None`` is an error.
        """
        return self.jax.random.normal(self._key(rng), tuple(shape), dtype=self.jnp.result_type(like, float))

    def draw_seed(self, rng) -> int:
        """A nonnegative integer below 2^63 drawn from the concrete key ``rng``, to seed a numpy generator."""
        with self.jax.ensure_compile_time_eval():
            bits = self.jax.random.bits(self._key(rng), (2,), dtype=np.uint32)
        if not self.is_concrete(bits):
            raise ValueError("random numbers drawn on the CPU need a concrete PRNG key: under jax.jit, sample outside "
                             "and pass theta, or use randomize='rotation' instead of scramble=True")
        high, low = (int(b) for b in np.asarray(bits))
        return ((high << 32) | low) & (2 ** 63 - 1)

    def _key(self, rng):
        """The PRNG key of an ``rng`` argument."""
        if rng is None:
            raise ValueError("the jax backend needs an explicit PRNG key: pass an integer, rng=0, or a key, "
                             "rng=jax.random.key(0)")
        if not isinstance(rng, (int, np.integer)) and not hasattr(rng, "shape"):
            raise TypeError(f"jax rng must be an int seed or a key of jax.random.key(seed), got {type(rng)!r}")
        if isinstance(rng, (int, np.integer)):
            high, low = divmod(int(rng), 2 ** 32)
            key = self.jax.random.fold_in(self.jax.random.key(low), STREAM)
            return self.jax.random.fold_in(key, high % 2 ** 32) if high else key
        if rng.shape == () and self.jnp.issubdtype(rng.dtype, self.jnp.integer):
            return self.jax.random.fold_in(self.jax.random.key(rng), STREAM)
        return rng

    def cholesky(self, x):
        """Lower triangular Cholesky factors (..., d, d)."""
        return self.jnp.linalg.cholesky(x)

    def eigh(self, x):
        """Eigenvalues (..., d) ascending and eigenvectors (..., d, d) of symmetric matrices."""
        w, v = self.jnp.linalg.eigh(x)
        return w, v

    def qr(self, x):
        """Reduced QR of the last two axes, (..., d, k) -> Q (..., d, k) with diag(R) >= 0."""
        q, r = self.jnp.linalg.qr(x, mode="reduced")
        d = self.jnp.diagonal(r, axis1=-2, axis2=-1)
        return q * self.jnp.where(d < 0, -1.0, 1.0).astype(q.dtype)[..., None, :]

    def atan2(self, y, x):
        return self.jnp.arctan2(y, x)

    def cos(self, x):
        return self.jnp.cos(x)

    def sin(self, x):
        return self.jnp.sin(x)

    def arccos(self, x):
        return self.jnp.arccos(x)

    def exp(self, x):
        return self.jnp.exp(x)

    def softmax(self, x):
        """Softmax over the last axis (differentiable)."""
        return self.jax.nn.softmax(x, axis=-1)

    def argmax(self, x):
        """Index of the first maximum over the last axis, shape (...,)."""
        return self.jnp.argmax(x, axis=-1)

    def take_rows(self, x, idx):
        """Rows of a 2D ``x`` (n, d) at integer ``idx`` (...,) -> (..., d)."""
        return self.jnp.take(x, idx, axis=0)

    def coalesce(self, key, w):
        """Sum ``w`` over equal integer keys (1D); returns (sorted unique keys, sums).

        Eager only: the output size is data dependent, so this fails under jit.
        """
        uniq, inv = self.jnp.unique(key.reshape(-1), return_inverse=True)
        out = self.jnp.zeros(uniq.shape[0], dtype=w.dtype).at[inv.reshape(-1)].add(w.reshape(-1))
        return uniq, out

    def conv2d(self, x, k, stride, dilation):
        """Grouped 2D convolution without padding: x (N, G, c, h, w), k (G, c', c, p, q) -> (N, G, c', h', w')."""
        N, G = x.shape[:2]
        y = self.jax.lax.conv_general_dilated(
            x.reshape((N, -1) + x.shape[-2:]), k.reshape((-1,) + k.shape[2:]), stride, "VALID",
            rhs_dilation=dilation, feature_group_count=G, dimension_numbers=("NCHW", "OIHW", "NCHW"),
            precision=self._precision())
        return y.reshape((N, G, -1) + y.shape[-2:])

    def conv2d_transpose(self, g, k, size, stride, dilation):
        """Adjoint of :meth:`conv2d` for one image per group: g (G, c', h', w'), k (G, c', c, p, q) -> (G, c, *size)."""
        reach = [e * (p - 1) for e, p in zip(dilation, k.shape[-2:])]
        pad = [(r, n - s * (h - 1) - 1) for r, n, s, h in zip(reach, size, stride, g.shape[-2:])]
        flipped = self.jnp.swapaxes(k[..., ::-1, ::-1], 1, 2)
        y = self.jax.lax.conv_general_dilated(
            g.reshape((1, -1) + g.shape[-2:]), flipped.reshape((-1,) + flipped.shape[2:]), (1, 1), pad,
            lhs_dilation=stride, rhs_dilation=dilation, feature_group_count=k.shape[0],
            dimension_numbers=("NCHW", "OIHW", "NCHW"), precision=self._precision())
        return y.reshape((k.shape[0], k.shape[2]) + tuple(size))

    def _precision(self):
        """Full precision, unless the user chose one: by default XLA rounds float32 products on GPUs to about 1e-3."""
        return self.jax.config.jax_default_matmul_precision or "highest"

    def matmul(self, *xs):
        """Matrix product ``x1 @ x2 @ ...`` in full precision."""
        return functools.reduce(functools.partial(self.jnp.matmul, precision=self._precision()), xs)

    def matrix_transpose(self, x):
        """Swap the last two axes, (..., p, q) -> (..., q, p)."""
        return self.jnp.swapaxes(x, -1, -2)

    def map_chunks(self, fn, x, size):
        """Concatenate ``fn`` over consecutive chunks of ``x`` along its first axis.

        ``x`` (L, ...) is split into chunks of ``size`` rows (the last one may be
        shorter); ``fn(chunk)`` returns an array (..., c) and the results are
        concatenated along their last axis. Only one chunk's intermediates are
        alive at a time: the full chunks run in
        ``jax.lax.map`` (a scan, so the chunk size is static and the program
        size does not grow with L) and the remainder in one extra call. ``fn``
        is wrapped in ``jax.checkpoint``, so the backward pass recomputes each
        chunk and its memory is bounded by one chunk too.
        """
        jnp = self.jnp
        L = x.shape[0]
        full = L // size
        f = self.jax.checkpoint(fn)
        out = []
        if full:
            ys = self.jax.lax.map(f, x[:full * size].reshape((full, size) + tuple(x.shape[1:])))
            ys = jnp.moveaxis(ys, 0, -2)
            out.append(ys.reshape(ys.shape[:-2] + (full * ys.shape[-1],)))
        if L % size:
            out.append(f(x[full * size:]))
        return out[0] if len(out) == 1 else jnp.concatenate(out, axis=-1)

    def ndtr(self, x):
        """Distribution function of the standard normal law."""
        return self.jax.scipy.special.ndtr(x)

    def log(self, x):
        """Natural log; log(0) = -inf."""
        return self.jnp.log(x)

    def log1p(self, x):
        """log(1 + x), precise for small x."""
        return self.jnp.log1p(x)

    def logsumexp(self, x):
        """log(sum(exp(x))) over the last axis; rows of -inf give -inf (differentiable)."""
        return self.jax.nn.logsumexp(x, axis=-1)

    def segment_logsumexp(self, n_rows, idx, x):
        """``out[r] = log(sum_{k : idx[k] = r} exp(x[k]))``: idx (K,) int, x (K,) -> (n_rows,). jit-safe.

        Max-shifted per row (the shift carries no gradient); rows without a
        finite entry give -inf, with zero gradient.
        """
        jnp = self.jnp
        m = jnp.full((n_rows,), -jnp.inf, dtype=x.dtype).at[idx].max(self.jax.lax.stop_gradient(x))
        m = jnp.where(jnp.isfinite(m), m, 0.0)
        s = jnp.zeros((n_rows,), dtype=x.dtype).at[idx].add(jnp.exp(x - m[idx]))
        pos = s > 0
        return jnp.where(pos, jnp.log(jnp.where(pos, s, 1.0)) + m, -jnp.inf)

    def amax(self, x):
        """Maximum over the last axis, shape (...,)."""
        return self.jnp.max(x, axis=-1)

    def finfo_tiny(self, x):
        """Smallest positive normal number of x's floating dtype, as a Python float (static)."""
        return float(self.jnp.finfo(x.dtype).tiny)


_PYTREES_REGISTERED = False
_LOCK = threading.Lock()


def _register_pytrees(jax):
    """Let solver results be returned from jit / vmap / grad (done once, also if several threads come here together)."""
    global _PYTREES_REGISTERED
    with _LOCK:
        if not _PYTREES_REGISTERED:
            _register_dataclasses(jax)
        _PYTREES_REGISTERED = True


def _register_dataclasses(jax):
    from ..solvers._common import Plan1D, Solve1DResult

    jax.tree_util.register_dataclass(Plan1D, data_fields=["i", "j", "w"], meta_fields=["n", "m"])
    jax.tree_util.register_dataclass(Solve1DResult, data_fields=["cost", "plan", "shift"], meta_fields=[])

    from ..gmm import OptimizedMixtureSlice
    from ..gromov import SlicedGromovResult
    from ..metric import SlicedResult
    from ..optimal import OptimizedSlices
    from ..plan import SlicedPlan
    from ..search import OptimizedLiftedSlice

    jax.tree_util.register_dataclass(SlicedPlan, meta_fields=["n", "m"],
                                     data_fields=["i", "j", "w", "theta", "slice_weights", "costs", "slices"])
    for result in (SlicedResult, OptimizedSlices, SlicedGromovResult, OptimizedLiftedSlice, OptimizedMixtureSlice):
        jax.tree_util.register_dataclass(result, data_fields=[f.name for f in fields(result)], meta_fields=[])
