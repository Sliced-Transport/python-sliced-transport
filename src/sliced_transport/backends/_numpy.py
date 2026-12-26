# SPDX-License-Identifier: MIT
"""NumPy backend: CPU, no autodiff."""

from __future__ import annotations

import datetime
import functools

import numpy as np

STREAM = 0x505354


def _seed_sequence(seed):
    """Seeds of the random numbers of an integer ``rng``.

    ``np.random.default_rng(0).normal(size=(n, d))`` and ``rng=0`` must not use the same numbers: the random directions
    would be the points themselves.
    """
    return np.random.SeedSequence([STREAM, int(seed)])


@functools.lru_cache(maxsize=256, typed=True)
def _mixed_seed(seed):
    """The integer below 2^64 that replaces an integer ``rng`` as a seed of PyTorch, see :func:`_seed_sequence`."""
    return int(_seed_sequence(int(seed) % 2 ** 64).generate_state(1, np.uint64)[0])


def _generator(rng):
    """The numpy generator of an ``rng`` argument (None: a fresh, unseeded one)."""
    if rng is None:
        return np.random.default_rng()
    if isinstance(rng, (int, np.integer)):
        return np.random.default_rng(_seed_sequence(rng))
    if not hasattr(rng, "standard_normal"):
        raise TypeError(f"numpy rng must be None, an int seed or a numpy Generator, got {type(rng)!r}")
    return rng


def host_generator(nx, rng):
    """The numpy generator of the random numbers drawn on the CPU, from an ``rng`` of the backend ``nx``."""
    if nx.name == "torch" if rng is None else not isinstance(rng, (int, np.integer, np.random.Generator)):
        rng = nx.draw_seed(nx.rng_stream(rng)())
    return _generator(rng)


def refuse_unsupported(x):
    """Refuse sparse arrays, and masked entries of an array or of the arrays in a list: NumPy would drop the mask."""
    parts = x if isinstance(x, (list, tuple)) else (x,)
    if any(isinstance(z, np.ma.MaskedArray) and np.ma.is_masked(z) for z in parts):
        raise ValueError("masked entries are not supported: remove the masked points (x.compressed() in one "
                         "dimension), or give them the weight 0 and any finite value with x.filled(0)")
    if hasattr(x, "todense"):
        raise TypeError("sparse arrays are not supported: pass a dense one, x.toarray() or x.todense()")


def as_numbers(x):
    """NumPy array of ``x`` for PyTorch and JAX, which refuse tables with several types and foreign byte orders."""
    x = NumpyBackend.asarray(x)
    if x.dtype.kind in "OSUTmM":
        x = NumpyBackend.to_float(x)
    return x if x.dtype.isnative else x.astype(x.dtype.newbyteorder("="))


class NumpyBackend:
    name = "numpy"

    @staticmethod
    def asarray(x, like=None):
        if type(x) is not np.ndarray:
            refuse_unsupported(x)
        return np.asarray(x)

    @staticmethod
    def is_floating(x):
        return np.issubdtype(x.dtype, np.floating)

    @staticmethod
    def to_float(x):
        dates = (np.datetime64, np.timedelta64, datetime.date, datetime.timedelta)
        if x.dtype.kind in "mM" or x.dtype == object and any(isinstance(z, dates) for z in x.flat):
            raise TypeError("dates and times must be converted to numbers first, for example to hours")
        if x.dtype.kind == "c":
            raise TypeError("complex numbers are not supported: pass the real and imaginary parts as two coordinates")
        try:
            return x.astype(np.float64)
        except (TypeError, ValueError):
            if x.ndim == 0:
                raise TypeError(f"expected an array of numbers, got {x.item()!r:.80}") from None
            raise TypeError(f"the values must be numbers, got an array of dtype {x.dtype} with other values. For "
                            "a pandas table with pd.NA, use df.to_numpy(float, na_value=np.nan), then remove or fill "
                            "the missing rows") from None

    @staticmethod
    def single(x):
        """x in float32."""
        return x.astype(np.float32)

    @staticmethod
    def acc_dtype(x):
        return np.float64

    @staticmethod
    def astype(x, dtype):
        return x.astype(dtype, copy=False)

    @staticmethod
    def dtype(x):
        return x.dtype

    @staticmethod
    def int_dtype(bits):
        """Integer dtype with ``bits`` (32 or 64) bits."""
        return {32: np.int32, 64: np.int64}[int(bits)]

    @staticmethod
    def sort(x):
        """Stable sort over the last axis: (values, indices), ties ordered by index.

        Uses NumPy's (SIMD) quicksort, several times faster than the stable
        timsort, and then restores stability exactly: runs of equal values
        (including NaN runs, which sort last) are ordered by original index with
        one integer sort of ``run_id * n + index``. Run ids increase along the
        sorted axis, so this only permutes entries within each run.
        """
        n = x.shape[-1]
        idx = np.argsort(x, axis=-1)
        xs = np.take_along_axis(x, idx, axis=-1)
        if n < 2:
            return xs, idx
        tie = xs[..., 1:] == xs[..., :-1]
        if np.issubdtype(xs.dtype, np.inexact) and np.isnan(xs[..., -1]).any():
            nan = np.isnan(xs)
            tie |= nan[..., 1:] & nan[..., :-1]
        if tie.any():
            run = np.zeros(idx.shape, dtype=np.int64)
            np.cumsum(~tie, axis=-1, out=run[..., 1:])
            run *= n
            key = run + idx
            key.sort(axis=-1)
            idx = key - run
            xs = np.take_along_axis(x, idx, axis=-1)
        return xs, idx

    @staticmethod
    def sort_values(x):
        """Sorted values over the last axis, without the indices (several times faster than :meth:`sort`)."""
        return np.sort(x, axis=-1)

    @staticmethod
    def argsort(x):
        return np.argsort(x, axis=-1, kind="stable")

    @staticmethod
    def take(x, idx):
        batch = np.broadcast_shapes(x.shape[:-1], idx.shape[:-1])
        x = np.broadcast_to(x, batch + x.shape[-1:])
        idx = np.broadcast_to(idx, batch + idx.shape[-1:])
        return np.take_along_axis(x, idx, axis=-1)

    @staticmethod
    def uniform_levels(n, dtype, like):
        """The levels k / n, k = 1..n, on the device of ``like``: each one is rounded once, in every library."""
        return np.arange(1, n + 1, dtype=dtype) / np.asarray(n, dtype)

    @staticmethod
    def cumsum(x):
        return np.cumsum(x, axis=-1)

    cumsum_weights = cumsum

    @staticmethod
    def concat(xs):
        return np.concatenate(xs, axis=-1)

    @staticmethod
    def concat_rows(xs):
        """Concatenate along the first axis."""
        return np.concatenate(xs, axis=0)

    @staticmethod
    def rng_stream(rng):
        """``next_rng()`` giving the rng of successive independent draws (an int seed is expanded once)."""
        rng = _generator(rng)
        return lambda: rng

    @staticmethod
    def clip_max(x, hi):
        return np.minimum(x, hi)

    @staticmethod
    def sum(x):
        return np.sum(x, axis=-1)

    @staticmethod
    def mean(x):
        return np.mean(x, axis=-1)

    @staticmethod
    def broadcast_to(x, shape):
        return np.broadcast_to(x, shape)

    @staticmethod
    def full(shape, value, like):
        return np.full(shape, value, dtype=like.dtype)

    @staticmethod
    def zeros(shape, like):
        return np.zeros(shape, dtype=like.dtype)

    @staticmethod
    def stop_gradient(x):
        return x

    @staticmethod
    def tracks_gradient(x):
        """Whether a derivative with respect to ``x`` may be asked for."""
        return False

    @staticmethod
    def searchsorted(sorted_seq, values, side="left"):
        """Batched searchsorted over the last axis.

        ``side="left"`` counts #{i : s[..., i] < v[..., k]}, ``side="right"``
        counts #{i : s[..., i] <= v[..., k]}. A single (unbatched) sequence uses
        ``np.searchsorted`` directly. Batches of long rows loop over rows with
        ``np.searchsorted`` (faster than the merge below for k >= 32; 2x at k = 1e4);
        many short rows are handled without a Python loop by a per-row stable
        merge: for ``side="left"`` values are placed *before* the sequence in
        the concatenation, so a value tied with sequence entries sorts ahead of
        them and the number of sequence entries preceding it is exactly the
        insertion index (``side="right"``: values placed after the sequence).
        """
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        s = np.asarray(sorted_seq)
        v = np.asarray(values)
        n, k = s.shape[-1], v.shape[-1]
        batch = np.broadcast_shapes(s.shape[:-1], v.shape[:-1])
        if s.size == n:
            out = np.searchsorted(s.reshape(n), v, side=side)
            return np.broadcast_to(out, batch + (k,)).astype(np.int64, copy=False)
        rows = int(np.prod(batch, dtype=np.int64))
        s = np.broadcast_to(s, batch + (n,)).reshape(rows, n)
        v = np.broadcast_to(v, batch + (k,)).reshape(rows, k)
        out = np.empty((rows, k), dtype=np.int64)
        if k >= 32 or rows <= 4 or n >= 150:
            for r in range(rows):
                out[r] = np.searchsorted(s[r], v[r], side=side)
            return out.reshape(batch + (k,))
        dt = np.result_type(s, v)
        s, v = s.astype(dt, copy=False), v.astype(dt, copy=False)
        c = np.concatenate([v, s] if side == "left" else [s, v], axis=-1)
        order = np.argsort(c, axis=-1, kind="stable")
        is_s = order >= k if side == "left" else order < n
        before = np.cumsum(is_s, axis=-1, dtype=np.int64) - is_s
        r, p = np.nonzero(~is_s)
        pos = order[r, p] if side == "left" else order[r, p] - n
        out[r, pos] = before[r, p]
        return out.reshape(batch + (k,))

    @staticmethod
    def merge_ranks(ca, cb):
        """Cross ranks of two sorted sequences with equal batch shape.

        Returns ``(#{j : cb_j < ca_i}, #{i : ca_i <= cb_j})``: for each entry, the
        number of entries of the other sequence before it in the stable merge of
        ``concat([ca, cb])`` (a-entries first on ties). One row uses two
        ``np.searchsorted`` calls; batches use one stable argsort of the
        concatenation (timsort merges the two sorted runs in linear time).
        """
        n, m = ca.shape[-1], cb.shape[-1]
        batch = ca.shape[:-1]
        rows = int(np.prod(batch, dtype=np.int64))
        if rows == 1:
            a1, b1 = ca.reshape(n), cb.reshape(m)
            return (np.searchsorted(b1, a1, side="left").reshape(ca.shape),
                    np.searchsorted(a1, b1, side="right").reshape(cb.shape))
        order = np.argsort(np.concatenate([ca, cb], axis=-1).reshape(rows, n + m), axis=-1, kind="stable")
        from_a = order < n
        pos_a = np.nonzero(from_a)[1].reshape(rows, n)
        pos_b = np.nonzero(~from_a)[1].reshape(rows, m)
        kb_a = pos_a - np.arange(n)
        ka_b = pos_b - np.arange(m)
        return kb_a.reshape(batch + (n,)), ka_b.reshape(batch + (m,))

    @staticmethod
    def where(cond, x, y):
        return np.where(cond, x, y)[()]

    @staticmethod
    def floor(x):
        return np.floor(x)

    @staticmethod
    def abs(x):
        return np.abs(x)

    @staticmethod
    def fori_loop(n, body, init, reused=False):
        """``for i in range(n): state = body(i, state)`` (jax.lax.fori_loop semantics). ``reused`` is for JAX."""
        state = init
        for i in range(n):
            state = body(i, state)
        return state

    @staticmethod
    def finfo_eps(x):
        """Machine epsilon of x's floating dtype, as a Python float (static)."""
        return float(np.finfo(x.dtype).eps)

    @staticmethod
    def argmin(x):
        """Index of the first minimum over the last axis, shape (...,)."""
        return np.argmin(x, axis=-1)

    @staticmethod
    def maximum(x, y):
        return np.maximum(x, y)

    @staticmethod
    def is_concrete(x):
        return True

    @staticmethod
    def static_shapes(x):
        return False

    @staticmethod
    def on_host(x):
        return True

    @staticmethod
    def can_check(x):
        return True

    @staticmethod
    def add_at(out, i, j, w):
        """``out[i[k], j[k]] += w[k]`` for a dense plan ``out`` (n, m), in place."""
        np.add.at(out.reshape(-1), i.astype(np.int64) * out.shape[1] + j, w)
        return out

    @staticmethod
    def scatter_add_2d(shape, i, j, w):
        """Dense (..., n, m) array with w[..., k] added at (i[..., k], j[..., k]).

        All batch rows are handled at once: indices are linearized into the
        flattened output (row offset + i * m + j, in int64) and accumulated with
        a single ``np.bincount`` (float64 accumulation, cast back to w's dtype).
        """
        shape = tuple(shape)
        n, m = shape[-2], shape[-1]
        w = np.asarray(w)
        i, j = np.asarray(i), np.asarray(j)
        batch = shape[:-2]
        K = np.broadcast_shapes(i.shape, j.shape, w.shape)[-1]
        i, j, w = (np.broadcast_to(x, batch + (K,)) for x in (i, j, w))
        if i.size and (i.min() < 0 or i.max() >= n or j.min() < 0 or j.max() >= m):
            raise IndexError(f"plan indices out of range for shape {shape}")
        rows = int(np.prod(batch, dtype=np.int64))
        offset = np.arange(rows, dtype=np.int64)[:, None] * (n * m)
        lin = offset + i.reshape(rows, K).astype(np.int64) * m + j.reshape(rows, K)
        out = np.bincount(lin.ravel(), weights=w.reshape(-1), minlength=rows * n * m)
        return out.astype(w.dtype, copy=False).reshape(shape)

    @staticmethod
    def scatter_add_rows(n_rows, idx, vals):
        """Rows ``out[r] = sum_{k : idx[k] = r} vals[k]``: idx (K,) int, vals (K, ...) -> (n_rows, ...).

        One ``np.bincount`` (float64 accumulation) for 1D values, ``np.add.at``
        otherwise. Indices must lie in ``[0, n_rows)``.
        """
        vals = np.asarray(vals)
        idx = np.asarray(idx).astype(np.intp, copy=False)
        if vals.ndim == 1:
            out = np.bincount(idx, weights=vals, minlength=n_rows)
            if out.shape[0] != n_rows:
                raise IndexError(f"row indices out of range for {n_rows} rows")
            return out.astype(vals.dtype, copy=False)
        if vals.ndim == 2 and vals.shape[1] <= 16:
            return np.stack([NumpyBackend.scatter_add_rows(n_rows, idx, c) for c in vals.T], axis=1)
        from scipy.sparse import csr_matrix

        K = len(idx)
        pick = csr_matrix((np.ones(K, vals.dtype), (idx, np.arange(K))), shape=(n_rows, K))
        return (pick @ vals.reshape(K, -1)).reshape((n_rows,) + vals.shape[1:])

    @staticmethod
    def to_numpy(x):
        return np.asarray(x)

    @staticmethod
    def rng_normal(rng, shape, like):
        """Standard normal samples of ``shape`` with ``like``'s dtype.

        ``rng`` is None (fresh, unseeded generator), an int seed, or a
        ``np.random.Generator`` / ``np.random.RandomState``.
        """
        dtype = np.asarray(like).dtype
        return np.asarray(_generator(rng).standard_normal(tuple(shape))).astype(
            np.result_type(dtype if dtype.kind == "f" else np.float64), copy=False)

    @staticmethod
    def draw_seed(rng) -> int:
        """A nonnegative integer below 2^63 drawn from ``rng``, to seed a numpy generator."""
        rng = _generator(rng)
        return int(rng.integers(2 ** 63 - 1) if hasattr(rng, "integers") else rng.randint(0, 2 ** 31 - 1))

    @staticmethod
    def conv2d(x, k, stride, dilation):
        """Grouped 2D convolution without padding: x (N, G, c, h, w), k (G, c', c, p, q) -> (N, G, c', h', w')."""
        (p, q), (s, t), (e, f) = k.shape[-2:], stride, dilation
        h, w = (x.shape[-2] - e * (p - 1) - 1) // s + 1, (x.shape[-1] - f * (q - 1) - 1) // t + 1
        out = np.zeros(x.shape[:2] + (k.shape[1], h, w), dtype=x.dtype)
        for i in range(p):
            for j in range(q):
                part = x[..., e * i:e * i + s * (h - 1) + 1:s, f * j:f * j + t * (w - 1) + 1:t]
                out += np.einsum("ngchw,goc->ngohw", part, k[..., i, j], optimize=True)
        return out

    @staticmethod
    def conv2d_transpose(g, k, size, stride, dilation):
        """Adjoint of :meth:`conv2d` for one image per group: g (G, c', h', w'), k (G, c', c, p, q) -> (G, c, *size)."""
        (p, q), (s, t), (e, f), (h, w) = k.shape[-2:], stride, dilation, g.shape[-2:]
        out = np.zeros((k.shape[0], k.shape[2]) + tuple(size), dtype=g.dtype)
        for i in range(p):
            for j in range(q):
                out[..., e * i:e * i + s * (h - 1) + 1:s, f * j:f * j + t * (w - 1) + 1:t] += np.einsum(
                    "gohw,goc->gchw", g, k[..., i, j], optimize=True)
        return out

    @staticmethod
    def cholesky(x):
        """Lower triangular Cholesky factors (..., d, d)."""
        return np.linalg.cholesky(x)

    @staticmethod
    def eigh(x):
        """Eigenvalues (..., d) ascending and eigenvectors (..., d, d) of symmetric matrices."""
        w, v = np.linalg.eigh(x)
        return w, v

    @staticmethod
    def qr(x):
        """Reduced QR of the last two axes, (..., d, k) -> Q (..., d, k) with diag(R) >= 0.

        The sign normalization makes Q unique (and Haar-distributed for
        Gaussian input), so all backends return the same frame.
        """
        q, r = np.linalg.qr(x, mode="reduced")
        s = np.where(np.diagonal(r, axis1=-2, axis2=-1) < 0, -1.0, 1.0).astype(q.dtype)
        return q * s[..., None, :]

    @staticmethod
    def atan2(y, x):
        return np.arctan2(y, x)

    @staticmethod
    def cos(x):
        return np.cos(x)

    @staticmethod
    def sin(x):
        return np.sin(x)

    @staticmethod
    def arccos(x):
        return np.arccos(x)

    @staticmethod
    def exp(x):
        return np.exp(x)

    @staticmethod
    def softmax(x):
        """Softmax over the last axis (max-shifted)."""
        with np.errstate(under="ignore"):
            e = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return e / np.sum(e, axis=-1, keepdims=True)

    @staticmethod
    def argmax(x):
        """Index of the first maximum over the last axis, shape (...,)."""
        return np.argmax(x, axis=-1)

    @staticmethod
    def take_rows(x, idx):
        """Rows of a 2D ``x`` (n, d) at integer ``idx`` (...,) -> (..., d)."""
        return np.take(x, idx, axis=0)

    @staticmethod
    def coalesce(key, w):
        """Sum ``w`` over equal integer keys (1D); returns (sorted unique keys, sums).

        Not jit-safe (data-dependent output size).
        """
        uniq, inv = np.unique(np.asarray(key), return_inverse=True)
        out = np.bincount(inv.reshape(-1), weights=np.asarray(w), minlength=uniq.shape[0])
        return uniq, out.astype(np.asarray(w).dtype, copy=False)

    @staticmethod
    def matmul(*xs):
        """Matrix product ``x1 @ x2 @ ...``."""
        return functools.reduce(np.matmul, xs)

    @staticmethod
    def matrix_transpose(x):
        """Swap the last two axes, (..., p, q) -> (..., q, p) (a view)."""
        return np.swapaxes(x, -1, -2)

    @staticmethod
    def map_chunks(fn, x, size):
        """Concatenate ``fn`` over consecutive chunks of ``x`` along its first axis.

        ``x`` (L, ...) is split into chunks of ``size`` rows (the last one may be
        shorter); ``fn(chunk)`` returns an array (..., c) and the results are
        concatenated along their last axis. Only one chunk's intermediates are
        alive at a time.
        """
        L = x.shape[0]
        return np.concatenate([fn(x[s:s + size]) for s in range(0, L, size)], axis=-1)

    @staticmethod
    def ndtr(x):
        """Distribution function of the standard normal law."""
        from scipy.special import ndtr

        return ndtr(x)

    @staticmethod
    def log(x):
        """Natural log; log(0) = -inf without a warning."""
        with np.errstate(divide="ignore"):
            return np.log(x)

    @staticmethod
    def log1p(x):
        """log(1 + x), precise for small x."""
        return np.log1p(x)

    @staticmethod
    def logsumexp(x):
        """log(sum(exp(x))) over the last axis (max-shifted); rows of -inf give -inf."""
        m = np.max(x, axis=-1, keepdims=True)
        m = np.where(np.isfinite(m), m, 0.0)
        with np.errstate(divide="ignore", under="ignore"):
            return np.log(np.sum(np.exp(x - m), axis=-1)) + m[..., 0]

    @staticmethod
    def segment_logsumexp(n_rows, idx, x):
        """``out[r] = log(sum_{k : idx[k] = r} exp(x[k]))``: idx (K,) int, x (K,) -> (n_rows,).

        Max-shifted per row; rows without a finite entry give -inf.
        """
        x = np.asarray(x)
        idx = np.asarray(idx).astype(np.intp, copy=False)
        m = np.full(n_rows, -np.inf, dtype=x.dtype)
        np.maximum.at(m, idx, x)
        m = np.where(np.isfinite(m), m, 0.0)
        with np.errstate(divide="ignore", under="ignore"):
            s = np.bincount(idx, weights=np.exp(x - m[idx]), minlength=n_rows)
            return (np.log(s) + m).astype(x.dtype, copy=False)

    @staticmethod
    def amax(x):
        """Maximum over the last axis, shape (...,)."""
        return np.max(x, axis=-1)

    @staticmethod
    def finfo_tiny(x):
        """Smallest positive normal number of x's floating dtype, as a Python float (static)."""
        return float(np.finfo(x.dtype).tiny)
