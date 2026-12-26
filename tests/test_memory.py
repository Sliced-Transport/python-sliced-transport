# SPDX-License-Identifier: MIT
"""Memory that must not grow with the batch or the dimension, and the fast paths that must change no result."""

import tracemalloc

import numpy as np
import pytest

import sliced_transport as st
from sliced_transport.solvers import _common


def test_a_stream_does_not_keep_the_batches():
    stream = st.SlicedStream(2, n_projections=4, rng=0)
    stream.update(np.random.default_rng(0).normal(size=(20_001, 2)))
    kept = [block for level in stream.summary.levels for block in level]
    assert sum((x if x.base is None else x.base).nbytes for x in kept) < 20_000 * 4 * 8 / 4


@pytest.mark.parametrize("d", [3, 40])
def test_barycentric_maps_by_blocks(monkeypatch, d):
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(30, d)), rng.normal(size=(20, d))
    whole = st.sliced_barycentric(X, Y, rng=0)
    monkeypatch.setattr(_common, "_GATHERED", 7 * d)
    np.testing.assert_allclose(st.sliced_barycentric(X, Y, rng=0), whole, atol=1e-13)
    P = st.sliced_plan(X, Y, rng=0).to_dense()
    np.testing.assert_allclose(whole, P @ Y / P.sum(1, keepdims=True), atol=1e-12)


def test_fast_sort_keeps_derivatives():
    torch = pytest.importorskip("torch")
    from sliced_transport.backends import get_backend

    x = torch.tensor([[3.0, 1.0, 2.0]], dtype=torch.float64)
    nx = get_backend(x)
    want, order = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64), [1, 2, 0]
    assert torch.equal(nx.sort_values(x), want) and torch.equal(x[0, 0], torch.tensor(3.0, dtype=torch.float64))
    y = x.clone().requires_grad_()
    (nx.sort_values(y) * want).sum().backward()
    assert y.grad[0, order].tolist() == [1.0, 2.0, 3.0]
    _, tangent = torch.func.jvp(nx.sort_values, (x,), (want,))
    assert torch.equal(tangent, want[:, order])
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(x, want)
        assert torch.equal(torch.autograd.forward_ad.unpack_dual(nx.sort_values(dual)).tangent, want[:, order])
    assert torch.equal(torch.func.vmap(nx.sort_values)(torch.stack([x, x]))[1], want)
    with torch.no_grad():
        assert torch.equal(nx.sort_values(y), want)
    assert nx.sort_values(x.half()).dtype == torch.float16


def test_multimarginal_keeps_one_quantile_function_at_a_time():
    """The memory grows with the number of measures, not with its square."""
    rng = np.random.default_rng(0)
    Xs = [rng.normal(size=(200 + k, 2)) for k in range(24)]
    st.sliced_multimarginal_wasserstein(Xs[:2], n_projections=8, rng=0)
    tracemalloc.start()
    st.sliced_multimarginal_wasserstein(Xs, n_projections=8, rng=0)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 0.5 * len(Xs) * sum(map(len, Xs)) * 8 * 8


@pytest.mark.parametrize("p", [1, 2])
def test_chunks_bound_the_backward_pass_of_the_cdf_distance(p):
    torch = pytest.importorskip("torch")
    Y, saved, grads = torch.randn(300, 3, dtype=torch.float64), [], []
    for chunk_size in (None, 5):
        X = (Y[:250] + 1).requires_grad_()
        sizes = []
        with torch.autograd.graph.saved_tensors_hooks(lambda x: sizes.append(x.numel()) or x, lambda x: x):
            value = st.cdf_sliced_wasserstein(X, Y, p=p, n_projections=100, rng=0, smoothing=0.5,
                                               chunk_size=chunk_size)
        saved.append(sum(sizes))
        grads.append(torch.autograd.grad(value, X)[0])
    assert saved[1] < saved[0] / 4
    torch.testing.assert_close(*grads)
