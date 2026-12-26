# SPDX-License-Identifier: MIT
"""Learned slicers: valid plans, lower costs, new pairs, and the same plans in every library."""

import pickle

import numpy as np
import pytest

import sliced_transport as st

ot = pytest.importorskip("ot")
torch = pytest.importorskip("torch")


def pair(seed=0, n=60, m=60):
    """Four blobs to one ring: no line gives a good order."""
    rng = np.random.default_rng(seed)
    corner = np.array([[4.0, 0], [0, 4], [-4, 0], [0, -4]])[rng.integers(0, 4, n)]
    t = 2 * np.pi * rng.random(m)
    return corner + 0.2 * rng.normal(size=(n, 2)), 2 * np.c_[np.cos(t), np.sin(t)] + 0.1 * rng.normal(size=(m, 2))


def test_network_beats_the_best_line_and_bounds_ot():
    X, Y = pair()
    slicer = st.LearnedSlicer().fit([(X, Y)], n_steps=400)
    exact, line = ot.emd2([], [], ot.dist(X, Y)), float(st.optimize_lifted_slice(X, Y, rng=0).value)
    cost = float(slicer.transport_cost(X, Y))
    assert exact <= cost < exact + 0.6 * (line - exact)
    assert slicer.history[0] > slicer.history.min() and abs(slicer.history.min() - cost) < 1e-3 * cost
    P = slicer.plan(X, Y).to_dense()
    np.testing.assert_allclose(cost, (P * ot.dist(X, Y)).sum())


def test_linear_slicer_is_a_slice():
    rng = np.random.default_rng(1)
    X, Y = rng.normal(size=(50, 3)) * [3, 1, 1], rng.normal(size=(50, 3)) * [3, 1, 1] + 1
    slicer = st.LearnedSlicer("linear").fit([(X, Y)], n_steps=200)
    theta = slicer.network.linear.weight.detach().numpy()
    theta = theta / np.linalg.norm(theta)
    np.testing.assert_allclose(slicer.transport_cost(X, Y),
                               st.min_swgg(X, Y, theta=theta) ** 2, rtol=1e-6)
    assert float(slicer.transport_cost(X, Y)) <= 1.1 * float(st.optimize_lifted_slice(X, Y, rng=0).value)


def test_one_slicer_for_new_pairs_then_continue():
    train, new = [pair(s) for s in range(6)], [pair(s) for s in range(20, 26)]
    slicer = st.LearnedSlicer().fit(train, n_steps=500)
    lines = np.mean([st.optimize_lifted_slice(X, Y, rng=0, n_steps=10).value for X, Y in new])
    assert np.mean([slicer.transport_cost(X, Y) for X, Y in new]) < lines
    before = slicer.history.min()
    slicer.fit(train, n_steps=100, noise=(0.1, 0.05))
    np.testing.assert_allclose(slicer.history[0], before)
    assert slicer.history.min() <= before


@pytest.mark.parametrize("batch_size", [None, 20])
def test_weights_sizes_and_batches(batch_size):
    X, Y = pair(n=50, m=35)
    rng = np.random.default_rng(0)
    a, b = rng.random(50), 3 * rng.dirichlet(np.ones(35))
    slicer = st.LearnedSlicer(hidden=(16,)).fit([(X, Y, a, b), (X, Y)], n_steps=60, batch_size=batch_size)
    P = slicer.plan(X, Y, a / a.sum(), b / 3).to_dense()
    np.testing.assert_allclose(P.sum(1), a / a.sum())
    np.testing.assert_allclose(P.sum(0), b / 3)


def test_every_library_and_the_gradient():
    X, Y = pair()
    slicer = st.LearnedSlicer(hidden=(8,)).fit([(X, Y)], n_steps=20)
    P = slicer.plan(X, Y).to_dense()
    x = torch.tensor(X, requires_grad=True)
    np.testing.assert_allclose(slicer.plan(x, torch.tensor(Y)).to_dense(), P)
    slicer.transport_cost(x, torch.tensor(Y)).backward()
    np.testing.assert_allclose(x.grad, 2 * (X / 60 - P @ Y), atol=1e-12)
    jnp = pytest.importorskip("jax.numpy")
    dense = slicer.plan(jnp.asarray(X, "float32"), jnp.asarray(Y, "float32")).to_dense()
    np.testing.assert_allclose(dense, P, atol=1e-6)
    jax = pytest.importorskip("jax")
    xj, yj = jnp.asarray(X, "float32"), jnp.asarray(Y, "float32")
    for grad in (jax.grad(slicer.transport_cost), jax.jit(jax.grad(slicer.transport_cost))):
        np.testing.assert_allclose(grad(xj, yj), x.grad, atol=1e-5)
    again = st.LearnedSlicer(hidden=(8,)).fit([(torch.tensor(X), torch.tensor(Y))], n_steps=20)
    np.testing.assert_allclose(again.values(X), slicer.values(X))


def test_own_network_and_ground_cost():
    X, Y = (z / np.linalg.norm(z, axis=1, keepdims=True) for z in np.random.default_rng(0).normal(size=(2, 40, 3)))
    net = torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
    slicer = st.LearnedSlicer(net, ground_cost="sphere_geodesic").fit([(X, Y)], n_steps=100)
    C = np.arccos(np.clip(X @ Y.T, -1, 1)) ** 2
    cost = float(slicer.transport_cost(X, Y))
    np.testing.assert_allclose(cost, (slicer.plan(X, Y).to_dense() * C).sum(), rtol=1e-6)
    assert ot.emd2([], [], C) <= cost <= slicer.history[0] * (1 + 1e-6)


X, Y = pair(n=10, m=10)


@pytest.mark.parametrize("call, error, match", [
    (lambda: st.LearnedSlicer("cnn"), ValueError, "network must be"),
    (lambda: st.LearnedSlicer(torch.nn.Linear), TypeError, "Module object"),
    (lambda: st.LearnedSlicer().plan(X, Y), ValueError, "call fit first"),
    (lambda: st.LearnedSlicer().fit([]), ValueError, "at least one pair"),
    (lambda: st.LearnedSlicer().fit((X, Y)), TypeError, "list of"),
    (lambda: st.LearnedSlicer().fit([(X, Y)], n_steps=0), ValueError, "n_steps >= 1"),
    (lambda: st.LearnedSlicer().fit([(X, Y), (X[:, :1], Y[:, :1])]), ValueError, "same dimension"),
    (lambda: st.LearnedSlicer(torch.nn.Linear(2, 2)).fit([(X, Y)]), ValueError, "one value per point"),
    (lambda: st.LearnedSlicer("linear").fit([(X, Y)], n_steps=1).values(X[:, :1]), ValueError, "must have shape"),
])
def test_errors(call, error, match):
    with pytest.raises(error, match=match):
        call()


@pytest.mark.parametrize("network", ["mlp", "linear"])
def test_save(network):
    slicer = st.LearnedSlicer(network, hidden=(8,)).fit([(X, Y)], n_steps=5)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(slicer)).values(X), slicer.values(X))


def test_evaluation_mode():
    net = torch.nn.Sequential(torch.nn.Linear(2, 16), torch.nn.BatchNorm1d(16), torch.nn.Dropout(0.5), torch.nn.Linear(16, 1))
    slicer = st.LearnedSlicer(net).fit([(X, Y)], n_steps=5)
    np.testing.assert_allclose(slicer.values(X)[:3], slicer.values(X[:3]), atol=1e-12)


def test_refit_with_another_precision():
    slicer = st.LearnedSlicer("linear").fit([(X.astype(np.float32), Y.astype(np.float32))], n_steps=5)
    assert slicer.fit([(X, Y)], n_steps=5).values(X).dtype == np.float64


def test_autocast():
    x, y = X.astype(np.float32), Y.astype(np.float32)
    plain = st.LearnedSlicer(hidden=(8,)).fit([(x, y)], n_steps=5)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        slicer = st.LearnedSlicer(hidden=(8,)).fit([(x, y)], n_steps=5)
        np.testing.assert_array_equal(slicer.values(x), plain.values(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_default_device():
    x, y = torch.tensor(X), torch.tensor(Y)
    plain = [st.LearnedSlicer(hidden=(8,)).fit([(x, y)], n_steps=3).values(x),
             st.nonlinear.nonlinear_osw(x, y, max_iter=5).value]
    torch.set_default_device("cuda")
    try:
        moved = [st.LearnedSlicer(hidden=(8,)).fit([(x, y)], n_steps=3).values(x),
                 st.nonlinear.nonlinear_osw(x, y, max_iter=5).value]
    finally:
        torch.set_default_device(None)
    for u, v in zip(plain, moved):
        assert v.device.type == "cpu"
        np.testing.assert_allclose(v.detach().numpy(), u.detach().numpy(), rtol=1e-6)


@pytest.mark.parametrize("model", ["net", "dist"])
def test_default_type(model):
    x, y = torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)

    def run():
        return (st.LearnedSlicer(hidden=(8,)).fit([(x, y)], n_steps=3).values(x),
                st.nonlinear.nonlinear_osw(x, y, max_iter=5, model=model, rng=0).value)

    plain = run()
    torch.set_default_dtype(torch.float64)
    try:
        other = run()
    finally:
        torch.set_default_dtype(torch.float32)
    for u, v in zip(plain, other):
        assert v.dtype == torch.float32
        np.testing.assert_allclose(v.detach().numpy(), u.detach().numpy(), rtol=1e-4)


def test_arrays_in_the_other_byte_order():
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(20, 2)), rng.normal(size=(20, 2)) + 1
    slicer = st.LearnedSlicer("linear", rng=0).fit([(X.astype(">f8"), Y)], n_steps=3)
    assert np.isclose(slicer.transport_cost(X.astype(">f8"), Y), slicer.transport_cost(X, Y))


@pytest.mark.parametrize("batch_size", [None, 20])
def test_a_far_point_without_weight_does_not_change_the_fit(batch_size):
    X, Y = pair()
    far, weights = np.vstack([X, np.full((1, X.shape[1]), 1e4)]), np.append(np.ones(len(X)), 0)
    fits = [st.LearnedSlicer("linear", rng=0).fit([data], n_steps=20, batch_size=batch_size)
            for data in ((X, Y, np.ones(len(X)), None), (far, Y, weights, None))]
    np.testing.assert_allclose(*(slicer.values(X) for slicer in fits), rtol=1e-10)


def test_fit_leaves_no_gradients_in_the_network():
    torch = pytest.importorskip("torch")
    net = torch.nn.Linear(3, 1)
    X = torch.randn(20, 3, generator=torch.Generator().manual_seed(0))
    st.LearnedSlicer(net).fit([(X, X + 1)], n_steps=3)
    assert all(p.grad is None for p in net.parameters())
