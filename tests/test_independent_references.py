# SPDX-License-Identifier: MIT
"""Functions against slow calculations written from their definitions, with loops, linear programs and SciPy."""

import itertools
import math

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.spatial.distance import cdist

import sliced_transport as st

close = np.testing.assert_allclose


def _transport(C, a, b):
    """The optimal cost of a small linear program."""
    n, m = C.shape
    A = np.array([[float(i == k) for i in range(n) for _ in range(m)] for k in range(n)]
                 + [[float(j == k) for _ in range(n) for j in range(m)] for k in range(m)])
    out = linprog(C.ravel(), A_eq=A[:-1], b_eq=np.r_[a, b][:-1], method="highs")
    assert out.status == 0
    return out.fun


def _sphere(rng, n, d):
    X = rng.normal(size=(n, d)) + 0.5
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def _weights(rng, n):
    w = rng.random(n) + 0.05
    return w / w.sum()


def _stereographic(x, v, s):
    """The angle of x to the pole -s, over pi, along the direction of the part of x orthogonal to s."""
    side = x - (x @ s) * s
    return math.acos(-(x @ s)) / math.pi * (side / np.linalg.norm(side)) @ v


@pytest.mark.parametrize("p", [1, 1.5, 2, 3])
@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("d", [3, 5])
def test_stereographic_sliced_wasserstein(p, fixed, d):
    rng = np.random.default_rng([d, fixed, int(2 * p)])
    X, Y, a, b = _sphere(rng, 7, d), _sphere(rng, 5, d), _weights(rng, 7), _weights(rng, 5)
    frames = np.stack([np.linalg.qr(rng.normal(size=(d, 2)))[0] for _ in range(6)])
    pole = 3 * rng.normal(size=d) if fixed else None
    costs = []
    for v, s in frames.transpose(0, 2, 1):
        if fixed:
            s = pole / np.linalg.norm(pole)
            v = v - (v @ s) * s
            v = v / np.linalg.norm(v)
        u, w = ([_stereographic(z, v, s) for z in Z] for Z in (X, Y))
        costs.append(_transport(np.abs(np.subtract.outer(u, w)) ** p, a, b))
    theta = frames[..., 0] if fixed else frames
    close(st.stereographic_sliced_wasserstein(X, Y, a, b, p=p, pole=pole, theta=theta), np.mean(costs) ** (1 / p),
          rtol=1e-9)


@pytest.mark.parametrize("n", [1, 2, 3, 6])
@pytest.mark.parametrize("weighted", [False, True])
def test_semidiscrete_w2_uniform_circle(n, weighted):
    """Against 240 equally spaced points, whose distance to the uniform measure is 1 / (240 sqrt(12))."""
    rng = np.random.default_rng(n)
    u, a = rng.random(n), _weights(rng, n) if weighted else np.full(n, 1 / n)
    grid = (np.arange(240) + 0.5) / 240
    gap = np.abs(np.subtract.outer(u, grid))
    exact = _transport(np.minimum(gap, 1 - gap) ** 2, a, np.full(240, 1 / 240)) ** 0.5
    got = float(st.semidiscrete_w2_uniform_circle(u, a if weighted else None)) ** 0.5
    assert abs(got - exact) <= 1 / (240 * 12 ** 0.5) + 1e-9


def _xp(backend):
    if backend == "torch":
        return pytest.importorskip("torch").as_tensor
    if backend == "jax":
        pytest.importorskip("jax")
        from jax import numpy

        return numpy.asarray
    return np.asarray


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_quantile(backend):
    """The smallest point whose cumulative weight reaches the level; sums of 1/16 have no rounding."""
    xp, rng = _xp(backend), np.random.default_rng(0)
    for _ in range(12):
        x = rng.integers(-3, 4, size=6) / 2
        w = rng.multinomial(16, np.ones(6) / 6) / 16
        t = np.arange(1, 17) / 16
        slow = [min(z for z in x if w[x <= z].sum() >= level) for level in t]
        close(np.asarray(st.quantile(xp(x.astype(np.float32)), xp(t.astype(np.float32)), xp(w.astype(np.float32)))), slow)
        x = x[:4]
        slow = [min(z for z in x if (x <= z).mean() >= level) for level in t]
        close(np.asarray(st.quantile(xp(x.astype(np.float32)), xp(t.astype(np.float32)))), slow)


def test_encode_gaussians():
    rng = np.random.default_rng(0)
    m, B = rng.normal(size=(2, 4, 3)), rng.normal(size=(2, 4, 3, 3))
    S = B @ B.transpose(0, 1, 3, 2)
    P = st.encode_gaussians(m, S)
    assert P.shape == (2, 4, 12)
    for i, k in itertools.product(range(2), range(4)):
        close(P[i, k], [*m[i, k], *(S[i, k, r, c] for r in range(3) for c in range(3))])


def test_fourier_mean_embedding():
    rng = np.random.default_rng(0)
    X, Y, w, F = rng.normal(size=(5, 2)), rng.normal(size=(3, 2)) + 1, 2 * _weights(rng, 3), rng.normal(size=(40, 2))
    E = st.fourier_mean_embedding([X, Y], F, a=[None, w])
    for row, points, weights in ((E[0], X, np.full(5, 0.2)), (E[1], Y, w / 2)):
        slow = [sum(q * g(f @ x) for q, x in zip(weights, points)) / math.sqrt(40) for g in (math.cos, math.sin) for f in F]
        close(row, slow, atol=1e-12)
    many = st.fourier_mean_embedding([X, Y], rng.normal(size=(200_000, 2)) / 0.7, a=[None, w])
    k = [np.exp(-cdist(A, B, "sqeuclidean") / (2 * 0.7 ** 2)) for A, B in ((X, X), (Y, Y), (X, Y))]
    mmd2 = k[0].mean() + (w / 2) @ k[1] @ (w / 2) - 2 * (k[2] @ (w / 2)).mean()
    close(((many[0] - many[1]) ** 2).sum(), mmd2, rtol=0.02)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("d", [1, 3, 700])
def test_sqeuclidean_cost(backend, d):
    xp, rng = _xp(backend), np.random.default_rng(d)
    X, Y = rng.normal(size=(6, d)).astype(np.float32), rng.normal(size=(4, d)).astype(np.float32)
    close(np.asarray(st.sqeuclidean_cost(xp(X), xp(Y))), cdist(X, Y, "sqeuclidean"), rtol=1e-5)
    far = X + np.float32(1000)
    close(np.asarray(st.sqeuclidean_cost(xp(far), xp(far[:3]))), cdist(far, far[:3], "sqeuclidean"), rtol=1e-6)


def test_sqeuclidean_cost_in_blocks_and_its_gradient():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(2, 1500, 20))
    close(st.sqeuclidean_cost(X, Y), cdist(X, Y, "sqeuclidean"), rtol=1e-12)
    x, y, W = (torch.tensor(z) for z in (X[:5], Y[:4], rng.normal(size=(5, 4))))
    x.requires_grad_()
    grad, = torch.autograd.grad((W * st.sqeuclidean_cost(x, y)).sum(), x)
    close(grad, 2 * (W[..., None] * (x[:, None] - y[None])).sum(1).detach())
