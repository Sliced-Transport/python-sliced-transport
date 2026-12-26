# SPDX-License-Identifier: MIT
"""Sliced multi-marginal Wasserstein: exact linear programs, the identity with pairs of measures, backends, gradients."""

import numpy as np
import pytest
from scipy.optimize import linprog

import sliced_transport as st

NUMPY_1 = np.__version__.startswith("1.")

try:
    import jax

    jax.config.update("jax_enable_x64", True)
except ImportError:
    pass

W = np.array([0.5, 0.3, 0.2])
THETA = st.SphereIID().sample(20, 3, rng=0, like=np.zeros(1))


def clouds(seed=0, sizes=(12, 9, 15)):
    rng = np.random.default_rng(seed)
    Xs = [rng.normal(size=(n, 3)) + k for k, n in enumerate(sizes)]
    return Xs, [rng.dirichlet(np.ones(n)) for n in sizes]


def from_pairs(Xs, a, share, **kw):
    D = st.pairwise_sliced_wasserstein(Xs, a=a, **kw)
    return np.sqrt(share @ D**2 @ share / 2)


def test_one_dimension_matches_the_linear_program():
    rng = np.random.default_rng(1)
    sizes = (4, 3, 5)
    xs, a = [rng.normal(size=n) for n in sizes], [rng.dirichlet(np.ones(n)) for n in sizes]
    grid = np.stack(np.meshgrid(*xs, indexing="ij"))
    share = W.reshape(3, 1, 1, 1)
    cost = (share * (grid - (share * grid).sum(0)) ** 2).sum(0)
    index = np.indices(sizes)
    A = np.concatenate([(index[k].ravel() == np.arange(n)[:, None]) for k, n in enumerate(sizes)]).astype(float)
    best = linprog(cost.ravel(), A_eq=A, b_eq=np.concatenate(a)).fun
    value = st.sliced_multimarginal_wasserstein([x[:, None] for x in xs], a, weights=W, theta=np.ones((1, 1)))
    np.testing.assert_allclose(value**2, best, rtol=1e-8)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("sizes", [(12, 12, 12), (12, 9, 15)])
@pytest.mark.parametrize("split", [False, True])
def test_equals_the_weighted_sum_of_the_pairs(backend, weighted, sizes, split):
    Xs, a = clouds(2, sizes)
    a = a if weighted else None
    expected = from_pairs(Xs, a, W, theta=THETA, split_mean=split)
    convert = np.asarray
    if backend != "numpy":
        module = pytest.importorskip(backend)
        convert = module.tensor if backend == "torch" else module.numpy.asarray
    args = [convert(x) for x in Xs], None if a is None else [convert(w) for w in a]
    for chunk in (None, 7):
        value = st.sliced_multimarginal_wasserstein(*args, weights=10 * W, theta=convert(THETA), split_mean=split,
                                                    chunk_size=chunk)
        assert tuple(value.shape) == ()
        np.testing.assert_allclose(np.asarray(value), expected, rtol=1e-10)


def test_special_cases():
    Xs, a = clouds(3)
    f = st.sliced_multimarginal_wasserstein
    np.testing.assert_allclose(f(Xs[:2], a[:2], rng=0), st.pairwise_sliced_wasserstein(Xs[:2], a=a[:2], rng=0)[0, 1] / 2)
    assert f([Xs[0]] * 3, rng=0) < 1e-12 and f(Xs[:1], rng=0) < 1e-12
    np.testing.assert_allclose(f(Xs, a, weights=[0.5, 0, 0.5], rng=0), f(Xs[::2], a[::2], rng=0))
    np.testing.assert_allclose(f([Xs[2], Xs[0], Xs[1]], weights=W[[2, 0, 1]], rng=0), f(Xs, weights=W, rng=0))
    stacked = np.stack([x[:9] for x in Xs])
    np.testing.assert_allclose(f(stacked, rng=0), f(list(stacked), rng=0))
    trimmed = st.TrimmedQuantile(0.1)
    np.testing.assert_allclose(f(Xs, weights=W, quantile=trimmed, theta=THETA),
                               from_pairs(Xs, None, W, quantile=trimmed, theta=THETA), rtol=1e-10)


def test_float32_far_from_the_origin():
    Xs, _ = clouds(4)
    near = st.sliced_multimarginal_wasserstein(Xs, rng=0)
    far = st.sliced_multimarginal_wasserstein([(x + 1000).astype(np.float32) for x in Xs], rng=0)
    assert NUMPY_1 or far.dtype == np.float32
    np.testing.assert_allclose(far, near, rtol=1e-3)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_gradients(backend, weighted):
    Xs, a = clouds(5, (8, 8, 8) if not weighted else (6, 7, 8))
    a = a if weighted else None
    module = pytest.importorskip(backend)

    def f(x, w):
        return st.sliced_multimarginal_wasserstein([x, *map(convert, Xs[1:])], None if w is None else [w, *map(convert, a[1:])],
                                                   weights=W, theta=convert(THETA))

    w0 = None if a is None else a[0]
    if backend == "torch":
        convert = module.tensor
        x, w = convert(Xs[0]).requires_grad_(), None if w0 is None else convert(w0).requires_grad_()
        f(x, w).backward()
        grads = [x.grad] + ([] if w is None else [w.grad])
    else:
        convert = module.numpy.asarray
        grads = module.jit(module.grad(f, argnums=(0,) if w0 is None else (0, 1)))(convert(Xs[0]), w0)
    rng = np.random.default_rng(6)
    for k, (z, g) in enumerate(zip([Xs[0], w0], grads)):
        step = rng.normal(size=z.shape) * 1e-6
        ends = [f(*[convert(q + s * step) if i == k else (None if q is None else convert(q))
                    for i, q in enumerate([Xs[0], w0])]) for s in (1, -1)]
        np.testing.assert_allclose(np.sum(np.asarray(g) * step), float(ends[0] - ends[1]) / 2, rtol=1e-4)


def test_errors():
    Xs, _ = clouds()
    f = st.sliced_multimarginal_wasserstein
    with pytest.raises(ValueError, match="weights must be 3 nonnegative"):
        f(Xs, weights=[1, 2])
    with pytest.raises(ValueError, match="nonempty list"):
        f([])
    with pytest.raises(ValueError, match="must be True, False or 'auto'"):
        f(Xs, split_mean="estimated")
    with pytest.raises(ValueError):
        f(Xs, projection=st.SphereToCircle())


@pytest.mark.parametrize("library", ["numpy", "torch", "jax.numpy"])
def test_weights_of_the_measures_in_every_library(library):
    xp = pytest.importorskip(library)
    Xs, share = [xp.asarray(np.asarray(X, np.float32)) for X in clouds()[0]], [0.2, 0.3, 0.5]
    for f in (st.sliced_multimarginal_wasserstein,
              lambda *args, **kw: st.sliced_wasserstein_barycenter(*args, n_iter=3, n_projections=10, **kw)):
        want = f(Xs, weights=share, rng=0)
        np.testing.assert_allclose(f(Xs, weights=xp.asarray(share), rng=0), want, rtol=1e-5)
        with pytest.raises(TypeError, match="for a dict"):
            f(Xs, weights=dict(a=0.2, b=0.3, c=0.5), rng=0)


@pytest.mark.parametrize("place", [0, 1])
def test_a_measure_without_weight_has_a_zero_gradient(place):
    torch = pytest.importorskip("torch")
    Xs = [torch.tensor(X) for X in clouds()[0]]
    share = [0.4, 0.6]
    share.insert(place, 0.0)
    Xs[place].requires_grad_()
    value = st.sliced_multimarginal_wasserstein(Xs, weights=share, theta=torch.eye(3, dtype=torch.float64))
    value.backward()
    assert not Xs[place].grad.any()
    rest = [X.detach() for k, X in enumerate(Xs) if k != place]
    want = st.sliced_multimarginal_wasserstein(rest, weights=[0.4, 0.6], theta=torch.eye(3, dtype=torch.float64))
    np.testing.assert_allclose(value.item(), want.item(), rtol=1e-12)
