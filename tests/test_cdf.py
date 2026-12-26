# SPDX-License-Identifier: MIT
"""Estimates from distribution functions, streams of distribution functions, and the formula without projections."""

import numpy as np
import pytest

import sliced_transport as st

torch = pytest.importorskip("torch")
rng = np.random.default_rng(3)
X, Y = rng.normal(size=(12, 1)), rng.normal(size=(9, 1)) + 0.4
a, b = np.full(12, 1 / 12), np.arange(1.0, 10) / 45
U, V = rng.normal(size=(60, 3)), rng.normal(size=(50, 3)) + 0.5
G = st.GaussianMixture(np.array([0.3, 0.7]), np.array([[0, 0.0], [3, 1]]), np.array([np.eye(2), [[2, 0.5], [0.5, 1]]]))
H = st.GaussianMixture(np.array([1.0]), np.array([[1.0, 1]]), np.array([np.eye(2)]))


def near(values, exact):
    values = np.array(values)
    assert abs(values.mean() - exact) < 4 * values.std() / len(values) ** 0.5


@pytest.mark.parametrize("p, k", [(1, 0.5), (2, 0.1), (2, 0.5), (2, 1.0)])
def test_unbiased(p, k):
    exact = st.sliced_wasserstein(X, Y, a, b, p=p, n_projections=1, rng=0, split_mean=False) ** p
    options = dict(p=p, n_projections=50_000, concentration=k)
    near([st.cdf_sliced_wasserstein(X, Y, None, b, rng=s, **options) ** p for s in range(12)], exact)
    values = []
    for s in range(12):
        mu = st.CDFStream(1, 5.0, rng=s, **options)
        nu = mu.twin().update(Y, b)
        values.append(st.cdf_sliced_wasserstein(mu.update(X), nu) ** p)
    near(values, exact)


def test_streams_combine_exactly():
    whole = st.CDFStream(3, 6.0, center=np.full(3, 0.2), rng=0)
    parts = [whole.twin().update(U[:20]), whole.twin().update(U[20:]), whole.twin()]
    whole.update(U)
    merged = parts[2].merge(parts[1]).merge(parts[0])
    assert st.cdf_sliced_wasserstein(whole, merged) < 1e-7 and merged.mass == 60
    want = st.cdf_sliced_wasserstein(whole, whole.twin().update(V))
    np.testing.assert_allclose(st.cdf_sliced_wasserstein(whole, V), want)
    np.testing.assert_allclose(st.cdf_sliced_wasserstein(V, merged), want)
    weighted = whole.twin().update(V[:10], np.full(10, 2.0)).update(V[10:], np.full(40, 2.0))
    np.testing.assert_allclose(st.cdf_sliced_wasserstein(whole, weighted), want)


def test_mixtures():
    parts = rng.choice(2, 20_000, p=G.weights)
    samples = G.means[parts] + np.einsum("nij,nj->ni", np.linalg.cholesky(G.covariances)[parts],
                                         rng.normal(size=(20_000, 2)))
    other = rng.normal(size=(20_000, 2)) + 1
    want = st.sliced_wasserstein(samples, other, n_projections=300, rng=0)
    got = [st.cdf_sliced_wasserstein(G, H, n_projections=20_000, rng=s) for s in range(4)]
    np.testing.assert_allclose(np.mean(got), want, rtol=0.05)
    assert st.cdf_sliced_wasserstein(G, G, rng=0) < 1e-7
    stream = st.CDFStream(2, 12.0, n_projections=50_000, rng=0).update(other[:2000])
    assert st.cdf_sliced_wasserstein(stream, H) < 0.25


def test_mixture_gradient():
    theta = st.SphereIID().sample(30, 2, rng=0, like=torch.zeros(1, 2, dtype=torch.float64))
    wide = st.GaussianMixture(*(torch.tensor(z) for z in (np.array([1.0]), np.zeros((1, 2)), 9 * np.eye(2)[None])))

    def loss(means):
        return st.cdf_sliced_wasserstein(st.GaussianMixture(torch.tensor([0.4, 0.6]).double(), means,
                                                            torch.eye(2).double().expand(2, 2, 2)), wide, theta=theta, rng=0)

    assert torch.autograd.gradcheck(loss, torch.tensor([[0.0, 0.3], [1.0, -0.5]]).double().requires_grad_())


def test_backends_chunks_and_smoothing():
    jax = pytest.importorskip("jax")
    options = dict(n_projections=40_000, rng=0, smoothing=1e-3)
    want = st.sliced_wasserstein(U, V, n_projections=2000, rng=0)
    whole = st.cdf_sliced_wasserstein(U, V, **options)
    np.testing.assert_allclose(st.cdf_sliced_wasserstein(U, V, chunk_size=7000, **options), whole)
    values = [whole, st.cdf_sliced_wasserstein(torch.tensor(U), torch.tensor(V), **options),
              jax.jit(lambda x, y: st.cdf_sliced_wasserstein(x, y, **options))(*map(jax.numpy.asarray, (U, V)))]
    np.testing.assert_allclose([float(v) for v in values], want, rtol=0.06)
    x = torch.tensor(U, requires_grad=True)
    st.cdf_sliced_wasserstein(x, torch.tensor(V), rng=0, smoothing=0.01).backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().max() > 0


def test_errors_of_the_estimator():
    with pytest.raises(ValueError, match="p = 1 and p = 2"):
        st.cdf_sliced_wasserstein(U, V, p=3)
    with pytest.raises(ValueError, match="concentration"):
        st.CDFStream(3, 5.0, concentration=0)
    with pytest.raises(ValueError, match="linear projection"):
        st.cdf_sliced_wasserstein(G, H, projection=st.projections.Circular(1.0))
    with pytest.raises(ValueError, match="in the mixture"):
        st.cdf_sliced_wasserstein(G, H, np.ones(2))
    mu = st.CDFStream(3, 5.0, rng=0)
    with pytest.raises(ValueError, match="no points"):
        st.cdf_sliced_wasserstein(mu, V)
    with pytest.raises(ValueError, match="twin"):
        st.cdf_sliced_wasserstein(mu.update(U), st.CDFStream(3, 5.0, rng=1).update(V))
    with pytest.raises(ValueError, match="twin"):
        st.cdf_sliced_wasserstein(mu, st.CDFStream(3, 9.0, rng=0).update(V))
    with pytest.warns(UserWarning, match="outside the ball"):
        mu.update(U + 50)


@pytest.mark.parametrize("d, tol", [(20, 0.03), (500, 0.02)])
def test_formula_without_projections(d, tol):
    A, B, w = rng.exponential(size=(1500, d)), 1.5 * rng.exponential(size=(1200, d)), rng.random(1200)
    want = st.sliced_wasserstein(A, B, np.full(1500, 1 / 1500), w / w.sum(), n_projections=300, rng=0)
    np.testing.assert_allclose(st.fast_sliced_wasserstein(A, B, None, w), want, rtol=tol)


def test_formula_batches_backends_and_gradient():
    A, B = rng.normal(size=(2, 5, 4)), 2 * rng.normal(size=(2, 6, 4))
    want = [st.fast_sliced_wasserstein(x, y) for x, y in zip(A, B)]
    direct = [np.sqrt(((np.sqrt(x.var(0).sum()) - np.sqrt(y.var(0).sum())) ** 2 + ((x.mean(0) - y.mean(0)) ** 2).sum()) / 4)
              for x, y in zip(A, B)]
    np.testing.assert_allclose(want, direct)
    np.testing.assert_allclose(st.fast_sliced_wasserstein(A, B), want)
    jax = pytest.importorskip("jax")
    np.testing.assert_allclose(jax.jit(st.fast_sliced_wasserstein)(*map(jax.numpy.asarray, (A, B))), want, rtol=1e-5)
    x, y = torch.tensor(A, requires_grad=True), torch.tensor(B)
    assert torch.autograd.gradcheck(lambda x: st.fast_sliced_wasserstein(x, y), x)
    st.fast_sliced_wasserstein(x, x.detach()).sum().backward()
    assert torch.isfinite(x.grad).all()
    with pytest.raises(ValueError, match="shapes"):
        st.fast_sliced_wasserstein(A, B[..., :3])


def test_options_of_a_stream_are_fixed():
    rng = np.random.default_rng(0)
    X, mu = rng.normal(size=(50, 3)), st.CDFStream(3, 8.0, p=1, n_projections=200, rng=0)
    nu = mu.twin().update(X + 1)
    mu.update(X)
    assert st.cdf_sliced_wasserstein(mu, nu, p=1) == st.cdf_sliced_wasserstein(mu, nu)
    with pytest.raises(ValueError, match="created for p=1"):
        st.cdf_sliced_wasserstein(mu, nu, p=2)
    for option in (dict(n_projections=50), dict(theta=np.eye(3)), dict(projection=st.Linear()), dict(smoothing=0.1),
                   dict(rng=5), dict(concentration=0.3), dict(chunk_size=10)):
        with pytest.raises(ValueError, match=next(iter(option))):
            st.cdf_sliced_wasserstein(X, nu, **option)


@pytest.mark.parametrize("p", [1, 2])
def test_smoothed_gradient_of_the_extreme_points(p):
    torch = pytest.importorskip("torch")
    x, y = torch.zeros(1, 1, dtype=torch.float64, requires_grad=True), torch.ones(1, 1, dtype=torch.float64)
    value = st.cdf_sliced_wasserstein(x, y, p=p, smoothing=0.01, n_projections=100_000, rng=0)
    value.backward()
    np.testing.assert_allclose([value.item(), x.grad.item()], [1.0, -1.0], atol=0.03)


@pytest.mark.parametrize("merge", [False, True])
def test_many_weighted_batches_in_float32(merge):
    """Adding the same batch many times does not change the measure."""
    torch = pytest.importorskip("torch")
    X = torch.randn(16, 2, generator=torch.Generator().manual_seed(0))
    a = torch.full((16,), 0.01)
    stream = st.CDFStream(2, 8.0, like=X, n_projections=50, rng=0)
    one = stream.twin().update(X, a)
    for _ in range(4000):
        stream.merge(one) if merge else stream.update(X, a)
    np.testing.assert_allclose(float(stream.mass), 4000 * float(one.mass), rtol=3e-7)
    assert st.cdf_sliced_wasserstein(stream, one) < 2e-3


def test_the_seed_of_the_projections_can_be_used_again():
    """The places are independent of ``theta``, also when both come from the same integer."""
    rng = np.random.default_rng(5)
    X, Y = rng.normal(size=(300, 6)), rng.normal(size=(300, 6))
    Y[:, 0] += 2
    theta = st.SphereIID().sample(4000, 6, rng=0, like=X)
    exact = float(st.sliced_wasserstein(X, Y, theta=theta, split_mean=False))
    assert abs(float(st.cdf_sliced_wasserstein(X, Y, theta=theta, rng=0)) - exact) < 0.06 * exact
    streams = [st.CDFStream(6, 8.0, theta=theta, rng=0) for _ in range(2)]
    value = st.cdf_sliced_wasserstein(streams[0].update(X), streams[1].update(Y))
    assert abs(float(value) - exact) < 0.12 * exact


def test_stream_and_mixture_of_different_precisions():
    torch = pytest.importorskip("torch")
    mixture = st.GaussianMixture(torch.full((2,), 0.5, dtype=torch.float64), torch.zeros(2, 3, dtype=torch.float64),
                                 torch.eye(3, dtype=torch.float64).expand(2, 3, 3))
    X = torch.randn(200, 3, generator=torch.Generator().manual_seed(1))
    stream = st.CDFStream(3, radius=8.0, n_projections=2000, rng=0, like=X).update(X)
    assert 0 < float(st.cdf_sliced_wasserstein(stream, mixture)) < 0.5
