# SPDX-License-Identifier: MIT
"""Single precision gives the values and gradients of double precision where the sums can be made in float64."""

import numpy as np
import pytest

import sliced_transport as st

torch = pytest.importorskip("torch")


def _both(function, *arrays, rtol, gradient=True):
    """Compare ``function`` and its gradients for the float32 arrays and for the same numbers in float64."""
    out = []
    for dtype in (torch.float32, torch.float64):
        z = [torch.tensor(np.asarray(x, np.float32)).to(dtype).requires_grad_(gradient) for x in arrays]
        value = function(*z)
        assert value.dtype == dtype
        grads = torch.autograd.grad(value.sum(), z) if gradient else ()
        out.append([g.detach().double().numpy() for g in (value, *grads)])
    for single, double in zip(*out):
        assert np.linalg.norm(single - double) <= rtol * np.linalg.norm(double)


def _sphere_clouds(n, spread):
    rng = np.random.default_rng(0)
    X, Y = (np.array([0, 0.6, 0.8]) + spread * rng.normal(size=(n, 3)) for _ in range(2))
    return (X / np.linalg.norm(X, axis=1, keepdims=True), Y / np.linalg.norm(Y, axis=1, keepdims=True),
            rng.uniform(0.1, 1, n))


@pytest.mark.parametrize("spread", [1e-2, 1e-3])
def test_circle_distance_of_close_weighted_clouds(spread):
    X, Y, a = _sphere_clouds(3000, spread)
    theta = np.asarray(st.StiefelIID(2).sample(20, 3, rng=0, like=X.astype(np.float32)))

    def distance(X, Y):
        w = torch.tensor(a, dtype=X.dtype)
        return st.spherical_sliced_wasserstein(X, Y, w / w.sum(), theta=torch.tensor(theta, dtype=X.dtype))

    _both(distance, X, Y, rtol=1e-3, gradient=False)


def _narrow_matrices(n=30, condition=1e4):
    rng = np.random.default_rng(1)
    Q = np.linalg.qr(rng.normal(size=(2 * n, 2, 2)))[0]
    w = np.exp(rng.uniform(-0.1, 0.1, (2 * n, 2))) * [1, 1 / condition]
    S = Q @ (w[:, :, None] * Q.transpose(0, 2, 1))
    return ((S + S.transpose(0, 2, 1)) / 2).reshape(2, n, 4)


def test_affine_invariant_distance_of_narrow_matrices():
    _both(st.lifted.AffineInvariantDistance(p=1), *_narrow_matrices(), rtol=1e-3)


@pytest.mark.parametrize("name", ["SPDLogEuclidean", "SPDLogCholesky", "SPDAffineInvariant"])
def test_matrix_projections_of_narrow_matrices(name):
    projection = getattr(st.projections, name)()
    X, Y = _narrow_matrices()
    theta = projection.default_sampler().sample(10, 4, rng=0, like=X).astype(np.float32)

    def distance(X, Y):
        return st.sliced_wasserstein(X, Y, projection=projection, theta=torch.tensor(theta, dtype=X.dtype))

    _both(distance, X, Y, rtol=1e-4)


@pytest.mark.parametrize("estimator", [st.LinearQuantile(), st.SplineQuantile()])
def test_estimators_with_weights_far_from_zero(estimator):
    X, Y = np.random.default_rng(0).normal(size=(2, 100000, 1)) + 1000

    def distance(X, Y):
        w = torch.softmax(X[:, 0].double() - 1000, 0).to(X.dtype)
        return st.sliced_wasserstein(X, Y, w / w.sum(), theta=torch.ones((1, 1), dtype=X.dtype), quantile=estimator)

    _both(distance, X, Y, rtol=1e-4, gradient=False)


def test_a_chain_of_close_points_is_not_one_point():
    x = torch.tensor(1000 + 5e-5 * np.arange(20000), dtype=torch.float32)
    a = torch.linspace(0, 1, 20000)
    atoms, _ = st.LinearQuantile(100).distribution(x, a / a.sum())
    want, _ = st.LinearQuantile(100).distribution(x.double(), (a / a.sum()).double())
    np.testing.assert_allclose(atoms, want, atol=2e-3, rtol=0)


def test_trimmed_weights_of_many_points():
    x = torch.tensor(np.random.default_rng(0).normal(size=300000), dtype=torch.float32)
    a = torch.rand(300000, generator=torch.Generator().manual_seed(0))
    single, double = (st.TrimmedQuantile(0.1).distribution(x.to(t), a.to(t))[1].double() for t in
                      (torch.float32, torch.float64))
    assert torch.linalg.norm(single - double) <= 1e-4 * torch.linalg.norm(double)
