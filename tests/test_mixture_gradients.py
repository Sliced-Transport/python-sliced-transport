# SPDX-License-Identifier: MIT
"""Gaussian mixtures, Gromov-Wasserstein and barycenters: gradients in every argument, best angle, weights."""

import numpy as np
import pytest

import sliced_transport as st


def slope(f, args, steps, h=1e-6):
    """Central difference of f along ``steps``, one step per argument."""
    ends = [float(f(*(z + s * h * e for z, e in zip(args, steps)))) for s in (1, -1)]
    return (ends[0] - ends[1]) / (2 * h)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_gradient_of_the_gaussian_cost_with_a_small_eigenvalue(dtype):
    """The cost between S and 1.21 S is 0.01 tr(S), with gradient (1 - 1.1) I in S."""
    torch = pytest.importorskip("torch")
    c, s = np.cos(0.4), np.sin(0.4)
    R = np.array([[c, -s], [s, c]])
    S = torch.tensor((R @ np.diag([1.0, 1e-4]) @ R.T)[None], dtype=getattr(torch, dtype))
    w, m, A = S.new_ones(1), S.new_zeros(1, 2), S.clone().requires_grad_()
    source, target = st.GaussianMixture(w, m, A), st.GaussianMixture(w, m, 1.21 * S)
    value = st.gmm.lifted_sliced_mixture_transport(source, target, rng=0)[0]
    value.backward()
    np.testing.assert_allclose(A.grad[0], -0.1 * np.eye(2), atol=1e-4)
    for cost in (value.item(), st.gmm.bures_wasserstein_matrix(m, S, m, 1.21 * S).item()):
        np.testing.assert_allclose(cost, 0.010001, rtol=1e-3)


@pytest.mark.parametrize("kind", ["b1d", "b", "smix", "mix"])
def test_gradient_of_the_mixture_distance_in_weights_means_and_covariances(kind):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)

    def parts(K):
        A = rng.normal(size=(K, 3, 3))
        return [rng.dirichlet(np.ones(K)), rng.normal(size=(K, 3)), A @ A.swapaxes(1, 2) + 0.2 * np.eye(3)]

    G, target = parts(4), st.GaussianMixture(*map(torch.tensor, parts(5)))
    theta = st.gmm._projection(kind).default_sampler().sample(6, 12, rng=0, like=target.means)

    def f(*arrays):
        source = st.GaussianMixture(*(torch.as_tensor(z) for z in arrays))
        return st.gmm.sliced_mixture_wasserstein(source, target, projection=kind, theta=theta)

    grads = torch.autograd.grad(f(*(z := [torch.tensor(q, requires_grad=True) for q in G])), z)
    dw, dm, dS = (rng.normal(size=z.shape) for z in G)
    for k, step in enumerate((dw - dw.mean(), dm, dS + dS.swapaxes(1, 2))):
        steps = [step if i == k else 0 for i in range(3)]
        np.testing.assert_allclose(np.sum(grads[k].numpy() * step), slope(f, G, steps), rtol=1e-5)


@pytest.mark.parametrize("dims", [(2, 3), (3, 2)])
def test_gromov_gradient_in_both_clouds_and_both_weights(dims):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    args = [rng.normal(size=(9, dims[0])) + 1, rng.gamma(1, size=(7, dims[1]))]
    args += [rng.dirichlet(np.ones(n)) for n in (9, 7)]
    theta = st.SphereIID().sample(6, 3, rng=0, like=args[0])
    options = dict(init=np.eye(3, 2), max_iter=0)

    def f(*z):
        return st.sliced_gromov_wasserstein(*map(torch.as_tensor, z), theta=torch.tensor(theta), **options)

    grads = torch.autograd.grad(f(*(z := [torch.tensor(q, requires_grad=True) for q in args])), z)
    for k in range(4):
        step = rng.normal(size=args[k].shape)
        step = step - step.mean() if k > 1 else step
        steps = [step if i == k else 0 for i in range(4)]
        np.testing.assert_allclose(np.sum(grads[k].numpy() * step), slope(f, args, steps), rtol=1e-5)


@pytest.mark.parametrize("seed", range(4))
def test_gromov_search_finds_the_best_angle(seed):
    """All rotations and reflections of the plane, on a grid."""
    rng = np.random.default_rng(seed)
    X, Y = rng.normal(size=(15, 2)) * [2, 1] + rng.normal(size=2), rng.gamma(1, size=(12, 2))
    theta = st.SphereIID().sample(10, 2, rng=seed, like=X)
    t = np.linspace(0, np.pi, 361)[:-1]
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    maps = np.concatenate([R, R * np.array([1, -1])[None, :, None]], 2)
    u = np.einsum("li,ijk,nj->kln", theta, maps, X)
    best = st.solve_gromov_line(u, np.broadcast_to(theta @ Y.T, (720, 10, 12))).mean(1).min() ** 0.5
    np.testing.assert_allclose(st.sliced_gromov_wasserstein(X, Y, theta=theta, rng=0), best, rtol=1e-3)


@pytest.mark.parametrize("fair", [False, True])
def test_barycenter_weights_count_like_repeated_points(fair):
    rng = np.random.default_rng(2)
    X, Y, times = rng.normal(size=(12, 3)), rng.gamma(1, size=(8, 3)), rng.integers(1, 5, 8)
    options = dict(init=X[:10], n_iter=5, n_projections=6, rng=0, fair=fair)
    np.testing.assert_allclose(st.sliced_wasserstein_barycenter([X, Y], [None, times], **options),
                               st.sliced_wasserstein_barycenter([X, np.repeat(Y, times, 0)], **options), atol=1e-9)


def test_a_mixture_is_built_inside_transformations():
    torch = pytest.importorskip("torch")
    w, S = torch.tensor([0.4, 0.6]), torch.eye(2).expand(2, 2, 2)
    mu = torch.tensor([[0.0, 1.0], [2.0, 0.5]])
    other = st.GaussianMixture(w, mu + 1, S)
    theta = st.gmm.lifted_sliced_mixture_transport(other, other, reduce="mean", n_projections=5, rng=0)[1].theta

    def cost(m):
        return st.gmm.sliced_mixture_wasserstein(st.GaussianMixture(w, m, S), other, theta=theta)

    leaf = mu.clone().requires_grad_()
    cost(leaf).backward()
    torch.testing.assert_close(torch.func.grad(cost)(mu), leaf.grad)
    both = torch.stack([mu, mu + 0.3])
    torch.testing.assert_close(torch.func.vmap(cost)(both), torch.stack([cost(m) for m in both]))
    with pytest.raises(ValueError):
        st.GaussianMixture(-w, mu, S)
