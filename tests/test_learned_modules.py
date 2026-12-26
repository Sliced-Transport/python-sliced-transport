# SPDX-License-Identifier: MIT
"""Training details of the learned slicer, nonlinear OSW, slice-matching maps and Gaussian mixtures."""

import numpy as np
import ot
import pytest

import sliced_transport as st

torch = pytest.importorskip("torch")
import sliced_transport.nonlinear as nl
from sliced_transport.slicer import _minibatch

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(30, 2)), rng.normal(size=(30, 2)) * [0.2, 2.0] + 1
a, b = rng.dirichlet(np.ones(30)), rng.dirichlet(np.full(30, 0.3))
TX, TY = torch.tensor(X), torch.tensor(Y)


@pytest.mark.parametrize("mass", [1e-9, 1e-3, 1e3])
def test_the_search_does_not_depend_on_the_mass(mass):
    one, other = (st.optimize_slices(X, Y, c * a, c * b, n_projections=3, rng=0) for c in (1.0, mass))
    np.testing.assert_allclose(other.value / mass, one.value, rtol=1e-6)
    np.testing.assert_allclose(other.theta, one.theta, atol=1e-6)


def test_map_of_a_weighted_source():
    points, w, target = np.array([[0.0], [1.0], [2.0]]), np.array([0.9, 0.05, 0.05]), np.linspace(0, 10, 1001)[:, None]
    P = ot.emd_1d(points.ravel(), target.ravel(), w)
    moved = st.SliceMatchingMap(1, rng=0, n_quantiles=1000).fit_transform(points, target, w)
    np.testing.assert_allclose(moved, P @ target / w[:, None], atol=0.02)


@pytest.mark.parametrize("n", [1, 5])
def test_a_repeated_point_goes_to_the_mean_of_the_target(n):
    target = np.random.default_rng(0).exponential(size=(1001, 1))
    moved = st.SliceMatchingMap(1, rng=0).fit_transform(np.zeros((n, 1)), target)
    np.testing.assert_allclose(moved, np.full((n, 1), target.mean()), atol=0.01)


def test_the_best_cost_of_the_history_is_the_cost_of_the_plan():
    slicer = st.LearnedSlicer("linear").fit([(X, Y, a, b)], n_steps=20)
    np.testing.assert_allclose(slicer.history.min(), slicer.transport_cost(X, Y, a, b))


def test_every_pair_is_trained():
    slicer = st.LearnedSlicer("linear", rng=1).fit([(X[:1], Y[:1]), (X, Y)], n_steps=100)
    assert slicer.history.min() < 0.99 * slicer.history[0]


def test_minibatches_are_random_points_with_positive_weight():
    generator, w = torch.Generator().manual_seed(0), torch.zeros(30, dtype=torch.float64)
    first, second = (_minibatch(torch, TX, TY, None, None, 5, generator)[0] for _ in range(2))
    assert not torch.equal(first, second)
    w[3] = w[7] = 0.5
    pair = st.LearnedSlicer("linear")._pair(torch, TX, TY, w)
    points, _, weights, _ = _minibatch(torch, *pair, 5, generator)
    assert len(points) == 2 and weights.tolist() == [0.5, 0.5]
    st.LearnedSlicer("linear").fit([(X, Y, w.numpy(), None)], n_steps=5, batch_size=3)


def test_the_learning_rate_decreases():
    seen = []

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))

        def forward(self, z):
            if self.training:
                seen.append(self.w.detach().clone())
            return z @ self.w

    st.LearnedSlicer(Net()).fit([(X, Y)], n_steps=100)
    moves = torch.stack(seen).diff(dim=0).norm(dim=1)
    assert moves[-5:].max() < 0.05 * moves[:5].max()


def test_a_slicer_keeps_its_dimension():
    slicer = st.LearnedSlicer("linear").fit([(X, Y)], n_steps=2)
    with pytest.raises(ValueError, match="fitted in dimension 2"):
        slicer.fit([(np.c_[X, X], np.c_[Y, Y])], n_steps=2)


def test_when_the_training_stops():
    kw = dict(n_functions=1, init="random", check_every=5)
    res = nl.nonlinear_osw(TX, TY, model="dist", rtol=1e9, patience=2, max_iter=100, **kw)
    assert res.n_iter == 10 and res.converged
    assert not nl.nonlinear_osw(TX, TY, max_iter=5, **kw).converged


def test_small_improvements_are_kept():
    kw = dict(n_functions=2, init="random", progressive=False, max_iter=60, check_every=10, patience=100)
    values = [float(nl.nonlinear_osw(TX, TY, rtol=rtol, **kw).value) for rtol in (0.0, 10.0)]
    assert values[0] == values[1]


@pytest.mark.parametrize("kw", [dict(n_functions=2, init="random", progressive=False), dict(n_nonlinear=1, init="linear")])
def test_weights_are_repeated_points(kw):
    k = torch.arange(30) % 7 + 1
    weighted = nl.nonlinear_osw(TX, TY, k / k.sum().double(), None, max_iter=0, **kw)
    repeated = nl.nonlinear_osw(TX.repeat_interleave(k, 0), TY, max_iter=0, **kw)
    torch.testing.assert_close(weighted.value, repeated.value, rtol=1e-4, atol=0)
    if "n_nonlinear" in kw:
        torch.testing.assert_close(weighted.model.map.basis.abs(), repeated.model.map.basis.abs(), rtol=0, atol=1e-3)


@pytest.mark.parametrize("norm", [0.0, 0.3, 1.0])
def test_distance_module_from_a_linear_map(norm):
    A = norm * torch.linalg.qr(torch.randn(3, 3, generator=torch.Generator().manual_seed(0)).double())[0][:2]
    Z = torch.randn(20, 3, generator=torch.Generator().manual_seed(1)).double()
    out = nl.DistanceToPoint.from_linear(A, Z)(Z) + Z @ A.T
    torch.testing.assert_close(out, out[:1].expand_as(out), rtol=0, atol=1e-4)


def test_nonlinear_osw_in_inference_mode():
    kw = dict(n_functions=1, max_iter=5, check_every=5)
    want = nl.nonlinear_osw(TX, TY, torch.tensor(a), torch.tensor(b), **kw).value
    with torch.inference_mode():
        got = nl.nonlinear_osw(TX * 1.0, TY * 1.0, torch.tensor(a), b=torch.tensor(b), **kw).value
    assert float(got) == float(want)


def test_expand_keeps_the_first_function():
    net = nl.LipschitzNet(2, 1, width=8, generator=torch.Generator().manual_seed(0)).double()
    with torch.no_grad():
        for layer in net.layers:
            layer.bias.normal_(generator=torch.Generator().manual_seed(1))
    out = net.expand(2, torch.Generator().manual_seed(2)).eval()
    torch.testing.assert_close(out(TX)[:, 0], net.eval()(TX)[:, 0], rtol=0, atol=2e-3)


def mixture(K):
    A = rng.normal(size=(K, 2, 2))
    return st.GaussianMixture(rng.dirichlet(np.ones(K)), rng.normal(size=(K, 2)), A @ A.swapaxes(1, 2) + np.eye(2))


G, H = mixture(5), mixture(3)


@pytest.mark.parametrize("name, kind", [("mix", "GaussianMix"), ("smix", "GaussianSMix"), ("b", "GaussianBusemann"),
                                        ("b1d", "GaussianBusemann1D")])
@pytest.mark.parametrize("p", [1, 2])
def test_mixture_distance_is_the_mean_of_1d_costs(name, kind, p):
    projection = getattr(st.projections, kind)()
    theta = projection.default_sampler().sample(4, 6, rng=0, like=G.means)
    u, v = projection(G.points, theta), projection(H.points, theta)
    want = np.mean([ot.wasserstein_1d(u[i], v[i], G.weights, H.weights, p=p) for i in range(4)]) ** (1 / p)
    np.testing.assert_allclose(st.gmm.sliced_mixture_wasserstein(G, H, projection=name, theta=theta, p=p), want)


def test_wrong_mixtures_are_refused():
    S = G.covariances.copy()
    S[0, 0, 1] += 0.5
    with pytest.raises(ValueError, match="symmetric"):
        st.GaussianMixture(G.weights, G.means, S)
    for i in range(3):
        parts = [G.weights.copy(), G.means.copy(), G.covariances.copy()]
        parts[i][0] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            st.GaussianMixture(*parts)


def test_lifted_mixture_transport_uses_reduce_and_theta():
    theta = st.projections.GaussianBusemann1D().default_sampler().sample(6, 6, rng=3, like=G.means)
    lift = st.gmm.lifted_sliced_mixture_transport
    each = [lift(G, H, theta=t[None])[0] for t in theta]
    np.testing.assert_allclose(lift(G, H, theta=theta, reduce="mean")[0], np.mean(each))
    np.testing.assert_allclose(st.gmm.optimize_mixture_slice(G, H, theta=theta[:1], n_steps=0).initial_value, each[0])


def test_the_mixture_search_descends(monkeypatch):
    seen, search = [], st.gmm._search_lifted
    monkeypatch.setattr(st.gmm, "_search_lifted", lambda *z, **k: seen.append(z[7]) or search(*z, **k))
    st.gmm.optimize_mixture_slice(G, H, n_steps=1, rng=0)
    g = np.array([1.0, -2.0])
    assert seen[0](g, 0) @ g < 0


def test_randomness_of_the_training():
    """``rng`` takes an integer, a generator or a JAX key, as in the other functions."""
    kw = dict(model="dist", n_functions=1, init="random", max_iter=0)
    generators = {"numpy": np.random.default_rng, "torch": torch.Generator().manual_seed}
    for make in generators.values():
        generator = make(3)
        first, second = (float(nl.nonlinear_osw(TX, TY, rng=generator, **kw).value) for _ in range(2))
        assert first != second and first == float(nl.nonlinear_osw(TX, TY, rng=make(3), **kw).value)
        one, two = (st.LearnedSlicer("linear", rng=make(3)).fit([(X, Y)], n_steps=2).values(X) for _ in range(2))
        np.testing.assert_array_equal(one, two)


def test_a_jax_key_for_the_training():
    jax = pytest.importorskip("jax")
    one, two, other = (st.LearnedSlicer("linear", rng=jax.random.key(k)).fit([(X, Y)], n_steps=2).values(X)
                       for k in (0, 0, 1))
    np.testing.assert_array_equal(one, two)
    assert np.abs(one - other).max() > 0
