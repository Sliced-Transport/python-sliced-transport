# SPDX-License-Identifier: MIT
"""Objects that keep a state: no memory shared with the caller, reuse after an error, threads."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(80, 2)), rng.normal(size=(60, 2)) + 1


def test_streams_keep_their_own_directions():
    theta = np.eye(2)
    mu = st.SlicedStream(2, st.StoreAll(), theta=theta)
    nu = mu.twin()
    mu.update(X)
    theta *= -1
    nu.update(X)
    assert st.stream_sliced_wasserstein(mu, nu) < 1e-12


def test_sketches_keep_their_own_directions():
    theta = np.eye(2)
    mu = st.sliced_sketch(X, theta=theta)
    theta[:] = [[0, 1], [-1, 0]]
    np.testing.assert_array_equal(mu.theta, np.eye(2))


def test_atoms_of_a_stream_are_a_copy():
    mu = st.SlicedStream(2, rng=0).update(X)
    nu = mu.twin().update(Y)
    before = st.stream_sliced_wasserstein(mu, nu)
    atoms, _ = mu.distribution()
    atoms *= 2
    assert st.stream_sliced_wasserstein(mu, nu) == before


def test_means_of_many_small_batches_in_single_precision():
    Z = (np.random.default_rng(1).normal(size=(20_000, 2)) + 1000).astype("float32")
    Z[10_000:] += 1
    stream = st.SlicedStream(2, n_projections=2, rng=0, like=Z)
    for i in range(0, len(Z), 2):
        stream.update(Z[i:i + 2])
    np.testing.assert_allclose(stream.mean[0], Z.astype(float).mean(0), atol=5e-4)


def test_distribution_functions_after_many_points():
    mu = st.CDFStream(2, 9.0, n_projections=20, rng=0, like=X.astype("float32")).update(X.astype("float32"))
    while mu.mass < 2**25:
        mu.merge(mu)
    before = np.array(mu._sums)
    for _ in range(100):
        mu.update(np.zeros((1, 2), "float32"))
    moved = (mu._sums - before).max()
    assert 90 <= moved <= 110


def test_amortized_fit_after_a_failed_one():
    Z = rng.normal(size=(50, 3))
    model = st.AmortizedOT(0.5, n_projections=5)
    with pytest.raises(ValueError):
        model.fit([(X, Y), (Z, Z[:, :2])])
    assert model.fit([(Z, Z + 1)]).plan(Z, Z).shape == (50, 50)


@pytest.mark.parametrize("cost", ["even", "not even"])
@pytest.mark.parametrize("library", ["numpy", "torch", "jax"])
@pytest.mark.usefixtures("jax_on_cpu")
def test_costs_on_the_circle_are_even(library, cost):
    asarray = {"numpy": lambda: np.asarray, "torch": lambda: pytest.importorskip("torch").as_tensor,
               "jax": lambda: pytest.importorskip("jax.numpy").asarray}[library]()
    u, v = asarray(np.array([0.1, 0.5, 0.7])), asarray(np.array([0.2, 0.3, 0.9]))
    if cost == "even":
        assert float(st.solve_circle(u, v, cost=lambda z: z**2 + z**4).cost) > 0
    else:
        with pytest.raises(ValueError, match="h\\(-z\\) = h\\(z\\)"):
            st.solve_circle(u, v, cost=lambda z: z + z**2)


class TestTorch:
    @pytest.fixture(autouse=True)
    def _torch(self):
        self.torch = pytest.importorskip("torch")

    def fit(self, seed=0, network="linear"):
        slicer = st.LearnedSlicer(network, rng=seed).fit([(X, Y)], n_steps=1)
        return [p.detach().numpy().copy() for p in slicer.network.parameters()]

    @pytest.mark.parametrize("network", ["linear", "mlp"])
    def test_initial_network(self, network):
        """The weights are those of PyTorch's own initialization, and the global generator is not used."""
        from sliced_transport._slicer_network import SlicerNetwork

        torch = self.torch
        slicer = st.LearnedSlicer(network, rng=3)
        state = torch.random.get_rng_state()
        slicer._start(torch, torch.as_tensor(X))
        assert torch.equal(state, torch.random.get_rng_state())
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(slicer._seed)
            usual = SlicerNetwork(2, slicer.hidden if network == "mlp" else ())
        for p, q in zip(slicer.network.parameters(), usual.parameters(), strict=True):
            torch.testing.assert_close(p, q.to(p))

    def test_slicers_in_threads(self):
        serial = self.fit()
        with ThreadPoolExecutor(3) as pool:
            for weights in pool.map(self.fit, [0] * 12):
                for p, q in zip(serial, weights, strict=True):
                    np.testing.assert_array_equal(p, q)

    def test_slicer_after_missing_values(self):
        slicer, bad = st.LearnedSlicer("linear"), X.copy()
        bad[0, 0] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            slicer.fit([(bad, Y)], n_steps=2)
        assert np.isfinite(slicer.fit([(X, Y)], n_steps=2).history).all()

    @pytest.mark.parametrize("mode", ["no_grad", "inference_mode"])
    def test_slicer_without_gradients(self, mode):
        with getattr(self.torch, mode)():
            slicer = st.LearnedSlicer().fit([(self.torch.tensor(X), self.torch.tensor(Y))], n_steps=2)
        assert np.isfinite(slicer.history).all()

    def test_inverse_map_of_numpy_points(self):
        T = st.SliceMatchingMap(2, rng=0).fit(self.torch.tensor(X), self.torch.tensor(Y))
        Z = np.asarray(T.transform(X))
        np.testing.assert_allclose(np.asarray(T.inverse_transform(Z)), T.inverse_transform(self.torch.tensor(Z)))
