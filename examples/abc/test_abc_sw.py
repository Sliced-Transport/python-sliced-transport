# SPDX-License-Identifier: MIT
"""Fast checks for the SW-ABC example (CPU only): run with ``python -m pytest examples/abc -q``."""

import abc_sw
import numpy as np
import pytest
import torch

import sliced_transport as st


@pytest.fixture
def pairs():
    g = torch.Generator().manual_seed(0)
    obs = torch.randn(30, 2, generator=g, dtype=torch.float64)
    sims = torch.randn(7, 30, 2, generator=g, dtype=torch.float64) * 1.5 + 0.3
    theta = st.SphereIID().sample(16, 2, rng=0, like=obs)
    return obs, sims, theta


@pytest.mark.parametrize("batch", ["batch", "manual"])
@pytest.mark.parametrize("p", [1.0, 2.0])
def test_batched_costs_match_loop(pairs, batch, p):
    obs, sims, theta = pairs
    ref = abc_sw.slice_costs(obs, sims, theta, "loop", p=p)
    got = abc_sw.slice_costs(obs, sims, theta, batch, chunk=3, p=p)
    assert got.shape == (7, 16)
    torch.testing.assert_close(got, ref)


@pytest.mark.parametrize("method,reduce", [("sw", "mean"), ("maxsw", "max"), ("ebsw", "softmax")])
def test_reduce_matches_sliced_wasserstein(pairs, method, reduce):
    obs, sims, theta = pairs
    d = abc_sw.reduce_sw(abc_sw.slice_costs(obs, sims, theta), method)
    ref = torch.stack([st.sliced_wasserstein(obs, Y, theta=theta, reduce=reduce) for Y in sims])
    torch.testing.assert_close(d, ref)


def test_exact_wasserstein_zero_on_identical(pairs):
    obs, _, _ = pairs
    assert abc_sw.wasserstein_exact(obs, obs[None])[0] == pytest.approx(0.0, abs=1e-6)


def test_accept_takes_k_nearest():
    d = np.array([5.0, 0.1, 3.0, 0.2, 9.0])
    idx, eps = abc_sw.accept(d, 2)
    assert sorted(idx) == [1, 3] and eps == 0.2


def test_gaussian_exact_posterior_concentrates():
    model = abc_sw.GaussianNIG()
    rng = np.random.default_rng(0)
    x = rng.normal([1.0, -2.0], np.sqrt(0.5), size=(20000, 2))
    m = model.posterior_mean(x)
    np.testing.assert_allclose(m, [1.0, -2.0, 0.5], atol=0.02)
    s = model.posterior_sample(x, 4000, rng)
    np.testing.assert_allclose(s.mean(0), m, atol=0.01)


def test_log_prior_support():
    gk = abc_sw.GandK()
    lp = gk.log_prior(np.array([[3.0, 1.0, 2.0, 0.5], [3.0, 1.0, 2.0, 1.5]]))
    assert lp[0] == 0.0 and np.isneginf(lp[1])
    g = abc_sw.GaussianNIG()
    assert np.isneginf(g.log_prior(np.array([[0.0, 0.0, -1.0]]))[0])


def test_pmc_recovers_gaussian_mean():
    """PMC with the batched SW discrepancy concentrates near the exact posterior mean."""
    model = abc_sw.GaussianNIG()
    rng = np.random.default_rng(1)
    gen = torch.Generator().manual_seed(1)
    obs = model.simulate(torch.tensor([[1.0, -1.0, 0.5]]), 50, gen)[0]
    theta = st.SphereIID().sample(32, 2, rng=0, like=obs)

    def dist(P):
        x = model.simulate(torch.as_tensor(P, dtype=obs.dtype), 50, gen)
        return abc_sw.reduce_sw(abc_sw.slice_costs(obs, x, theta), "sw").numpy()

    th, w, eps = abc_sw.abc_pmc(model, dist, 6000, 4, 200, rng)
    assert eps[-1] < eps[0]
    assert w.sum() == pytest.approx(1.0)
    post = (w[:, None] * th).sum(0)
    assert np.linalg.norm(post - model.posterior_mean(obs.numpy())) < 0.35


def test_minimal_script(tmp_path):
    import minimal_abc

    exact, accepted = minimal_abc.main(quick=True, out=tmp_path)
    assert np.linalg.norm(exact.mean(0) - accepted.mean(0)) < 0.3
    assert (tmp_path / "minimal.png").exists()
