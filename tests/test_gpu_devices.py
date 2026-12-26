# SPDX-License-Identifier: MIT
"""The same results on the GPU (NVIDIA or Apple) and on the CPU with PyTorch, in single precision, for every family of methods."""

import os

import numpy as np
import pytest

import sliced_transport as st

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch = pytest.importorskip("torch")
if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    pytest.skip("needs a GPU", allow_module_level=True)

gen = np.random.default_rng(0)
n, m, d = 60, 45, 3
X, Y = gen.normal(size=(n, d)), gen.normal(size=(m, d)) * 1.3 + 0.4
Z = gen.normal(size=(n, d)) * [2.0, 1.0, 0.5]
a, b = gen.random(n), gen.random(m)
a, b = a / a.sum(), b / b.sum()
S, T = (P / np.linalg.norm(P, axis=1, keepdims=True) for P in (X, Y))
theta = gen.normal(size=(20, d))
theta /= np.linalg.norm(theta, axis=1, keepdims=True)
clouds = gen.normal(size=(4, 30, d)) + np.arange(4)[:, None, None]
images = gen.normal(size=(2, 12, 1, 16, 16))


def stream(X, Y):
    mu = st.SlicedStream(d, st.KLL(20), n_projections=10, rng=0, like=X)
    mu.update(X)
    return st.stream_sliced_wasserstein(mu, Y)


def stream_plan(X, Y):
    mu = st.SlicedStream(d, st.KLL(20), n_projections=10, rng=0, like=X)
    nu = mu.twin()
    mu.update(X)
    nu.update(Y)
    return st.stream_sliced_plan(mu, nu, X, Y).to_dense()


CASES = {
    "uniform": (lambda X, Y: st.sliced_wasserstein(X, Y, rng=0), X, Y),
    "weights": (lambda X, Y, a, b: st.sliced_wasserstein(X, Y, a, b, p=1, rng=0), X, Y, a, b),
    "numpy theta and weights": (lambda X, Y: st.sliced_wasserstein(X, Y, a, b, theta=theta), X, Y),
    "auto": (lambda X, Y: st.sliced_wasserstein(X, Y, n_projections="auto", rng=0), X, Y),
    "orthogonal": (lambda X, Y: st.sliced_wasserstein(X, Y, sampler=st.SphereOrthogonal(), rng=0), X, Y),
    "quasi-Monte Carlo": (lambda X, Y: st.sliced_wasserstein(X, Y, sampler=st.SpiralQMC(), rng=0), X, Y),
    "energy": (lambda X, Y: st.energy_based_sliced_wasserstein(X, Y, rng=0), X, Y),
    "spherical": (lambda S, T, a, b: st.spherical_sliced_wasserstein(S, T, a, b, rng=0), S, T, a, b),
    "linear spherical": (lambda S, T, a, b: st.linear_spherical_sliced_ot(S, T, a, b, rng=0), S, T, a, b),
    "stereographic": (lambda S, T, a, b: st.stereographic_sliced_wasserstein(S, T, a, b, rng=0), S, T, a, b),
    "fixed pole": (lambda S, T: st.stereographic_sliced_wasserstein(S, T, pole=[0, 0, 1], rng=0), S, T),
    "uniform sphere": (lambda S, a: st.spherical_sliced_wasserstein_uniform(S, a, rng=0), S, a),
    "Orlicz": (lambda X, Y: st.sliced_orlicz_wasserstein(X, Y, rng=0), X, Y),
    "Min-SWGG": (lambda X, Y: st.min_swgg(X, Y, rng=0), X, Y),
    "plan": (lambda X, Y, a, b: st.sliced_plan(X, Y, a, b, rng=0).to_dense(), X, Y, a, b),
    "SROT": (lambda X, Y: st.sliced_regularized_ot(X, Y, eps=1.0, rng=0, warn=False), X, Y),
    "sparse SROT": (lambda X, Y: st.sparse_sliced_regularized_ot(X, Y, eps=1.0, rng=0, warn=False), X, Y),
    "partial": (lambda X, Y: st.sliced_partial_ot(X, Y, n_matched=20, rng=0), X, Y),
    "max-SW": (lambda X, Z: st.max_sliced_wasserstein(X, Z, rng=0), X, Z),
    "OSW": (lambda X, Z: st.optimal_sliced_wasserstein(X, Z, rng=0), X, Z),
    "pairwise": (lambda C: st.pairwise_sliced_wasserstein(C, rng=0), clouds),
    "embedding": (lambda C: st.sliced_wasserstein_embedding(C, rng=0), clouds),
    "smoothed embedding": (lambda C: st.sliced_wasserstein_embedding(C, quantile=st.KernelQuantile(), rng=0), clouds),
    "own cost": (lambda X, Y: st.Sliced(st.Linear(), st.Mean(), cost=lambda z: abs(z) + z**2)(X, Y, rng=0), X, Y),
    "trimmed plan": (lambda X, Y: st.sliced_plan(X, Y, quantile=st.TrimmedQuantile(0.1), rng=0).to_dense(), X, Y),
    "stream plan": (lambda X, Y: stream_plan(X, Y), X, Y),
    "convolution": (lambda I: st.convolution_sliced_wasserstein(I[0], I[1], rng=0), images),
    "barycenter": (lambda C: st.sliced_wasserstein(
        st.sliced_wasserstein_barycenter(list(C), rng=0), C[1], rng=1), clouds),
    "transfer map": (lambda X, Z: st.SliceMatchingMap(n_steps=5, rng=0).fit(X, Z).transform(X), X, Z),
    "potentials": (lambda X, Y: st.sliced_potentials(X, Y, theta=theta)[0], X, Y),
    "circle potentials": (lambda S, T, a, b: st.sliced_potentials(S, T, a, b, projection=st.SphereToCircle(), rng=0)[0],
                          S, T, a, b),
    "stream": (stream, X, Y),
    "trimmed": (lambda X, Y, a, b: st.sliced_cost(X, Y, a, b, rng=0, quantile=st.TrimmedQuantile(0.1)), X, Y, a, b),
    "grid": (lambda X, Y: st.sliced_cost(X, Y, rng=0, quantile=st.GridQuantile(37)), X, Y),
    "linear": (lambda X, Y, a, b: st.sliced_cost(X, Y, a, b, rng=0, quantile=st.LinearQuantile(37)), X, Y, a, b),
    "spline": (lambda X, Y, a, b: st.sliced_cost(X, Y, a, b, rng=0, quantile=st.SplineQuantile(37)), X, Y, a, b),
    "kernel": (lambda X, Y, a, b: st.sliced_cost(X, Y, a, b, rng=0, quantile=st.KernelQuantile(0.1, 37)), X, Y, a, b),
}


@pytest.mark.parametrize("name", CASES)
def test_same_as_cpu(name):
    f, *args = CASES[name]
    cpu, gpu = ([torch.as_tensor(np.asarray(z, np.float32)).to(device) for z in args] for device in ("cpu", DEVICE))
    expected, got = torch.as_tensor(f(*cpu)), torch.as_tensor(f(*gpu))
    np.testing.assert_allclose(got.cpu().numpy(), expected.numpy(), rtol=5e-3, atol=2e-4)


@pytest.mark.skipif(DEVICE != "cuda", reason="about cumulative sums on NVIDIA GPUs")
@pytest.mark.parametrize("name", CASES)
def test_deterministic_algorithms(name):
    """PyTorch refuses some sums on a GPU in this mode."""
    f, *args = CASES[name]
    args = [torch.as_tensor(np.asarray(z, np.float32)).to(DEVICE) for z in args]
    expected = torch.as_tensor(f(*args))
    torch.use_deterministic_algorithms(True)
    try:
        got = torch.as_tensor(f(*args))
    finally:
        torch.use_deterministic_algorithms(False)
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("name", ["uniform", "weights", "spherical", "Orlicz", "trimmed", "spline"])
def test_same_gradient_as_cpu(name):
    f, *args = CASES[name]
    grads = []
    for device in ("cpu", DEVICE):
        z = [torch.as_tensor(np.asarray(z, np.float32)).to(device) for z in args]
        z[0].requires_grad_()
        f(*z).backward()
        grads.append(z[0].grad.cpu().numpy())
    assert np.linalg.norm(grads[0] - grads[1]) < 1e-2 * np.linalg.norm(grads[0])


@pytest.mark.parametrize("slicer", ["linear", "mlp"])
def test_learned_slicer(slicer):
    x, y = (torch.tensor(v, dtype=torch.float32, device=DEVICE) for v in (X, Y))
    fitted = st.LearnedSlicer(slicer).fit([(x, y)], n_steps=60)
    plan = fitted.plan(x, y)
    assert fitted.values(x).device.type == plan.w.device.type == DEVICE
    assert fitted.history.min() < fitted.history[0]
    P = plan.to_dense()
    np.testing.assert_allclose(P.sum(1).cpu().numpy(), 1 / n, atol=1e-6)
    np.testing.assert_allclose(P.sum(0).cpu().numpy(), 1 / m, atol=1e-6)
