# SPDX-License-Identifier: MIT
"""float32 points give float32 results, also with NumPy 1.x, where a float32 number times a Python float is float64."""

import dataclasses

import numpy as np
import pytest

import sliced_transport as st

_RNG = np.random.default_rng(0)


def _normal(*shape):
    return _RNG.normal(size=shape).astype(np.float32)


def _sphere(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


X, Y, Z = _normal(40, 3), _normal(30, 3) + 1, _normal(40, 3)
A, B = np.full(40, 1 / 40, np.float32), np.full(30, 1 / 30, np.float32)
U, V, T1, T2 = X[:, 0], Y[:, 0], _RNG.random(40).astype(np.float32), _RNG.random(30).astype(np.float32)
IMAGES = _normal(8, 1, 8, 8), _normal(8, 1, 8, 8)

CALLS = {
    "sliced_wasserstein": lambda *w: st.sliced_wasserstein(X, Y, *w, rng=0),
    "sliced_wasserstein, p=1": lambda *w: st.sliced_wasserstein(X, Y, *w, p=1, rng=0),
    "sliced_wasserstein, p=3": lambda *w: st.sliced_wasserstein(X, Y, *w, p=3, rng=0),
    "sliced_wasserstein, plain": lambda *w: st.sliced_wasserstein(X, Y, *w, split_mean=False, rng=0),
    "sliced_wasserstein, estimated": lambda *w: st.sliced_wasserstein(X, Y, *w, split_mean="estimated", rng=0),
    "sliced_wasserstein, exact": lambda *w: st.sliced_wasserstein(X, Y, *w, split_mean=True, rng=0),
    "sliced_wasserstein, chunks": lambda *w: st.sliced_wasserstein(X, Y, *w, chunk_size=10, rng=0),
    "sliced_wasserstein, auto": lambda *w: st.sliced_wasserstein(X, Y, *w, n_projections="auto", rng=0),
    "sliced_cost": lambda *w: st.sliced_cost(X, Y, *w, rng=0),
    "sliced_cost, h": lambda *w: st.sliced_cost(X, Y, *w, cost=lambda z: z ** 4, rng=0),
    "sliced_cost_details": lambda *w: st.sliced_cost_details(X, Y, *w, rng=0),
    "energy_based": lambda *w: st.energy_based_sliced_wasserstein(X, Y, *w, rng=0),
    "max_sliced": lambda *w: st.max_sliced_wasserstein(X, Y, *w),
    "max_k_sliced": lambda *w: st.max_k_sliced_wasserstein(X, Y, *w, k=2),
    "optimal": lambda *w: st.optimal_sliced_wasserstein(X, Y, *w),
    "optimize_slices": lambda *w: st.optimize_slices(X, Y, *w),
    "fast": lambda *w: st.fast_sliced_wasserstein(X, Y, *w),
    "cdf": lambda *w: st.cdf_sliced_wasserstein(X, Y, *w, rng=0),
    "orlicz": lambda *w: st.sliced_orlicz_wasserstein(X, Y, *w, phi=lambda t: t ** 2, rng=0),
    "orlicz, p=2": lambda *w: st.sliced_orlicz_wasserstein(X, Y, *w, p=2, rng=0),
    "min_swgg": lambda *w: st.min_swgg(X, Y, *w, rng=0),
    "lifted_sliced_ot": lambda *w: st.lifted_sliced_ot(X, Y, *w, ground_cost="euclidean", rng=0),
    "expected": lambda *w: st.expected_sliced_transport(X, Y, *w, rng=0),
    "Lifted, softmin": lambda *w: st.Lifted(st.Linear(), st.Softmin(0.1), "euclidean")(X, Y, *w, rng=0),
    "Sliced, max": lambda *w: st.Sliced(st.Linear(), st.Max())(X, Y, *w, rng=0),
    "Sliced, smallest": lambda *w: st.Sliced(st.Linear(), st.SmallestK(3))(X, Y, *w, rng=0),
    "sliced_plan": lambda *w: st.sliced_plan(X, Y, *w, rng=0),
    "sliced_barycentric": lambda *w: st.sliced_barycentric(X, Y, *w, rng=0),
    "sliced_potentials": lambda *w: st.sliced_potentials(X, Y, *w, rng=0),
    "sliced_regularized": lambda *w: st.sliced_regularized_ot(X, Y, *w, eps=0.5, return_plan=True, rng=0),
    "gromov": lambda *w: st.sliced_gromov_wasserstein(X, Y, *w, rng=0),
    "gromov, details": lambda *w: st.sliced_gromov_wasserstein(X, Y, *w, rng=0, return_details=True),
    "lifted_gromov": lambda *w: st.lifted_gromov_wasserstein(X, Y, *w, rng=0),
    "partial": lambda: st.sliced_partial_ot(X, Y, n_matched=20, rng=0),
    "lifted_partial": lambda: st.lifted_partial_ot(X, Y, n_matched=20, rng=0),
    "partial, sphere": lambda: st.sliced_partial_ot(_sphere(X), _sphere(Y), n_matched=9, p=1,
                                                    projection=st.SphereToCircle(), rng=0),
    "unbalanced": lambda *w: st.unbalanced_sliced_ot(X, Y, *w, reg_m=1.0, rng=0),
    "lifted_unbalanced": lambda *w: st.lifted_unbalanced_ot(X, Y, *w, reg_m=1.0, rng=0),
    "spherical": lambda *w: st.spherical_sliced_wasserstein(_sphere(X), _sphere(Y), *w, rng=0),
    "linear_spherical": lambda *w: st.linear_spherical_sliced_ot(_sphere(X), _sphere(Y), *w, rng=0),
    "spherical, uniform": lambda: st.spherical_sliced_wasserstein_uniform(_sphere(X), rng=0),
    "convolution": lambda: st.convolution_sliced_wasserstein(*IMAGES, rng=0),
    "multimarginal": lambda: st.sliced_multimarginal_wasserstein([X, Y, Z], rng=0),
    "barycenter": lambda: st.sliced_wasserstein_barycenter([X, Y], rng=0),
    "pairwise": lambda: st.pairwise_sliced_wasserstein([X, Y, Z], rng=0),
    "kernel": lambda: st.sliced_wasserstein_kernel([X, Y, Z], gamma=1.0, rng=0),
    "embedding": lambda: st.sliced_wasserstein_embedding([X, Y, Z], rng=0),
    "vertical": lambda: st.vertical_sliced_wasserstein([X, Y], [Z, X], bandwidth=1.0, rng=0),
    "sketch": lambda: st.sketch_sliced_wasserstein(st.sliced_sketch(X, rng=0), st.sliced_sketch(Y, rng=0),
                                                   return_bounds=True),
    "stream": lambda: _streams(),
    "map": lambda: st.SliceMatchingMap().fit(X, Y).transform(Z),
    "solve_line": lambda *w: st.solve_line(U, V, *w, return_plan=True),
    "solve_line, p=3": lambda *w: st.solve_line(U, V, *w, cost=3),
    "solve_circle": lambda *w: st.solve_circle(T1, T2, *w),
    "solve_circle, p=1": lambda *w: st.solve_circle(T1, T2, *w, cost=1),
    "line_potentials": lambda *w: st.line_potentials(U, V, *w),
    "solve_gromov_line": lambda *w: st.solve_gromov_line(U, V, *w),
    **{type(q).__name__: lambda *w, q=q: st.sliced_wasserstein(X, Y, *w, quantile=q, rng=0)
       for q in (st.TrimmedQuantile(0.1), st.KernelQuantile(), st.SplineQuantile(), st.LinearQuantile())},
}


def _streams():
    mu = st.SlicedStream(3, rng=0, like=X)
    nu = mu.twin().update(Y)
    return st.stream_sliced_wasserstein(mu.update(X), nu), st.stream_sliced_plan(mu, nu, X, Y)


def _dtypes(result, name=""):
    if isinstance(result, (np.ndarray, np.generic)):
        yield name, result.dtype
    elif isinstance(result, (tuple, list)):
        for k, part in enumerate(result):
            yield from _dtypes(part, f"{name}[{k}]")
    elif dataclasses.is_dataclass(result):
        for field in dataclasses.fields(result):
            yield from _dtypes(getattr(result, field.name), f"{name}.{field.name}")


@pytest.mark.parametrize("weights", [(), (A, B)], ids=["uniform", "weights"])
@pytest.mark.parametrize("name", CALLS)
def test_float32_points_give_float32_results(name, weights):
    call = CALLS[name]
    if weights and not call.__code__.co_flags & 0x04:
        pytest.skip("no weights here")
    found = [(part, dtype) for part, dtype in _dtypes(call(*weights)) if dtype.kind == "f"]
    assert found and all(dtype == np.float32 for _, dtype in found), found
