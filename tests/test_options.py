# SPDX-License-Identifier: MIT
"""Options of the ready-made functions: every option is used, or refused with an error."""

import inspect

import numpy as np
import pytest

import sliced_transport as st

RNG = np.random.default_rng(0)
X, Y = RNG.normal(size=(30, 3)), RNG.normal(size=(25, 3)) + 0.5


@pytest.mark.parametrize("reweight", ["projection", "once"])
def test_lifted_unbalanced_in_chunks(reweight):
    options = dict(reg_m=1.0, reweight=reweight, n_projections=12, rng=0)
    value, plan = st.lifted_unbalanced_ot(X, Y, **options)
    value2, plan2 = st.lifted_unbalanced_ot(X, Y, chunk_size=5, **options)
    np.testing.assert_allclose(value2, value, rtol=1e-10)
    np.testing.assert_allclose(plan2.to_dense(), plan.to_dense(), atol=1e-12)
    with pytest.raises((TypeError, ValueError), match="quantile"):
        st.lifted_unbalanced_ot(X, Y, quantile=st.TrimmedQuantile(0.1), **options)


def test_lifted_unbalanced_is_the_recipe():
    value, _ = st.lifted_unbalanced_ot(X, Y, reg_m=1.0, n_projections=12, rng=0)
    recipe, _ = st.lifted_sliced_ot(X, Y, ground_cost="euclidean", solver=st.UnbalancedLineSolver(reg_m=1.0),
                                    n_projections=12, rng=0)
    np.testing.assert_allclose(value, recipe, rtol=1e-12)


NEEDED = {"reg_m": 1.0, "k": 2, "phi": np.expm1, "bandwidth": 1.0, "ground_cost": "euclidean", "eps": 1.0}


def _two_clouds():
    for name in st.__all__:
        f = getattr(st, name)
        if inspect.isfunction(f) and list(inspect.signature(f).parameters)[:2] == ["X", "Y"]:
            yield name


@pytest.mark.parametrize("name", list(_two_clouds()))
def test_every_option_in_a_signature_is_accepted(name):
    """Passing the default of a listed option never fails."""
    f, A, B = getattr(st, name), X, Y
    if "spherical" in name or "stereographic" in name:
        A, B = (Z / np.linalg.norm(Z, axis=1, keepdims=True) for Z in (X, Y))
    if "convolution" in name:
        A = B = RNG.normal(size=(5, 1, 16, 16))
    parameters = inspect.signature(f).parameters
    options = {k: v for k, v in NEEDED.items() if k in parameters and parameters[k].default is inspect.Parameter.empty}
    if "partial" in name:
        options["n_matched"] = 20
    if "n_projections" in parameters:
        options["n_projections"] = 5
    for key, p in parameters.items():
        if p.kind is p.KEYWORD_ONLY and p.default is not p.empty and key not in options:
            f(A, B, **options, **{key: p.default})


def test_min_swgg_search_in_chunks():
    options = dict(n_projections=20, n_steps=3, rng=0)
    assert st.min_swgg(X, Y, chunk_size=6, **options) == pytest.approx(st.min_swgg(X, Y, **options), rel=1e-12)


@pytest.mark.parametrize("library", ["numpy", "torch"])
def test_optimized_direction_keeps_the_precision(library):
    A, B = X.astype(np.float32), Y.astype(np.float32)
    if library == "torch":
        torch = pytest.importorskip("torch")
        A, B = torch.tensor(A), torch.tensor(B)
    result = st.optimize_lifted_slice(A, B, n_projections=2, n_steps=10, rng=0)
    assert float(result.value) < float(result.initial_value)
    assert result.theta.dtype == A.dtype
    A @ result.theta.T


def test_vertical_lists_its_sampler():
    assert "sampler" in inspect.signature(st.vertical_sliced_wasserstein).parameters


def test_observable_refuses_the_options_of_networks():
    pytest.importorskip("torch")
    from sliced_transport.nonlinear import observable_wasserstein

    names = inspect.signature(observable_wasserstein).parameters
    for name in ("model", "n_functions", "start", "depth", "width", "orthonormalize"):
        assert name not in names
        with pytest.raises(TypeError, match=name):
            observable_wasserstein(X, Y, **{name: 1})


@pytest.mark.parametrize("option", ["solver", "cost"])
def test_lifted_unbalanced_names_itself(option):
    X = np.random.default_rng(0).normal(size=(6, 2))
    with pytest.raises(TypeError, match=f"lifted_unbalanced_ot takes no {option}"):
        st.lifted_unbalanced_ot(X, X, reg_m=1.0, **{option: 2})
