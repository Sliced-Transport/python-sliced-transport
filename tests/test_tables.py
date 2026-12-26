# SPDX-License-Identifier: MIT
"""Clouds and weights as masked arrays, pandas tables and unusual NumPy arrays."""

import numpy as np
import pytest

import sliced_transport as st

RNG = np.random.default_rng(0)
X, Y = RNG.normal(size=(9, 3)), RNG.normal(size=(7, 3)) + 1
W = np.ma.masked_greater(RNG.dirichlet(np.ones(9)), 0.1)
COST = np.ma.masked_greater(((X[:, None] - Y) ** 2).sum(-1), 4)

MASKED = {
    "weights in a list": lambda: st.pairwise_sliced_wasserstein([X, Y], a=[W, None], rng=0),
    "a cloud in a list": lambda: st.sliced_wasserstein([X, np.ma.masked_greater(X, 1)], X, rng=0),
    "a cost matrix": lambda: st.sliced_regularized_ot(X, Y, eps=0.5, ground_cost=COST),
    "weights": lambda: st.sliced_wasserstein(X, Y, W, rng=0),
}


@pytest.mark.parametrize("name", MASKED)
def test_masked_entries_are_refused(name):
    with pytest.raises(ValueError, match="masked entries"):
        MASKED[name]()


def _cloud(library):
    """The first cloud as an array of one library."""
    if library == "numpy":
        return X
    if library == "torch":
        return pytest.importorskip("torch").tensor(X)
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    return jax.numpy.asarray(X)


@pytest.mark.parametrize("library", ["numpy", "torch", "jax"])
@pytest.mark.filterwarnings("error")
def test_unusual_arrays_next_to_every_library(library):
    first = _cloud(library)
    theta = st.SphereIID().sample(8, 3, rng=0, like=X)
    exact = st.sliced_cost(X, Y, theta=theta)
    frozen = Y.copy()
    frozen.setflags(write=False)
    for other in (Y.astype(object), Y[::-1], Y.astype(">f8"), frozen, np.asfortranarray(Y)):
        np.testing.assert_allclose(float(st.sliced_cost(first, other, theta=theta)), exact, rtol=1e-12)
    dates = np.array([[np.datetime64("2020-01-01")] * 3] * 4, object)
    with pytest.raises(TypeError, match="dates"):
        st.sliced_cost(first, dates, theta=theta)


@pytest.mark.parametrize("library", ["numpy", "torch", "jax"])
def test_pandas_tables(library):
    pd = pytest.importorskip("pandas")
    first = _cloud(library)
    table = pd.DataFrame(Y, columns=list("abc")).assign(flag=[True, False] * 3 + [True])
    first = first[:, [0, 1, 2, 2]]
    theta = st.SphereIID().sample(8, 4, rng=0, like=X)
    exact = st.sliced_cost(X[:, [0, 1, 2, 2]], table.to_numpy(float), theta=theta)
    np.testing.assert_allclose(float(st.sliced_cost(first, table, theta=theta)), exact, rtol=1e-12)
    assert st.SphereIID().sample(4, 3, rng=0, like=table).shape == (4, 3)


def test_two_penalties_as_an_array():
    pair, array = (st.sliced_unbalanced_ot(X, Y, reg_m=r, rng=0) for r in ((1.0, 2.0), np.array([1.0, 2.0])))
    assert pair == array
