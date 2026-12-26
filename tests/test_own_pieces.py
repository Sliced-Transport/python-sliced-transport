# SPDX-License-Identifier: MIT
"""Mistakes in projections, samplers and reducers written by the user raise an error."""

import numpy as np
import pytest

import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(30, 3)), rng.normal(size=(20, 3))


class Projection(st.projections.Linear):
    def __init__(self, function):
        super().__init__()
        self.function = function

    def __call__(self, X, theta):
        return self.function(X, theta)


class Sampler(st.SphereIID):
    def sample(self, n_projections, d, *, rng=None, like):
        return super().sample(n_projections, d, rng=rng, like=like)[:1]


class Reducer:
    def __init__(self, function):
        self.function = function

    def __call__(self, costs):
        return self.function(costs)

    def weights(self, costs):
        return costs


@pytest.mark.parametrize("function", [lambda X, theta: X @ theta.T, lambda X, theta: theta[:1] @ X.T,
                                      lambda X, theta: X[:, 0]])
def test_shape_of_a_projection(function):
    with pytest.raises(ValueError, match="one row per projection"):
        st.Sliced(Projection(function), st.Mean())(X, Y, theta=st.SphereIID().sample(8, 3, rng=0, like=X))


def test_library_of_a_projection():
    torch = pytest.importorskip("torch")
    P = Projection(lambda X, theta: np.asarray(theta) @ np.asarray(X).T)
    with pytest.raises(TypeError, match="NumPy array"):
        st.Sliced(P, st.Mean())(torch.tensor(X), torch.tensor(Y), rng=0)


@pytest.mark.parametrize("n_projections", [50, "auto"])
def test_number_of_a_sampler(n_projections):
    with pytest.raises(ValueError, match="must return .* projection parameters"):
        st.sliced_wasserstein(X, Y, sampler=Sampler(), n_projections=n_projections, rng=0)


@pytest.mark.parametrize("function", [lambda costs: costs.mean(), lambda costs: costs])
def test_shape_of_a_reducer(function):
    with pytest.raises(ValueError, match="reduce the last axis"):
        st.Sliced(st.Linear(), Reducer(function))(np.stack([X, X]), np.stack([Y, Y]), rng=0)
