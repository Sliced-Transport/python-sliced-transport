# SPDX-License-Identifier: MIT
"""Points outside the domain of a projection, and incomplete pieces, give an error that says what to do."""

import warnings

import numpy as np
import pytest
from _arrays import BACKENDS
from _arrays import as_b as convert

import sliced_transport as st
from sliced_transport import lifted, projections
from sliced_transport.gmm import sliced_mixture_wasserstein

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(30, 3)), rng.normal(size=(30, 3)) + 1
Z = rng.normal(size=(20, 40, 4))
S = Z.transpose(0, 2, 1) @ Z / 40


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("P", [projections.SPDLogEuclidean(), projections.SPDLogCholesky(),
                               projections.SPDAffineInvariant()], ids=repr)
@pytest.mark.usefixtures("jax_on_cpu")
def test_matrices_must_be_symmetric_positive_definite(backend, P):
    def distance(M, N=S):
        M, N = (convert(np.reshape(z, (len(z), -1)), backend) for z in (M, N))
        theta = convert(P.default_sampler().sample(4, N.shape[1], rng=0, like=np.zeros(1)), backend)
        return float(st.sliced_wasserstein(M, N, projection=P, theta=theta))

    assert np.isfinite(distance(S))
    H = np.eye(4) - 1 / 4
    singular = S.copy()
    singular[7] = H @ S[7] @ H
    with pytest.raises(ValueError, match="row 7 of X is not positive definite"):
        distance(singular)
    with pytest.raises(ValueError, match="row 7 of Y is not positive definite"):
        distance(S, singular)
    with pytest.raises(ValueError, match="row 0 of X is not positive definite"):
        distance(-S)
    with pytest.raises(ValueError, match="not a symmetric matrix"):
        distance(np.triu(S))


def test_the_upper_triangle_of_8x8_matrices_is_not_a_6x6_matrix():
    A = rng.normal(size=(20, 60, 8))
    C = A.transpose(0, 2, 1) @ A / 60
    i, j = np.triu_indices(8)
    with pytest.raises(ValueError, match="not only a triangle"):
        st.sliced_wasserstein(C[:, i, j], C[:, i, j], projection=projections.SPDLogEuclidean())


def test_float32_covariances_pass():
    A = rng.normal(size=(20, 200, 8)) * np.logspace(-2, 1, 8)
    C = (A.transpose(0, 2, 1) @ A / 200).reshape(20, -1)
    P = projections.SPDLogEuclidean()
    theta = P.default_sampler().sample(10, 64, rng=0, like=C)
    d64 = st.sliced_wasserstein(C[:10], C[10:], projection=P, theta=theta)
    normal = A / np.logspace(-2, 1, 8)
    C32 = (normal.transpose(0, 2, 1) @ normal / 200).reshape(20, -1).astype(np.float32)
    assert np.isfinite(d64)
    assert np.isfinite(st.sliced_wasserstein(C32[:10], C32[10:], projection=P, rng=0))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ["busemann", "geodesic"])
@pytest.mark.usefixtures("jax_on_cpu")
def test_points_outside_the_poincare_ball(backend, kind):
    ball = 0.2 * np.clip(rng.normal(size=(30, 2)), -3, 3)
    out = ball.copy()
    out[17] = [1.01, 0]
    P, theta = projections.Poincare(kind), convert(np.eye(2), backend)
    good, bad = convert(ball, backend), convert(out, backend)
    assert np.isfinite(float(st.sliced_wasserstein(good, good, projection=P, theta=theta)))
    with pytest.raises(ValueError, match="row 17 of X is outside the Poincare ball: its norm is 1.01"):
        st.sliced_wasserstein(bad, good, projection=P, theta=theta)
    with pytest.raises(ValueError, match="cloud 1 is outside the Poincare ball"):
        st.pairwise_sliced_wasserstein([good, bad], projection=P, theta=theta)
    with pytest.raises(ValueError, match="row 17 of Y"):
        st.lifted_sliced_ot(good, bad, ground_cost=lifted.PoincareDistance(2), theta=theta)
    half = projections.Poincare(kind, curvature=-4)
    with pytest.raises(ValueError, match="below 0.5"):
        st.sliced_wasserstein(convert(ball * 0 + 0.4, backend), good, projection=half, theta=theta)


def test_points_off_the_hyperboloid():
    s = rng.normal(size=(30, 2)) * 3
    good = np.c_[np.sqrt(1 + (s ** 2).sum(1)), s]
    P = projections.Lorentz()
    assert np.isfinite(st.sliced_wasserstein(good, good.astype(np.float32), projection=P, rng=0))
    for bad in (np.c_[s, good[:, 0]], good * [-1, 1, 1], good + [1, 0, 0]):
        with pytest.raises(ValueError, match="not on the hyperboloid"):
            st.sliced_wasserstein(bad, good, projection=P, rng=0)


def test_the_sphere_ground_cost_needs_unit_vectors():
    with pytest.raises(ValueError, match="unit sphere"):
        st.Lifted(st.Linear(), st.Min(), "sphere_geodesic")(X, Y, rng=0)


def test_components_are_checked_with_their_columns():
    P = projections.HierarchicalHybrid([(projections.SPDLogEuclidean(), 16), (st.Linear(), 3)])
    good = np.c_[S.reshape(20, -1), X[:20]]
    assert np.isfinite(st.sliced_wasserstein(good, good, projection=P, rng=0))
    with pytest.raises(ValueError, match=r"X\[:, 0:16\]"):
        st.sliced_wasserstein(np.c_[X[:20], S.reshape(20, -1)], good, projection=P, rng=0)
    for make in (projections.HierarchicalHybrid, lifted.HybridDistance):
        with pytest.raises(TypeError, match="list of pairs"):
            make([st.Linear(), st.Linear()])


@pytest.mark.filterwarnings("error")
def test_radians_on_the_circle_give_a_warning():
    u, v = rng.uniform(-np.pi, np.pi, 50), rng.uniform(-np.pi, np.pi, 50)
    with pytest.warns(UserWarning, match="fractions of a turn"):
        st.solve_circle(u, v)
    st.solve_circle(u / (2 * np.pi), v / (2 * np.pi))


def test_a_matrix_of_ground_costs_is_refused():
    def all_pairs(x, y):
        return ((x[:, None] - y[None]) ** 2).sum(-1)

    with pytest.raises(ValueError, match="pair by pair"):
        st.Lifted(st.Linear(), st.Min(), all_pairs)(X, Y, rng=0)


def test_unfinished_pieces():
    with pytest.raises(TypeError, match="Write your own piece"):
        st.Sliced(lambda X, theta: X @ theta)(X, Y, rng=0)

    class Sum:
        def __call__(self, costs):
            return costs.sum(-1)

        def weights(self, costs):
            return np.ones_like(costs)

    for chunk_size in (None, 7):
        with pytest.raises(ValueError, match="must sum to 1"):
            st.sliced_plan(X, Y, reduce=Sum(), rng=0, chunk_size=chunk_size)


def test_automatic_projections_with_an_own_sampler():
    class Dependent:
        def param_shape(self, d):
            return (d,)

        def sample(self, n_projections, d, *, rng=None, like):
            return st.SphereIID().sample(n_projections, d, rng=rng, like=like)

    class Independent(Dependent):
        iid = True

    with pytest.raises(ValueError, match="iid = True"):
        st.sliced_wasserstein(X, Y, sampler=Dependent(), n_projections="auto", rng=0)
    assert np.isfinite(st.sliced_wasserstein(X, Y, sampler=Independent(), n_projections="auto", rng=0))


@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.usefixtures("jax_on_cpu")
def test_a_concave_cost_is_refused_on_the_cpu(backend):
    x, y, theta = (convert(z, backend) for z in (X, Y, np.eye(3)))
    with pytest.raises(ValueError, match="must be convex"):
        st.sliced_cost(x, y, cost=lambda z: abs(z) ** 0.5, theta=theta)
    value = st.sliced_cost(x, y, cost=lambda z: abs(z) + z ** 2, theta=theta)
    assert np.isclose(float(value), st.sliced_cost(X, Y, cost=lambda z: abs(z) + z ** 2, theta=np.eye(3)))


def test_the_convexity_check_leaves_transformations_alone():
    jax = pytest.importorskip("jax")
    torch = pytest.importorskip("torch")

    def value(x, lib, y, theta):
        return st.sliced_cost(x, y, cost=lambda z: abs(z) + z ** 2, theta=theta)

    y, theta = jax.numpy.asarray(Y), jax.numpy.eye(3)
    assert np.isfinite(jax.jit(jax.grad(lambda x: value(x, jax, y, theta)))(jax.numpy.asarray(X))).all()
    ty, ttheta = torch.as_tensor(Y), torch.eye(3, dtype=torch.float64)
    grad = torch.func.grad(lambda x: value(x, torch, ty, ttheta))(torch.as_tensor(X))
    assert torch.isfinite(grad).all()


@pytest.mark.parametrize("function, options, hint", [
    (st.sliced_partial_ot, {"n_matched": 5}, "use lifted_partial_ot"),
    (st.lifted_partial_ot, {"n_matched": 5}, "always returns the plan"),
    (st.sliced_unbalanced_ot, {"reg_m": 1.0}, "use lifted_unbalanced_ot"),
    (st.lifted_unbalanced_ot, {"reg_m": 1.0}, "always returns the plan"),
], ids=lambda x: getattr(x, "__name__", ""))
def test_options_of_partial_and_unbalanced_ot(function, options, hint):
    with pytest.raises(TypeError, match=hint):
        function(X, Y, return_plan=True, **options)
    with pytest.raises((TypeError, ValueError), match="quantile"):
        function(X, Y, quantile=st.TrimmedQuantile(0.1), **options)


def test_almost_no_mass_left_gives_a_warning():
    for return_weights in (False, True):
        with pytest.warns(UserWarning, match="reg_m is small"):
            st.unbalanced_sliced_ot(1000 * X, 1000 * Y + 9000, reg_m=1.0, rng=0, return_weights=return_weights)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            st.unbalanced_sliced_ot(X, Y, reg_m=1.0, rng=0, return_weights=return_weights)


def test_the_cost_as_temperature_makes_the_energy_based_distance_independent_of_the_unit():
    values = [float(st.energy_based_sliced_wasserstein(u * X, u * Y, temperature=st.sliced_cost(u * X, u * Y, rng=0), rng=0)) / u
              for u in (1.0, 1000.0, 0.01)]
    np.testing.assert_allclose(values, values[0], rtol=1e-9)
    for wrong in (np.ones(3), "large", None):
        with pytest.raises(TypeError, match="temperature must be one number"):
            st.Softmax(wrong)


def test_weights_in_a_dict_and_missing_values_of_pandas():
    with pytest.raises(TypeError, match=r"list\(weights.values\(\)\)"):
        st.sliced_wasserstein_barycenter([X, Y], weights={"x": 1, "y": 2}, rng=0)
    with pytest.raises(TypeError, match=r"list\(weights.values\(\)\)"):
        st.pairwise_sliced_wasserstein([X, Y], a={"x": np.ones(30), "y": np.ones(30)}, rng=0)
    pd = pytest.importorskip("pandas")
    table = pd.DataFrame({"a": pd.array([1, 2, None], dtype="Int64"), "b": [1.0, 2.0, 3.0]})
    with pytest.raises(TypeError, match="pd.NA"):
        st.sliced_wasserstein(table, table, rng=0)
    with pytest.raises(ValueError, match="intensities"):
        st.SliceMatchingMap().fit(rng.normal(size=(2, 8, 8)), rng.normal(size=(2, 8, 8)))


@pytest.mark.parametrize("n", [24, 40, 56])
def test_equal_weights_give_the_embedding_without_weights(n):
    cloud = rng.normal(size=(n, 5))
    plain = st.sliced_wasserstein_embedding([cloud], rng=0)
    assert np.array_equal(plain, st.sliced_wasserstein_embedding([cloud], [np.full(n, 1 / n)], rng=0))
    with pytest.raises(ValueError, match="goes in a list"):
        st.sliced_wasserstein_embedding(cloud, rng=0)


def test_float32_covariances_are_accepted_with_float64_means():
    """Covariances computed in float32 are symmetric up to the rounding of float32, whatever the precision of the means."""
    A = np.random.default_rng(0).normal(size=(40, 6, 9))
    S = (A @ A.swapaxes(-1, -2) / 9 * (1 + 5e-6 * np.triu(np.ones((6, 6))))).astype(np.float32)
    assert st.GaussianMixture(np.full(40, 1 / 40), np.zeros((40, 6)), S).covariances.shape == (40, 6, 6)


def test_float32_covariances_with_a_large_condition_number():
    """The limit for singular matrices leaves room for covariances that float32 represents well."""
    g, values = np.random.default_rng(0), []
    Q = np.linalg.qr(g.normal(size=(2, 4, 50, 50)))[0]
    S = (Q * np.geomspace(1 / 3e4, 1, 50)) @ Q.swapaxes(-1, -2)
    for dtype in (np.float32, np.float64):
        mixtures = [st.GaussianMixture(np.full(4, 0.25, dtype), np.zeros((4, 50), dtype), z.astype(dtype))
                    for z in (S + S.swapaxes(-1, -2)) / 2]
        values.append(sliced_mixture_wasserstein(*mixtures, projection="mix", rng=0))
    np.testing.assert_allclose(*values, rtol=1e-3)
