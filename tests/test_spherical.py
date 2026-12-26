# SPDX-License-Identifier: MIT
"""Linear circular OT, linear and stereographic spherical sliced distances, and the distance to the uniform measure."""

import numpy as np
import pytest
from _arrays import BACKENDS, jax, torch
from _arrays import as_b as to_b

import sliced_transport as st

ot = pytest.importorskip("ot")


to_np = np.asarray

gen = np.random.default_rng(0)


def unit(Z):
    return Z / np.linalg.norm(Z, axis=-1, keepdims=True)


X, Y = unit(gen.normal(size=(40, 3)) + [1, 0, 0]), unit(gen.normal(size=(30, 3)) + [0, 1, 0])
a, b = gen.dirichlet(np.ones(40)), gen.dirichlet(np.ones(30))
frames = st.StiefelIID(2).sample(20, 3, rng=0, like=X)
U, V = st.SphereToCircle()(X, frames), st.SphereToCircle()(Y, frames)


def displacement(t, w, x):
    """Optimal displacement from the uniform measure, F^{-1}(x - mean + 1/2) - x, at the points x."""
    order = np.argsort(t)
    t, w = t[order], w[order]
    level = x - t @ w + 0.5
    turn = np.floor(level)
    return t[np.minimum(np.searchsorted(np.cumsum(w), level - turn), len(t) - 1)] + turn - x


def lcot(p, wu, wv):
    grid = (np.arange(200_000) + 0.5) / 200_000
    gaps = [displacement(u, wu, grid) - displacement(v, wv, grid) for u, v in zip(U, V)]
    return np.array([np.mean(np.abs(z - np.round(z)) ** p) for z in gaps])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("p", [1, 2, 3])
@pytest.mark.parametrize("weighted", [False, True])
def test_linear_circle_solver_is_the_definition(backend, p, weighted):
    wu, wv = (a, b) if weighted else (np.full(40, 1 / 40), np.full(30, 1 / 30))
    weights = (to_b(a, backend), to_b(b, backend)) if weighted else ()
    got = to_np(st.LinearCircleSolver(p).solve(to_b(U, backend), to_b(V, backend), *weights).cost)
    np.testing.assert_allclose(got, lcot(p, wu, wv), rtol=1e-4)


def test_linear_circle_cost_is_at_least_the_exact_one_and_prices_its_plan():
    out = st.LinearCircleSolver(2).solve(U, V, a, b, return_plan=True)
    assert (out.cost >= st.solve_circle(U, V, a, b, cost=2).cost - 1e-12).all()
    for u, v, cost, P in zip(U, V, out.cost, out.plan.to_dense()):
        gap = np.abs(u[:, None] - v[None, :])
        np.testing.assert_allclose(cost, (P * np.minimum(gap, 1 - gap) ** 2).sum(), rtol=1e-10)
        np.testing.assert_allclose(P.sum(1), a, atol=1e-12)
        np.testing.assert_allclose(P.sum(0), b, atol=1e-12)


def test_linear_spherical_is_close_to_pot():
    S, T = unit(gen.normal(size=(600, 3)) + [1, 0, 0]), unit(gen.normal(size=(500, 3)) + [0, 1, 0])
    np.testing.assert_allclose(st.linear_spherical_sliced_ot(S, T, theta=frames),
                               ot.linear_sliced_wasserstein_sphere(S, T, n_projections=20, projections=frames), rtol=5e-3)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("weights", [None, a])
def test_distance_to_the_uniform_measure(backend, weights):
    """The closed form is the limit of the distance to an even grid of the circle, and scales out the total mass."""
    grid = np.tile((np.arange(4000) + 0.5) / 4000, (20, 1))
    exact = np.sqrt(st.solve_circle(U, grid, weights, None if weights is None else np.full(4000, 1 / 4000)).cost.mean())
    w = None if weights is None else to_b(3 * weights, backend)
    got = st.spherical_sliced_wasserstein_uniform(to_b(X, backend), w, theta=to_b(frames, backend))
    np.testing.assert_allclose(to_np(got), exact, rtol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_stereographic_is_the_formula_of_the_paper(backend):
    """phi(s) = s' / (1 - s_d), then arccos((1 - |x|^2) / (1 + |x|^2)) x / |x|, divided by pi."""
    ball = X[:, :2] / (1 - X[:, 2:])
    r = np.linalg.norm(ball, axis=1, keepdims=True)
    ball = np.arccos((1 - r ** 2) / (1 + r ** 2)) / np.pi * ball / r
    v = unit(gen.normal(size=(6, 2)))
    expected, v3, pole = v @ ball.T, np.c_[v, np.zeros(6)], np.array([0.0, 0.0, 1.0])
    P = st.projections.Stereographic(2 * pole)
    np.testing.assert_allclose(to_np(P(to_b(X, backend), to_b(v3, backend))), expected, atol=1e-12)
    np.testing.assert_allclose(P(X, v3 + pole), expected, atol=1e-12)
    R = np.linalg.qr(gen.normal(size=(3, 3)))[0]
    theta = np.stack([v3 @ R, np.tile(pole @ R, (6, 1))], -1)
    np.testing.assert_allclose(to_np(st.projections.Stereographic()(to_b(X @ R, backend), to_b(theta, backend))),
                               expected, atol=1e-12)


def test_stereographic_at_the_poles():
    P = st.projections.Stereographic([0, 0, 1])
    np.testing.assert_allclose(P(np.array([[0, 0, 1.0], [0, 0, -1.0], [1, 0, 0]]), np.array([[1.0, 0, 0]])), [[1, 0, 0.5]])
    with pytest.raises(ValueError, match="dimension 4"):
        st.stereographic_sliced_wasserstein(np.eye(4), np.eye(4), pole=[0, 0, 1])
    with pytest.raises(ValueError, match="pole must have shape"):
        st.projections.Stereographic(np.eye(3))
    assert "pole" in repr(P) and repr(st.projections.Stereographic()) == "Stereographic()"


def test_lifted_versions_are_upper_bounds():
    exact = ot.emd2(a, b, np.arccos(np.clip(X @ Y.T, -1, 1)) ** 2) ** 0.5
    for lifted in (st.Lifted(st.projections.Stereographic(), st.Min(), "sphere_geodesic"),
                   st.Lifted(st.SphereToCircle(), st.Min(), "sphere_geodesic", solver=st.LinearCircleSolver(2))):
        value, plan = lifted(X, Y, a, b, rng=0, return_plan=True)
        assert value >= exact
        np.testing.assert_allclose(plan.to_dense().sum(1), a, atol=1e-12)


@pytest.mark.skipif(torch is None, reason="needs PyTorch")
@pytest.mark.parametrize("f", [st.linear_spherical_sliced_ot, st.stereographic_sliced_wasserstein])
def test_gradients(f):
    x, y, wx, wy = (torch.tensor(z, requires_grad=True) for z in (X[:7], Y[:5], gen.normal(size=7), gen.normal(size=5)))
    theta = torch.tensor(frames[:4])

    def value(x, y, wx, wy):
        return f(x / x.norm(dim=1, keepdim=True), y / y.norm(dim=1, keepdim=True), wx.softmax(0), wy.softmax(0), theta=theta)

    assert torch.autograd.gradcheck(value, (x, y, wx, wy))


@pytest.mark.skipif(jax is None, reason="needs JAX")
@pytest.mark.parametrize("f", [st.linear_spherical_sliced_ot, st.stereographic_sliced_wasserstein])
def test_jit(f):
    jitted = jax.jit(lambda x, y: f(x, y, theta=to_b(frames, "jax")))
    np.testing.assert_allclose(jitted(to_b(X, "jax"), to_b(Y, "jax")), f(X, Y, theta=frames), rtol=1e-10)


def test_named_functions_are_the_written_out_ones():
    np.testing.assert_array_equal(
        st.linear_spherical_sliced_ot(X, Y, rng=0),
        st.Sliced(st.SphereToCircle(), st.Mean(), solver=st.LinearCircleSolver())(X, Y, rng=0))
    np.testing.assert_array_equal(st.stereographic_sliced_wasserstein(X, Y, rng=0),
                                  st.Sliced(st.projections.Stereographic(), st.Mean())(X, Y, rng=0))
    with pytest.raises(TypeError, match="fixes solver"):
        st.linear_spherical_sliced_ot(X, Y, solver=st.CircleSolver())
    assert "LinearCircleSolver" in repr(st.LinearCircleSolver())


def test_uniform_distance_refuses_missing_values():
    X = np.eye(3)
    X[1, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        st.spherical_sliced_wasserstein_uniform(X, rng=0)


def test_points_orthogonal_to_a_great_circle_have_a_zero_gradient():
    torch = pytest.importorskip("torch")
    e = torch.eye(3, dtype=torch.float64)
    x = e[2:].clone().requires_grad_()
    st.spherical_sliced_wasserstein(x, e[:1], theta=e[None, :, :2]).backward()
    assert torch.equal(x.grad, torch.zeros(1, 3, dtype=torch.float64))
