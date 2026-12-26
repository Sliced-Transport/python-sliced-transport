# SPDX-License-Identifier: MIT
"""Corner cases of the 1D solvers: costs that are not even, that overflow, points and clouds without mass."""

import numpy as np
import pytest

import sliced_transport as st


def _uneven(d):
    return d + d**2


def test_costs_that_are_not_even_are_refused_on_the_circle():
    u, v = np.array([0.1, 0.4]), np.array([0.9, 0.5])
    for call in (lambda: st.solve_circle(u, v, cost=_uneven), lambda: st.circle_potentials(u, v, cost=_uneven),
                 lambda: st.LinearCircleSolver(_uneven).solve(u, v)):
        with pytest.raises(ValueError, match=r"h\(-z\) = h\(z\)"):
            call()
    f, g = st.circle_potentials(u, v, cost=lambda d: abs(d) + d**2)
    np.testing.assert_allclose(f.mean() + g.mean(), st.solve_circle(u, v, cost=lambda d: abs(d) + d**2).cost)


@pytest.mark.parametrize("backend", ["numpy", "torch", "jax"])
def test_cost_that_overflows_where_no_mass_moves(backend):
    lib = np if backend == "numpy" else pytest.importorskip("torch" if backend == "torch" else "jax.numpy")
    new = lib.tensor if backend == "torch" else lib.asarray
    u, w = new([0.0, 100.0]), new([0.5, 0.5])

    def h(z):
        return lib.cosh(z * 8)

    np.testing.assert_allclose(float(st.solve_line(u, u, w, w, cost=h).cost), 1)
    if backend == "torch":
        u = u.clone().requires_grad_()
        st.solve_line(u, new([0.0, 100.1]), w, w, cost=h).cost.backward()
        np.testing.assert_allclose(u.grad[0], 0, atol=1e-6)
        np.testing.assert_allclose(u.grad[1], 4 * np.sinh(-0.8), rtol=1e-3)


def test_a_cost_of_the_user_is_evaluated_once_per_part():
    rng, sizes = np.random.default_rng(0), []

    def h(z):
        sizes.append(np.size(z))
        return np.log(np.cosh(z))

    u, v = rng.normal(size=(3, 200)), rng.normal(size=(3, 150))
    st.solve_line(u, v, cost=h)
    assert sum(size == u.size for size in sizes) == 1


def test_quantile_at_level_zero_is_the_first_point_with_mass():
    x, w = np.array([-100.0, 1, 2, 90]), np.array([0, 0.5, 0.5, 0])
    np.testing.assert_array_equal(st.quantile(x, np.array([0, 0.5, 1.0]), w), [1, 1, 2])
    np.testing.assert_array_equal(st.quantile(x, np.array([0.0, 1.0])), [-100, 90])


def test_clouds_without_mass():
    X, zero = np.arange(6.0).reshape(3, 2), np.zeros(3)
    for cost in (2, st.Orlicz(st.costs.HuberN(1.0)), lambda z: abs(z)):
        assert st.solve_line(X[:, 0], X[:, 1], zero, zero, cost=cost).cost == 0


def test_failed_fit_leaves_the_slicer_as_it_was():
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(40, 2)), rng.normal(size=(30, 2)) + 1
    slicer = st.LearnedSlicer("linear", rng=0)
    with pytest.raises(ValueError):
        slicer.fit([(X * 1e200, Y * 1e200)], n_steps=5)
    with pytest.raises((RuntimeError, ValueError), match="fit"):
        slicer.plan(X, Y)
    new = st.LearnedSlicer("linear", rng=0).fit([(X, Y)], n_steps=20)
    assert slicer.fit([(X, Y)], n_steps=20) is slicer
    np.testing.assert_allclose(slicer.transport_cost(X, Y), new.transport_cost(X, Y))


@pytest.mark.parametrize("phi", [st.costs.PowerN(2), st.costs.ExpN(2.0), lambda t: t**1.5], ids=["power", "exp", "user"])
def test_orlicz_gradient_in_the_weight_of_a_point_without_weight(phi):
    torch = pytest.importorskip("torch")
    u, v = torch.tensor([0.0, 1, 2]).double(), torch.tensor([0.5, 1.5, 4]).double()

    def value(b):
        return st.solve_line(u, v, None, b, cost=st.Orlicz(phi)).cost

    b, step = torch.tensor([0.6, 0.4, 0]).double().requires_grad_(), 1e-9
    grad, = torch.autograd.grad(value(b), b)
    moved = value(torch.tensor([0.6, 0.4 - step, step], dtype=torch.float64))
    np.testing.assert_allclose(grad[2] - grad[1], (moved - value(b.detach())) / step, rtol=1e-3)


def test_orlicz_ignores_a_far_point_without_weight():
    torch = pytest.importorskip("torch")
    u = torch.tensor([0.0, 1, 2]).double().requires_grad_()
    b = torch.tensor([0.6, 0.4, 0]).double().requires_grad_()
    targets = (torch.tensor([0.5, 1.5, x], dtype=torch.float64) for x in (1e100, 1.6))
    far, near = (st.solve_line(u, v, None, b, cost=st.Orlicz(st.costs.ExpN(2.0))).cost for v in targets)
    np.testing.assert_allclose(far.detach(), near.detach(), rtol=1e-12)
    assert all(torch.isfinite(g).all() for g in torch.autograd.grad(far, (u, b)))


def test_multimarginal_gradient_with_equal_weights():
    """Equal weights give equal levels: the slope towards the second point is between the two one-sided ones."""
    torch = pytest.importorskip("torch")
    X, Y, theta = (torch.tensor(z).double()[:, None] for z in ([0.0, 1], [2.0, 3], [1.0]))

    def value(a):
        return st.sliced_multimarginal_wasserstein([X, Y], [a, torch.ones(2).double() / 2], theta=theta) ** 2

    a, step = torch.full((2,), 0.5).double().requires_grad_(), 1e-6 * torch.tensor([-1.0, 1]).double()
    grad, = torch.autograd.grad(value(a), a)
    left, right = ((value(a.detach() + s * step) - value(a.detach())) / (s * 1e-6) for s in (-1, 1))
    assert min(left, right) - 1e-4 <= grad[1] - grad[0] <= max(left, right) + 1e-4


@pytest.mark.parametrize("estimator", [st.TrimmedQuantile(0.1), st.KernelQuantile(0.1)], ids=repr)
def test_gradient_of_an_estimator_in_the_weight_of_a_point_without_weight(estimator):
    torch = pytest.importorskip("torch")
    u, v = torch.tensor([0.0, 1, 2]).double(), torch.tensor([0.3, 1.1, 5]).double()

    def value(w):
        return st.LineSolver(estimator=estimator).solve(u, v, w, torch.ones(3).double() / 3).cost

    w, step = torch.tensor([0.5, 0, 0.5]).double().requires_grad_(), 1e-7
    grad, = torch.autograd.grad(value(w), w)
    moved = value(torch.tensor([0.5 - step, step, 0.5], dtype=torch.float64))
    np.testing.assert_allclose(grad[1] - grad[0], (moved - value(w.detach())) / step, rtol=1e-4)


@pytest.mark.parametrize("scale", [1, 3, 0.1])
def test_potentials_at_common_levels_do_not_depend_on_the_scale_of_the_weights(scale):
    u, v = np.arange(6.0), np.array([0.5, 2.5, 7])
    want = st.line_potentials(u, v)
    for weights in ((np.full(6, scale), None), (None, np.full(3, scale)), (np.full(6, scale), np.full(3, scale))):
        for f, g in zip(st.line_potentials(u, v, *weights), want):
            np.testing.assert_allclose(f, g, atol=1e-12)
    np.testing.assert_allclose(want[0].mean() + want[1].mean(), st.solve_line(u, v).cost)
