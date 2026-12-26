# SPDX-License-Identifier: MIT
"""Details of the core functions: tolerances, chunks, weights, precision and options."""

import math

import numpy as np
import pytest

import sliced_transport as st


def _clouds(shift=0.0, d=3):
    rng = np.random.default_rng(0)
    return rng.normal(size=(40, d)), rng.normal(size=(30, d)) * 1.5 + shift


def test_estimated_split_stays_between_the_two_estimates():
    """The estimated weight of the mean split is at most 1, the plain average."""
    X = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 0.0]])
    Y = np.array([[0.0, 1.0], [0.0, -1.0], [0.0, 0.0]]) * 10 + [0.5, 0.0]
    clipped = 0
    for seed in range(20):
        theta = st.SphereIID().sample(5, 2, rng=seed, like=X)
        plain, split, value = (st.sliced_cost(X, Y, theta=theta, split_mean=s) for s in (False, True, "estimated"))
        assert min(plain, split) - 1e-12 <= value <= max(plain, split) + 1e-12
        clipped += abs(value - plain) < 1e-12 < abs(split - plain)
    assert clipped


class _FirstAxes:
    """Directions near the first axis, not uniform on the sphere."""

    iid = True

    def param_shape(self, d):
        return (d,)

    def sample(self, n_projections, d, *, rng=None, like):
        theta = np.random.default_rng(rng).normal(size=(n_projections, d)) * 0.1 + np.eye(d)[0]
        return theta / np.linalg.norm(theta, axis=1, keepdims=True)


@pytest.mark.parametrize("seed", [123, 205, 445, 804])
def test_estimated_split_with_two_opposite_directions(seed):
    """Both directions make the same angle with the shift, so the weight cannot be estimated and must not be noise."""
    rng = np.random.default_rng(seed)
    X, Y, shift = rng.normal(size=(9, 3)), rng.normal(size=(7, 3)) + 1, rng.normal(size=3)
    options = dict(theta=st.GaussianQMC().sample(2, 3, rng=seed, like=X), split_mean="estimated")
    assert np.isclose(st.sliced_cost(X, Y, **options), st.sliced_cost(X + shift, Y + shift, **options), rtol=1e-9)


def test_no_mean_split_for_directions_that_are_not_uniform():
    X, Y = _clouds([3.0, 0.0, 0.0])
    details = st.sliced_cost_details(X, Y, sampler=_FirstAxes(), rng=0, n_projections=20)
    np.testing.assert_allclose(details.value, st.sliced_cost(X, Y, theta=details.theta), rtol=1e-12)
    with pytest.raises(ValueError, match="uniform"):
        st.sliced_cost(X, Y, sampler=_FirstAxes(), rng=0, split_mean=True)


def test_tolerance_object_is_on_the_distance():
    """An AutoProjections object, like "auto", is a tolerance on the distance, which needs p^2 fewer projections."""
    X, Y = _clouds(0.5)
    auto = st.AutoProjections(rtol=0.02, n_max=100_000)
    options = dict(cost=3, rng=0, split_mean=False)
    expected = st.sliced_cost(X, Y, n_projections=st.AutoProjections(rtol=0.02, n_max=100_000, power=1 / 3), **options)
    value = st.sliced_wasserstein(X, Y, p=3, n_projections=auto, rng=0)
    np.testing.assert_allclose(value, expected ** (1 / 3), rtol=1e-12)
    assert value != st.sliced_cost(X, Y, n_projections=auto, **options) ** (1 / 3)


def test_estimate_accepts_p_and_power_together():
    X, Y = _clouds(0.5)
    on_cost = st.estimate_n_projections(X, Y, p=3, power=1.0, rng=0)
    np.testing.assert_allclose(on_cost.value, on_cost.mean, rtol=1e-12)
    assert on_cost.n_required == st.estimate_n_projections(X, Y, cost=3, rng=0).n_required


def test_absolute_tolerance_on_a_root():
    """d(m^q) = q m^(q-1) dm, so the number at which the half-width of the value is atol is the required number."""
    costs = 100.0 + np.random.default_rng(0).normal(size=1000)
    for q in (1.0, 0.5, 1 / 3):
        estimate = st.AutoProjections(rtol=0, atol=1e-4, power=q, n_max=10**9).assess(costs)
        expected = estimate.n_used * (estimate.half_width / 1e-4) ** 2
        np.testing.assert_allclose(estimate.n_required, expected, rtol=1e-2)


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 4, 6])
@pytest.mark.parametrize("p", [1, 2])
def test_pairwise_chunks_of_unequal_sizes(p, chunk_size):
    X, Y = _clouds(0.5)
    theta = st.SphereIID().sample(7, 3, rng=0, like=X)
    clouds = [X, Y, Y[:10] + 1]
    full = st.pairwise_sliced_wasserstein(clouds, theta=theta, p=p)
    np.testing.assert_allclose(st.pairwise_sliced_wasserstein(clouds, theta=theta, p=p, chunk_size=chunk_size), full,
                               rtol=1e-12)


def test_embedding_mean_in_float32():
    """The mean in the embedding keeps the second part of its sum."""
    rng = np.random.default_rng(0)
    X = (rng.normal(size=(300_000, 2)) + 1000).astype(np.float32)
    a = rng.random(len(X)).astype(np.float32)
    E = st.sliced_wasserstein_embedding([X], [a], n_projections=1, n_quantiles=1, rng=0, split_mean=True)
    exact = np.average(X.astype(float), axis=0, weights=a.astype(float)) / 2**0.5
    np.testing.assert_allclose(E[0, -2:], exact, rtol=2 * np.finfo(np.float32).eps)


@pytest.mark.parametrize("mass", [1e-3, 5.0])
def test_orlicz_does_not_depend_on_the_total_mass(mass):
    rng = np.random.default_rng(0)
    u, v, a, b = rng.normal(size=9), rng.normal(size=7) + 1, rng.random(9), rng.random(7)
    a, b = a / a.sum(), b / b.sum()
    for phi in (st.costs.ExpN(2), st.costs.HuberN(1.0), st.costs.PowerN(2)):
        cost = st.Orlicz(phi)
        np.testing.assert_allclose(st.solve_line(u, v, mass * a, mass * b, cost=cost).cost,
                                   st.solve_line(u, v, a, b, cost=cost).cost, rtol=1e-9)


def test_scrambled_points_get_a_fresh_rotation():
    """scramble and rotation together: the rotation changes with rng too."""
    sampler = st.samplers.GaussianQMC(scramble=True, randomize="rotation")
    scrambled = st.samplers.GaussianQMC(scramble=True)
    like = np.zeros(1)
    rotations = []
    for seed in (0, 1):
        theta, start = (s.sample(16, 3, rng=seed, like=like) for s in (sampler, scrambled))
        rotations.append(np.linalg.lstsq(start, theta, rcond=None)[0])
        np.testing.assert_allclose(start @ rotations[-1], theta, atol=1e-12)
    assert abs(rotations[0] - rotations[1]).max() > 0.1


def test_quantile_at_levels_in_single_precision():
    """A float32 level k / n finds the k-th atom."""
    for n in (3, 7, 10, 49):
        x = np.arange(n, dtype=np.float32)
        t = (np.arange(1, n + 1) / n).astype(np.float32)
        np.testing.assert_array_equal(st.LineSolver().quantile(x, t), x)


def test_fast_distance_with_weights():
    X, Y = _clouds(0.5)
    a = np.random.default_rng(1).integers(1, 5, len(X))
    np.testing.assert_allclose(st.fast_sliced_wasserstein(X, Y, a), st.fast_sliced_wasserstein(X.repeat(a, 0), Y),
                               rtol=1e-12)


def test_fast_distance_in_float32_with_many_points():
    rng = np.random.default_rng(0)
    X = (rng.normal(size=(300_000, 2)) + 1000).astype(np.float32)
    Y = (rng.normal(size=(1000, 2)) + 1000).astype(np.float32)
    a = rng.random(len(X)).astype(np.float32)
    for w in (None, a):
        exact = st.fast_sliced_wasserstein(X.astype(float), Y.astype(float), None if w is None else w.astype(float))
        np.testing.assert_allclose(st.fast_sliced_wasserstein(X, Y, w), exact, rtol=1e-4)


def test_split_in_float32_with_many_weighted_points():
    rng = np.random.default_rng(0)
    X = (rng.normal(size=(300_000, 2)) + 1000).astype(np.float32)
    Y = (rng.normal(size=(1000, 2)) + 1000).astype(np.float32)
    a = rng.random(len(X))
    a = (a / a.sum()).astype(np.float32)
    theta = st.SphereIID().sample(3, 2, rng=0, like=X)
    exact = st.sliced_wasserstein(X.astype(float), Y.astype(float), a.astype(float), theta=theta.astype(float),
                                  split_mean=True)
    np.testing.assert_allclose(st.sliced_wasserstein(X, Y, a, theta=theta, split_mean=True), exact, rtol=1e-4)


@pytest.mark.parametrize("ratio", [1.001, 1.05, 1.15, 2.0])
def test_gradient_of_the_matrix_logarithm(ratio):
    """Eigenvalues that are close, but not equal, have their own divided difference."""
    torch = pytest.importorskip("torch")
    S = torch.diag(torch.tensor([1.0, ratio], dtype=torch.float64)).reshape(1, 4)
    T = torch.tensor([[2.0, 0.7, 0.7, 1.0]], dtype=torch.float64)
    step = torch.tensor([[0.0, 1.0, 1.0, 0.0]], dtype=torch.float64)
    cost = st.lifted.LogEuclideanDistance(2.0)
    x = S.clone().requires_grad_()
    slope = (torch.autograd.grad(cost(x, T).sum(), x)[0] * step).sum()
    h = 1e-5
    np.testing.assert_allclose(float(slope), float((cost(S + h * step, T) - cost(S - h * step, T)) / (2 * h)),
                               rtol=1e-7)


def test_vertical_with_clouds_of_two_precisions():
    torch = pytest.importorskip("torch")
    X, Y = (torch.as_tensor(z) for z in _clouds(0.5))
    options = dict(bandwidth=1.0, rng=0, n_features=16)
    value = st.vertical_sliced_wasserstein([X.float(), Y], [Y.float()], **options)
    assert value.dtype == torch.float32
    expected = st.vertical_sliced_wasserstein([X.float(), Y.float()], [Y.float()], **options)
    np.testing.assert_allclose(float(value), float(expected), rtol=1e-5)


@pytest.mark.parametrize("p", [1, 3])
def test_lifted_value_with_its_plan(p):
    """The value has the root 1/p with and without the plan."""
    X, Y = _clouds(0.5)
    distance = st.Lifted(st.Linear(), st.Min(), "euclidean", p=p, n_projections=10)
    value, plan = distance(X, Y, rng=0, return_plan=True)
    np.testing.assert_allclose(value, distance(X, Y, rng=0), rtol=1e-12)
    cost = (plan.to_dense() * np.linalg.norm(X[:, None] - Y[None], axis=-1) ** p).sum()
    np.testing.assert_allclose(value, cost ** (1 / p), rtol=1e-12)


def test_options_of_a_call_replace_those_of_the_constructor():
    X, Y = _clouds(0.5)
    first, second = (st.SphereIID().sample(5, 3, rng=seed, like=X) for seed in (0, 1))
    sliced = st.Sliced(theta=first)
    assert sliced(X, Y, theta=second) == st.sliced_wasserstein(X, Y, theta=second) != sliced(X, Y)
    lifted = st.Lifted(st.Linear(), st.Min(), "euclidean", theta=first)
    value, plan = lifted(X, Y, theta=second, return_plan=True)
    np.testing.assert_array_equal(plan.theta, second)
    assert value == pytest.approx(lifted(X, Y, theta=second), rel=1e-12)
    assert value != pytest.approx(lifted(X, Y), rel=1e-6)


def test_smallest_k_weights():
    costs = np.array([[4.0, 1.0, 3.0, 2.0], [1.0, 1.0, 1.0, 1.0]])
    for k in (1, 2, 3, 4):
        weights = st.SmallestK(k).weights(costs)
        np.testing.assert_allclose(weights.sum(-1), 1)
        np.testing.assert_allclose((weights * costs).sum(-1), st.SmallestK(k)(costs))
        assert ((weights > 0).sum(-1) == k).all()


def test_forward_mode_derivative_in_the_points():
    """torch.autograd.forward_ad gives the derivative of the reverse mode."""
    torch = pytest.importorskip("torch")
    from torch.autograd import forward_ad

    X, Y = (torch.as_tensor(z) for z in _clouds(0.5))
    step = torch.as_tensor(np.random.default_rng(1).normal(size=tuple(X.shape)))
    theta = st.SphereIID().sample(5, 3, rng=0, like=X)
    for Z in (Y, torch.cat([Y, Y[:10] + 1])):
        with forward_ad.dual_level():
            value = st.sliced_wasserstein(forward_ad.make_dual(X, step), Z, theta=theta)
            tangent = forward_ad.unpack_dual(value).tangent
        x = X.clone().requires_grad_()
        slope = (torch.autograd.grad(st.sliced_wasserstein(x, Z, theta=theta), x)[0] * step).sum()
        np.testing.assert_allclose(float(tangent), float(slope), rtol=1e-10)


def test_jax_weight_gradient_at_zero_weights():
    """A zero weight has a derivative too, the same as in PyTorch."""
    torch, jax = pytest.importorskip("torch"), pytest.importorskip("jax")
    rng = np.random.default_rng(0)
    u, v, b = (z.astype(np.float32) for z in (rng.normal(size=8), rng.normal(size=6) + 1, np.full(6, 1 / 6)))
    a = np.array([0.0, 0.3, 0.0, 0.2, 0.1, 0.0, 0.4, 0.0], np.float32)
    w = torch.tensor(a, requires_grad=True)
    expected = torch.autograd.grad(st.solve_line(*map(torch.as_tensor, (u, v)), w, torch.as_tensor(b)).cost, w)[0]
    slope = np.asarray(jax.grad(lambda w: st.solve_line(u, v, w, b).cost)(jax.numpy.asarray(a)))
    np.testing.assert_allclose(slope - slope[1], (expected - expected[1]).numpy(), atol=1e-4)


def test_forward_mode_derivative_in_equal_weights():
    """Equal weights take the exact levels k / n, but not when they carry a derivative."""
    torch = pytest.importorskip("torch")
    from torch.autograd import forward_ad

    rng = np.random.default_rng(0)
    X, Y = torch.as_tensor(rng.normal(size=(5, 3))), torch.as_tensor(rng.normal(size=(7, 3)) + 0.5)
    a, step = torch.full((5,), 0.2, dtype=torch.float64), torch.tensor([1.0, -1, 2, 0, -2], dtype=torch.float64)
    with forward_ad.dual_level():
        D = st.pairwise_sliced_wasserstein([X], [Y], [forward_ad.make_dual(a, step)], rng=0)
        tangent = forward_ad.unpack_dual(D).tangent
    w = a.clone().requires_grad_()
    slope = torch.autograd.grad(st.pairwise_sliced_wasserstein([X], [Y], [w], rng=0)[0, 0], w)[0] @ step
    assert abs(slope) > 1e-3
    np.testing.assert_allclose(float(tangent[0, 0]), float(slope), rtol=1e-10)


def test_batched_lifted_costs_are_computed_in_smaller_blocks(monkeypatch):
    """The number of points gathered at a time counts the batches."""
    X, Y = np.random.default_rng(0).normal(size=(2, 4, 20, 3))
    whole = st.expected_sliced_transport(X, Y, rng=0)
    sizes, call = [], st.lifted.Euclidean.__call__
    monkeypatch.setattr("sliced_transport.metric._PAIR_ELEMS", (5000, 5000))
    monkeypatch.setattr(st.lifted.Euclidean, "__call__", lambda self, x, y: (sizes.append(x.size), call(self, x, y))[1])
    np.testing.assert_allclose(st.expected_sliced_transport(X, Y, rng=0), whole, rtol=1e-12)
    assert max(sizes) <= 5000


@pytest.mark.parametrize("batch", [(), (3,)])
def test_log_euclidean_cost_takes_one_logarithm_per_point(batch, monkeypatch):
    A = np.random.default_rng(0).normal(size=(2, *batch, 6, 3, 5))
    X, Y = (A @ A.swapaxes(-1, -2)).reshape(2, *batch, 6, 9)
    cost = st.lifted.LogEuclideanDistance(1.5)
    counts, log = [], st.lifted._matrix_function
    monkeypatch.setattr(st.lifted, "_matrix_function",
                        lambda nx, S, kind: (counts.append(math.prod(S.shape[:-2])), log(nx, S, kind))[1])
    ours = st.Lifted(st.projections.SPDLogEuclidean(), st.Mean(), cost, p=1.5, n_projections=20)(X, Y, rng=0)
    assert sum(counts) == 2 * 6 * math.prod(batch)
    pairs = st.Lifted(st.projections.SPDLogEuclidean(), st.Mean(), lambda x, y: cost(x, y), p=1.5,
                      n_projections=20)(X, Y, rng=0)
    np.testing.assert_allclose(ours, pairs, rtol=1e-12)
