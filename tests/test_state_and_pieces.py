# SPDX-License-Identifier: MIT
"""Objects that live long in a program, and pieces written by the user."""

import copy
import warnings

import numpy as np
import pytest

import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(40, 3)), rng.normal(size=(30, 3)) + 1


class _Columns:
    """A projection that returns a view of the points."""

    topology = "line"

    def param_shape(self, d):
        return (d,)

    def default_sampler(self):
        return st.SphereIID()

    def __call__(self, X, theta):
        return X.T


class _WrongNumber:
    def sample(self, L, d, *, rng=None, like=None):
        return st.SphereIID().sample(L + 2, d, rng=rng, like=like)


@pytest.mark.parametrize("solver", [object(), type("S", (), {"solve": lambda *a, **k: None})()])
def test_a_solver_must_say_on_which_space_it_works(solver):
    with pytest.raises(TypeError, match="solver must have topology"):
        st.sliced_cost(X, Y, solver=solver, rng=0)


def test_the_number_of_rows_of_a_sampler_is_checked():
    for call in (lambda: st.SlicedStream(3, sampler=_WrongNumber(), n_projections=5, rng=0),
                 lambda: st.pairwise_sliced_wasserstein([X, Y], sampler=_WrongNumber(), n_projections=5, rng=0),
                 lambda: st.sliced_gromov_wasserstein(X, Y, sampler=_WrongNumber(), n_projections=5, rng=0)):
        with pytest.raises(ValueError, match="the sampler must return 5"):
            call()


def test_a_module_gets_the_precision_of_the_points():
    torch = pytest.importorskip("torch")
    x = torch.tensor(X)
    result = st.nonlinear.nonlinear_osw(x, x + 1, model=torch.nn.Linear(3, 2), max_iter=3)
    assert np.isfinite(float(getattr(result, "value", result)))


def test_a_network_without_parameters_is_refused():
    torch = pytest.importorskip("torch")

    class First(torch.nn.Module):
        def forward(self, z):
            return z[:, 0]

    with pytest.raises(ValueError, match="no trainable parameter"):
        st.LearnedSlicer(First()).fit([(X, Y)], n_steps=2)


@pytest.mark.parametrize("estimator", [st.StoreAll(), st.Reservoir(100), st.KLL()])
def test_a_stream_does_not_keep_the_memory_of_the_batch(estimator):
    buffer, stream = X.copy(), st.SlicedStream(3, estimator, projection=_Columns(), theta=np.eye(3), rng=0)
    stream.update(buffer)
    before = stream.distribution()[0]
    buffer[:] = 0
    np.testing.assert_array_equal(stream.distribution()[0], before)


def test_the_mean_and_the_projections_of_a_stream_are_copies():
    mu = st.SlicedStream(3, rng=0).update(X)
    nu = mu.twin().update(Y)
    value = st.stream_sliced_wasserstein(mu, nu)
    mean, plan = nu.mean, st.stream_sliced_plan(mu, nu, X, Y)
    mean -= mean
    plan.theta[:] = 0
    assert st.stream_sliced_wasserstein(mu, nu) == value
    assert st.SlicedStream(3).mean is None


def test_a_second_fit_does_not_change_the_copies_of_a_slicer():
    pytest.importorskip("torch")
    slicer = st.LearnedSlicer("linear", rng=0).fit([(X, Y)], n_steps=10)
    old = copy.copy(slicer)
    before = old.values(X)
    slicer.fit([(X * [0.1, 0.1, 9], Y[:, ::-1] * [0.1, 0.1, 9])], n_steps=30)
    np.testing.assert_array_equal(old.values(X), before)
    assert not np.allclose(slicer.values(X), before)


def test_a_stream_uses_the_generator_of_torch_and_jax():
    torch = pytest.importorskip("torch")
    x, theta = torch.tensor(np.tile(X, (5, 1))), torch.eye(3, dtype=torch.float64)

    def atoms(rng):
        return st.SlicedStream(3, st.KLL(8), theta=theta, rng=rng).update(x).distribution()[0]

    assert torch.equal(atoms(torch.Generator().manual_seed(0)), atoms(torch.Generator().manual_seed(0)))
    assert not torch.equal(atoms(torch.Generator().manual_seed(0)), atoms(torch.Generator().manual_seed(1)))


def test_the_global_generator_of_torch_gives_the_same_numbers_again():
    torch = pytest.importorskip("torch")
    x, y = torch.tensor(np.tile(X, (5, 1))), torch.tensor(Y)
    calls = [lambda: st.SlicedStream(3, st.KLL(8), like=x).update(x).distribution()[0],
             lambda: st.optimize_slices(x, y, n_projections=5, init="random", max_iter=2).theta,
             lambda: st.sliced_gromov_wasserstein(x, y, init="random", n_starts=2, max_iter=2)]
    for call in calls:
        values = []
        for _ in range(2):
            torch.manual_seed(5)
            values.append(call())
        assert torch.equal(*values)


@pytest.mark.parametrize("estimator", [st.GridQuantile(8), st.KernelQuantile(n_levels=16)])
def test_plans_of_estimators_do_not_change_when_a_row_is_split(estimator):
    a = np.full(40, 1 / 40)
    split = np.vstack([X[:1], X]), np.concatenate([[1 / 80, 1 / 80], a[1:]])
    theta = st.SphereIID().sample(5, 3, rng=0, like=X)
    want = st.sliced_plan(X, Y, a, theta=theta, quantile=estimator).to_dense()
    got = st.sliced_plan(split[0], Y, split[1], theta=theta, quantile=estimator).to_dense()
    np.testing.assert_allclose(np.vstack([got[:1] + got[1:2], got[2:]]), want, atol=1e-12)


def test_bures_gradient_of_a_covariance_without_full_rank():
    torch = pytest.importorskip("torch")
    zero, eye = torch.zeros(1, 3, dtype=torch.float64), torch.eye(3, dtype=torch.float64)[None]
    for dtype, tol in ((torch.float64, 1e-7), (torch.float32, 1e-2)):
        L = torch.tensor([[[1.0], [2], [3]]], dtype=dtype, requires_grad=True)
        x, y = (st.encode_gaussians(zero.to(dtype), S) for S in (L @ L.mT, eye.to(dtype)))
        st.BuresWasserstein()(x, y).sum().backward()
        want = 2 * L.detach() * (1 - 1 / torch.linalg.norm(L.detach()))
        np.testing.assert_allclose(L.grad, want, rtol=tol)


def test_affine_invariant_gradient_at_equal_points_is_zero():
    torch = pytest.importorskip("torch")
    A = rng.normal(size=(5, 2, 2))
    S = torch.tensor((A @ A.transpose(0, 2, 1) + np.eye(2)).reshape(5, 4), requires_grad=True)
    value = st.lifted.AffineInvariantDistance(p=1)(S, S.detach().clone()).sum()
    assert value == 0 and not torch.autograd.grad(value, S)[0].any()


def test_gromov_value_of_almost_equal_clouds_in_float32():
    x = X * [3, 2, 1]
    y = x @ np.linalg.qr(rng.normal(size=(3, 3)))[0] + 1e-3 * rng.normal(size=X.shape)
    r = st.sliced_gromov_wasserstein(x, y, rng=0, return_details=True)
    double, single = (st.lifted_gromov_wasserstein(x.astype(t), y.astype(t), theta=r.theta.astype(t), init=r.rotation,
                                                   max_iter=0)[0] for t in ("float64", "float32"))
    assert single.dtype == np.float32
    np.testing.assert_allclose(single, double, rtol=1e-3)


def test_harmless_underflow_is_not_an_error():
    with np.errstate(all="raise"):
        st.unbalanced_sliced_ot(1000 * X, 1000 * Y, reg_m=1.0, rng=0)
        st.energy_based_sliced_wasserstein(1000 * X, 1000 * Y, rng=0)


def test_loops_of_jax_outside_and_inside_jit_agree():
    jax = pytest.importorskip("jax")
    from sliced_transport.backends import get_backend

    nx = get_backend(jax.numpy.ones(1))
    for n in (0, 1, 7, 100):
        def loop(x, n=n):
            return nx.fori_loop(n, lambda i, s: (s[0] + i * x, s[1] + 1), (jax.numpy.zeros(()), 0))[0]

        assert float(loop(2.0)) == float(jax.jit(loop)(2.0)) == n * (n - 1)
    if jax.numpy.ones(1).dtype:
        assert float(jax.grad(lambda x: nx.fori_loop(5, lambda i, s: s + i * x, 0.0))(1.0)) == 10


def test_integer_matrices_and_a_far_point_of_weight_zero():
    S, T = np.array([[3, 1, 1, 2], [5, 2, 2, 4]]), np.array([[2, 0, 0, 3], [4, 1, 1, 6]])
    for cost in (st.lifted.AffineInvariantDistance(), st.lifted.LogEuclideanDistance()):
        np.testing.assert_allclose(cost(S, T), cost(S * 1.0, T * 1.0))
        assert (np.asarray(cost(S, T)) > 0.1).all()
    pad = np.zeros((2, 2), int)
    cost = st.BuresWasserstein()
    np.testing.assert_allclose(cost(np.hstack([pad, S]), np.hstack([pad, T])),
                               cost(np.hstack([pad, S * 1.0]), np.hstack([pad, T * 1.0])))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        far = st.solve_line(np.array([0.0, 1, 2]), np.array([0.5, 1.5, 1e6]), None, np.array([0.6, 0.4, 0]), cost=st.Orlicz())
        near = st.solve_line(np.array([0.0, 1, 2]), np.array([0.5, 1.5, 1.0]), None, np.array([0.6, 0.4, 0]), cost=st.Orlicz())
    np.testing.assert_allclose(far.cost, near.cost)


@pytest.mark.parametrize("name", ["optimize_slices", "sliced_gromov_wasserstein", "optimize_lifted_slice"])
def test_results_leave_value_and_grad(name):
    jax = pytest.importorskip("jax")
    x, y = (jax.numpy.asarray(z[:12], jax.numpy.float32) for z in (X, Y))
    call = {"optimize_slices": lambda z: st.optimize_slices(z, y, rng=0, max_iter=3),
            "sliced_gromov_wasserstein": lambda z: st.sliced_gromov_wasserstein(z, y, rng=0, max_iter=2, return_details=True),
            "optimize_lifted_slice": lambda z: st.optimize_lifted_slice(z, y, rng=0, n_steps=2)}[name]
    (value, result), gradient = jax.value_and_grad(lambda z: (lambda r: (r.value, r))(call(z)), has_aux=True)(x)
    np.testing.assert_allclose(result.value, call(x).value, rtol=1e-5)
    assert np.isfinite(np.asarray(result.theta)).all() and gradient.shape == x.shape and value == result.value


def test_sparse_arrays_are_a_clear_error():
    sparse = pytest.importorskip("scipy.sparse")
    with pytest.raises(TypeError, match="sparse arrays are not supported"):
        st.sliced_wasserstein(sparse.csr_matrix(X), Y, rng=0)
    jax = pytest.importorskip("jax")
    from jax.experimental.sparse import BCOO

    x, y = (jax.numpy.asarray(z, jax.numpy.float32) for z in (X, Y))
    for wrong in (BCOO.fromdense(x), sparse.csr_matrix(X)):
        with pytest.raises(TypeError, match="sparse arrays are not supported"):
            st.sliced_wasserstein(wrong, y, rng=0)
