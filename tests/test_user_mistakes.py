# SPDX-License-Identifier: MIT
"""Common mistakes give clear errors, and plain numbers stay plain numbers."""

import inspect
import json
import warnings

import numpy as np
import pytest

import sliced_transport as st

NUMPY_1 = np.__version__.startswith("1.")

RNG = np.random.default_rng(0)
X, Y = RNG.normal(size=(2, 40, 3))
BAD = X.copy()
BAD[7, 1] = np.nan


@pytest.mark.parametrize("f", [
    lambda x: st.sliced_wasserstein(x, Y, rng=0), lambda x: st.sliced_cost(Y, x, rng=0),
    lambda x: st.min_swgg(x, Y, rng=0), lambda x: st.sliced_orlicz_wasserstein(x, Y, rng=0),
    lambda x: st.pairwise_sliced_wasserstein([Y, x], rng=0), lambda x: st.SlicedStream(3, rng=0).update(x),
    lambda x: st.sliced_plan(x, Y, rng=0)])
def test_nan_rows_are_refused_and_named(f):
    with pytest.raises(ValueError, match="NaN or infinite values: the first is in row 7"):
        f(BAD)


def test_nan_in_one_dimension():
    for solve in (st.solve_line, st.solve_circle):
        with pytest.raises(ValueError, match="u contains NaN"):
            solve(np.array([0.1, np.nan]), np.array([0.2, 0.3]))


def test_a_refused_batch_leaves_the_stream_unchanged():
    stream = st.SlicedStream(3, rng=0).update(X)
    before = stream.quantile(np.array([0.1, 0.9]))
    with pytest.raises(ValueError, match="the batch contains NaN"):
        stream.update(BAD)
    assert stream.n == 40
    np.testing.assert_array_equal(stream.quantile(np.array([0.1, 0.9])), before)


@pytest.mark.parametrize("options", [{"p": 1}, {"p": 2}, {"p": 3}, {"reduce": "max"}, {"split_mean": False}])
def test_numbers_can_be_saved_and_rounded(options):
    value = st.sliced_wasserstein(X, Y, rng=0, **options)
    assert isinstance(value, float) and round(value, 3) == json.loads(json.dumps({"d": round(value, 3)}))["d"]


@pytest.mark.parametrize("f", [st.sliced_wasserstein, st.min_swgg, st.energy_based_sliced_wasserstein,
                               st.convolution_sliced_wasserstein, st.expected_sliced_transport,
                               st.spherical_sliced_wasserstein, st.sliced_orlicz_wasserstein])
def test_misspelled_options_name_the_function_and_the_right_option(f):
    for wrong, right in (("n_proj", "n_projections"), ("num_projections", "n_projections"), ("seed", "rng")):
        with pytest.raises(TypeError, match=rf"{f.__name__}\(\) got an unexpected .*{wrong}.* did you mean '{right}'"):
            f(X, Y, **{wrong: 5})
    assert {"n_projections", "rng", "chunk_size"} <= set(inspect.signature(f).parameters)


def test_other_misplaced_options():
    with pytest.raises(TypeError, match="use min_swgg"):
        st.sliced_wasserstein(X, Y, return_plan=True)
    with pytest.raises(TypeError, match=r"Sliced\(\) got .*'seed'.* did you mean 'rng'"):
        st.Sliced(seed=3)
    with pytest.raises(TypeError, match=r"Sliced\(\) got .*'n_slices'"):
        st.Sliced()(X, Y, n_slices=3)
    with pytest.raises(TypeError, match="max_sliced_wasserstein.*the options are .*init"):
        st.max_sliced_wasserstein(X, Y, zzz=3)


def test_groups_with_a_problem_are_named():
    with pytest.raises(ValueError, match="cloud 1 of Xs is empty"):
        st.pairwise_sliced_wasserstein([X, X[:0]], rng=0)
    with pytest.raises(ValueError, match="cloud 2 has shape"):
        st.pairwise_sliced_wasserstein([X, Y, X[:, :2]], rng=0)
    with pytest.raises(TypeError, match="Xs.values"):
        st.pairwise_sliced_wasserstein({"a": X, "b": Y}, rng=0)


@pytest.mark.parametrize("f", [st.spherical_sliced_wasserstein, st.stereographic_sliced_wasserstein,
                               st.linear_spherical_sliced_ot, lambda x, y, rng: st.spherical_sliced_wasserstein_uniform(
                                   x, rng=rng)])
def test_points_off_the_sphere_are_refused(f):
    U, V = (Z / np.linalg.norm(Z, axis=1, keepdims=True) for Z in (X, Y))
    assert np.isfinite(f(U, V, rng=0))
    with pytest.raises(ValueError, match="unit sphere"):
        f(3 * U, V, rng=0)


def test_start_of_max_sliced_in_high_dimension():
    """With more coordinates than points, the start is computed in the span of the points."""
    from sliced_transport.optimal import gaussian_frame

    A, B = RNG.normal(size=(2, 12, 60))
    B = B * np.linspace(0.5, 2, 60) + 0.3
    span = np.linalg.qr(np.concatenate([A, B]).T)[0]
    small = gaussian_frame(A @ span, B @ span) @ span.T
    np.testing.assert_allclose(small @ small.T, np.eye(24), atol=1e-10)
    value = st.max_sliced_wasserstein(A, B)
    assert value >= max(st.sliced_wasserstein(A, B, reduce="max", n_projections=2000, rng=0), 0)


@pytest.mark.parametrize("projection", [None, st.SphereToCircle()])
def test_checks_inside_torch_transformations(projection):
    """The checks do not read tensors inside torch.func, where plain tensors have no values to read either."""
    torch = pytest.importorskip("torch")
    U, V = (torch.nn.functional.normalize(torch.as_tensor(Z), dim=1) for Z in (X, Y))
    a = torch.full((40,), 1 / 40, dtype=U.dtype)

    def f(w):
        return st.sliced_cost(U, V, w, a, projection=projection, rng=0, n_projections=5)

    direction = torch.linspace(-1, 1, 40, dtype=U.dtype) / 400
    _, slope = torch.func.jvp(f, (a,), (direction,))
    torch.testing.assert_close(slope, torch.func.grad(f)(a) @ direction)


def test_masked_arrays_are_refused():
    x = np.ma.masked_array([1.0, 2.0, 1e20], mask=[0, 0, 1])
    M = np.ma.masked_array(X, mask=np.arange(40)[:, None] == [3, 4, 5])
    for f in (lambda: st.solve_line(x, [1.0, 2.0]), lambda: st.quantile(x, [0.5]),
              lambda: st.sliced_wasserstein(M, Y, rng=0), lambda: st.SlicedStream(3, rng=0).update(M),
              lambda: st.pairwise_sliced_wasserstein([M, Y], rng=0),
              lambda: st.sliced_wasserstein(X[:3], Y, np.ma.masked_array([0.5, 0.5, 9], mask=[0, 0, 1]), rng=0)):
        with pytest.raises(ValueError, match="masked entries"):
            f()
    assert st.solve_line(np.ma.masked_array([1.0, 2.0]), [1.0, 2.0]).cost == 0


def test_degrees():
    places = np.array([[18.0, 178.0], [20.0, 170.0]])
    with pytest.raises(ValueError, match="latitude and longitude"):
        st.spherical_sliced_wasserstein(places, places, rng=0)
    with pytest.raises(ValueError, match="latitude and longitude"):
        st.SlicedStream(2, projection=st.SphereToCircle(), rng=0).update(places)
    with pytest.warns(UserWarning, match="fractions of a turn"):
        st.solve_circle([10, 350], [20, 340])
    with pytest.raises(TypeError, match="dates and times"):
        st.solve_line(np.array(["2020-01-01"], "datetime64[D]"), np.array(["2020-01-02"], "datetime64[D]"))


def test_levels_and_weights_of_quantiles():
    x, w = np.arange(5.0), np.full(5, 10.0)
    with pytest.raises(ValueError, match="levels must be between 0 and the total weight 1,"):
        st.quantile(x, [50, 99])
    with pytest.warns(UserWarning, match="weights sum to 50"):
        st.quantile(x, [0.5], w)
    assert st.quantile(x, [0.5], w / 50)[0] == 2 and st.quantile(x, [25.0], w)[0] == 2


def test_weights_that_underflow_and_position_in_a_batch():
    with pytest.raises(ValueError, match="log_weights.max"):
        st.sliced_wasserstein(X, Y, np.zeros(40), rng=0)
    batch = np.stack([X, X, BAD])
    with pytest.raises(ValueError, match="row 7 of cloud 2"):
        st.sliced_wasserstein(batch, Y, rng=0)


def test_images_with_channels_last_and_components_on_the_sphere():
    images = RNG.random((4, 8, 8, 3))
    with pytest.warns(UserWarning, match="channels last"):
        st.convolution_sliced_wasserstein(images, images, n_projections=3, rng=0)
    with pytest.raises(ValueError, match=r"Circular\(\)"):
        st.projections.HierarchicalHybrid([(st.Linear(), 3), (st.SphereToCircle(), 3)])


def test_map_of_many_points_in_blocks():
    T = st.SliceMatchingMap(n_steps=5, rng=0).fit(X, 2 * Y + 1)
    Z = RNG.normal(size=(20000, 3))
    np.testing.assert_allclose(T.transform(Z), np.concatenate([T.transform(Z[i:i + 5000]) for i in range(0, 20000, 5000)]),
                               rtol=1e-12)
    assert len(repr(st.sliced_plan(X, Y, rng=0))) < 80


def _to(library, Z, half=False):
    if library == "numpy":
        return Z.astype(np.float16 if half else np.float32)
    module = pytest.importorskip(library)
    if library == "torch":
        return module.as_tensor(Z, dtype=module.float16 if half else module.float32)
    return module.numpy.asarray(Z, dtype=np.float16 if half else np.float32)


@pytest.mark.parametrize("library", ["numpy", "torch", "jax"])
@pytest.mark.parametrize("offset, rtol", [(100, 1e-3), (1e4, 1e-2)])
def test_float32_points_far_from_zero(library, offset, rtol):
    r = np.random.default_rng(1)
    A, B = r.normal(size=(2, 100_000, 3)) + offset
    B[:, 0] += 0.1
    A, B = A.astype(np.float32), B.astype(np.float32)
    theta = st.SphereIID().sample(8, 3, rng=0, like=A)
    f = {"theta": theta, "split_mean": True}
    exact = st.sliced_wasserstein(A.astype(float), B.astype(float), **f)
    Al, Bl, th = _to(library, A), _to(library, B), _to(library, theta)
    f["theta"] = th
    np.testing.assert_allclose(float(st.sliced_wasserstein(Al, Bl, **f)), exact, rtol=rtol)
    np.testing.assert_allclose(float(st.pairwise_sliced_wasserstein([Al, Bl], **f)[0, 1]), exact, rtol=rtol)
    a = _to(library, np.full(100_000, 1e-5))
    np.testing.assert_allclose(float(st.sliced_wasserstein(Al, Bl, a, a, **f)), exact, rtol=2 * rtol)


@pytest.mark.parametrize("library", ["numpy", "torch", "jax"])
def test_float16_is_computed_in_float32(library):
    A, B = RNG.normal(size=(2, 300, 200))
    B = B + 30
    half = [_to(library, Z, half=True) for Z in (A, B)]
    full = [np.asarray(Z.tolist(), np.float32) for Z in half]
    theta = st.SphereIID().sample(20, 200, rng=0, like=full[0])
    value = st.sliced_wasserstein(*half, theta=_to(library, theta))
    np.testing.assert_allclose(float(value), st.sliced_wasserstein(*full, theta=theta), rtol=1e-4)
    assert "float32" in str(value.dtype) or (library == "numpy" and NUMPY_1)


@pytest.mark.parametrize("function", [st.sliced_wasserstein, st.sliced_plan])
def test_one_dimensional_arrays(function):
    with pytest.raises(ValueError, match="use solve_line, or pass x"):
        function(np.arange(3.0), np.arange(4.0))


def test_automatic_projections_where_they_are_not_supported():
    X = np.random.default_rng(0).normal(size=(6, 2))
    for call in (lambda: st.sliced_wasserstein_barycenter([X, X + 1], n_projections="auto", rng=0),
                 lambda: st.optimize_slices(X, X + 1, n_projections="auto", rng=0),
                 lambda: st.AmortizedOT(1.0, n_projections="auto")):
        with pytest.raises(TypeError, match="pass an int"):
            call()


@pytest.mark.parametrize("f", [st.solve_circle, st.LinearCircleSolver(2).solve, st.circle_potentials,
                               lambda u, v: st.semidiscrete_w2_uniform_circle(u)])
def test_degrees_on_the_circle(f):
    u, v = np.array([10.0, 350.0]), np.array([90.0, 180.0])
    with pytest.warns(UserWarning, match="fractions of a turn"):
        f(u, v)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        f(u / 360, v / 360)


def test_messages_about_batches():
    X, a = np.random.default_rng(0).normal(size=(500, 4, 2)), np.full((500, 1, 4), 0.25)
    with pytest.raises(ValueError, match="divide the weights by their sum") as error:
        st.solve_line(X[..., 0][:, None], X[..., 1][:, None], a, a * np.linspace(1, 2, 500)[:, None, None])
    assert len(str(error.value)) < 300
    with pytest.raises(ValueError, match="without batches"):
        st.sliced_plan(X, X)


@pytest.mark.parametrize("bad", [np.nan, -0.1, 1.1])
def test_levels_of_the_quantile_function(bad):
    with pytest.raises(ValueError, match="the levels must be between 0"):
        st.quantile(np.array([0.0, 1.0, 3.0]), np.array([bad, 0.5]))


def test_clouds_that_are_not_in_a_list():
    A, B = np.random.default_rng(0).normal(size=(2, 5000, 2))
    with pytest.raises(ValueError, match=r"must be a list of clouds, \[X, Y\]") as error:
        st.sliced_wasserstein_barycenter(A, B)
    assert len(str(error.value)) < 300
    with pytest.raises(ValueError, match="got a number"):
        st.solve_line(1.0, 2.0)


@pytest.mark.parametrize("call", [
    lambda X, Y, a, b: st.sliced_gromov_wasserstein(X, Y, a, b, rng=0),
    lambda X, Y, a, b: st.lifted_gromov_wasserstein(X, Y, a, b, ground_cost="sqeuclidean", rng=0)[0],
    lambda X, Y, a, b: st.line_potentials(X[:, 0], Y[:, 0], a, b)[0].sum(),
    lambda X, Y, a, b: st.SliceMatchingMap(2, rng=0).fit(X, Y, a, b).transform(X).sum(),
], ids=["gromov", "lifted gromov", "potentials", "map"])
@pytest.mark.parametrize("kind", [np.asarray, list])
def test_tensors_with_weights_from_numpy(call, kind):
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(0)
    X, Y = torch.randn(6, 2, generator=gen), torch.randn(5, 2, generator=gen)
    a, b = torch.arange(1.0, 7) / 21, torch.arange(1.0, 6) / 15
    assert torch.isclose(call(X, Y, kind(a.tolist()), kind(b.tolist())), call(X, Y, a, b), rtol=1e-4)


def test_a_generator_of_clouds_and_a_column_of_dates():
    import datetime

    clouds = [np.zeros((3, 2)), np.ones((4, 2))]
    with pytest.raises(TypeError, match="for a generator"):
        st.pairwise_sliced_wasserstein((c for c in clouds), rng=0)
    table = np.array([[1.0, datetime.datetime(2026, 1, k)] for k in (1, 2, 3)], dtype=object)
    with pytest.raises(TypeError, match="dates and times"):
        st.sliced_wasserstein(table, table, rng=0)


def test_wrong_names_get_a_suggestion_in_functions_with_a_full_signature():
    X = np.random.default_rng(0).normal(size=(6, 2))
    for call, wrong, right in ((st.sliced_cost, "p", "cost"), (st.sliced_plan, "p", "cost"), (st.sliced_plan, "seed", "rng"),
                               (st.lifted_sliced_ot, "n_projection", "n_projections"),
                               (st.estimate_n_projections, "random_state", "rng"),
                               (st.lifted_gromov_wasserstein, "n_start", "n_starts")):
        with pytest.raises(TypeError, match=rf"{call.__name__}\(\).*did you mean '{right}'"):
            call(X, X, **{wrong: 1})
    for name in ("reg", "n_samples"):
        with pytest.raises(TypeError, match="the options are .*n_projections"):
            st.sliced_cost(X, X, **{name: 1})
    with pytest.raises(TypeError, match="it always returns the plan"):
        st.sliced_plan(X, X, return_plan=True)
    with pytest.raises(TypeError, match="the options are .*return_plan"):
        st.solve_line(X[:, 0], X[:, 1], log=True)
    for solve in (st.solve_line, st.solve_circle):
        with pytest.raises(TypeError, match="did you mean 'cost'"):
            solve(X[:, 0] % 1, X[:, 1] % 1, p=1)


def test_a_warning_shows_the_line_of_the_user():
    X, Y = np.random.default_rng(0).normal(size=(2, 40, 3))
    auto = st.AutoProjections(rtol=1e-4, n_max=100)
    S = X / np.linalg.norm(X, axis=1, keepdims=True)
    calls = (lambda: st.sliced_cost(X, Y, n_projections=auto, rng=0),
             lambda: st.sliced_wasserstein(X, Y, n_projections=auto, rng=0),
             lambda: st.spherical_sliced_wasserstein(S, -S, n_projections=auto, rng=0),
             lambda: st.Sliced(n_projections=auto)(X, Y, rng=0),
             lambda: st.solve_circle(np.array([0.0, 20.0]), np.array([1.0, 30.0])),
             lambda: st.sliced_unbalanced_ot(X, Y, reg_m=1e-3, rng=0, max_iter=1),
             lambda: st.quantile(np.array([0.0, 1.0]), np.array([0.2, 0.9]), np.array([1.0, 1.0])))
    for call in calls:
        with pytest.warns(UserWarning) as record:
            call()
        assert [w.filename for w in record] == [__file__]


def test_check_values_shows_its_state():
    with st.check_values(False) as nothing:
        assert nothing is None
    switch = st.check_values(True)
    st.check_values(False)
    assert repr(switch) == "check_values(True)"
