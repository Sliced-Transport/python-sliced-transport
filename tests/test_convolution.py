# SPDX-License-Identifier: MIT
"""Convolution projections: against nested torch convolutions, closed forms, and across backends."""

import numpy as np
import pytest
from _arrays import jax, jnp, needs_jax

import sliced_transport as st

torch = pytest.importorskip("torch")
F = torch.nn.functional

P = st.projections
CUSTOM = [P.ConvLayer(3, stride=2, channels=4), P.ConvLayer((2, 3), dilation=(2, 1), channels=2), P.ConvLayer()]
CASES = [((3, 16, 16), "stride"), ((3, 16, 16), "dilation"), ((3, 16, 16), "base"), ((1, 28, 28), "stride"),
         ((2, 12, 12), "dilation"), ((2, 12, 12), "base"), ((3, 7, 7), "stride"), ((3, 15, 15), "dilation"),
         ((3, 7, 7), "base"), ((2, 8, 12), "stride"), ((2, 9, 12), "base"), ((1, 1, 20), "stride"),
         ((3, 1, 1), "stride"), ((3, 16, 18), CUSTOM), ((3, 17, 15), CUSTOM)]


def reference(proj, X, theta):
    """Coordinates by one torch conv2d call per slice and layer."""
    x = torch.as_tensor(X).reshape((-1,) + proj.shape)
    rows = []
    for kernels in zip(*[torch.as_tensor(k) for k in proj.unpack(theta)]):
        z = x
        for i, (k, layer) in enumerate(zip(kernels, proj.layers)):
            z = F.conv2d(z, k, stride=layer.stride, dilation=layer.dilation)
            if proj.activation is not None and i < len(proj.layers) - 1:
                z = torch.tanh(z)
        assert z.shape[1:] == (1, 1, 1)
        rows.append(z[:, 0, 0, 0])
    return torch.stack(rows).numpy()


def make(shape, layers, activation=None, n=5, L=4):
    proj = P.Convolution(shape, layers, activation=activation)
    X = np.random.default_rng(0).normal(size=(n, int(np.prod(proj.shape))))
    return proj, X, proj.default_sampler().sample(L, X.shape[1], rng=1, like=X)


@pytest.mark.parametrize("shape,layers", CASES)
@pytest.mark.parametrize("nonlinear", [False, True])
def test_coordinates(shape, layers, nonlinear):
    proj, X, theta = make(shape, layers, np.tanh if nonlinear else None)
    want = reference(proj, X, theta)
    np.testing.assert_allclose(proj(X, theta), want, atol=1e-12)
    tproj = P.Convolution(shape, layers, activation=torch.tanh if nonlinear else None)
    np.testing.assert_allclose(tproj(torch.as_tensor(X), torch.as_tensor(theta)).numpy(), want, atol=1e-12)
    if jax is not None:
        jproj = P.Convolution(shape, layers, activation=jnp.tanh if nonlinear else None)
        np.testing.assert_allclose(jax.jit(jproj)(jnp.asarray(X), jnp.asarray(theta)), want, atol=1e-12)


def test_designs_of_the_paper():
    def kernels(*a):
        return [layer.kernel for layer in P.conv_layers(*a)]

    assert kernels((3, 32, 32)) == [(2, 2)] * 5 + [(1, 1)]
    assert kernels((3, 28, 28)) == [(2, 2), (2, 2), (7, 7)]
    assert kernels((1, 7, 7)) == [(2, 2), (2, 2), (3, 3)]
    assert kernels((3, 32, 32), "base") == [(17, 17), (9, 9), (5, 5), (3, 3), (2, 2), (1, 1)]
    assert [x.dilation[0] for x in P.conv_layers((3, 32, 32), "dilation")] == [16, 8, 4, 2, 1, 1]
    assert P.conv_layers((28, 28))[0].stride == (2, 2)
    assert P.Convolution((3, 32, 32)).param_shape(3 * 32 * 32) == (3 * 4 + 4 * 4 + 1,)


@pytest.mark.parametrize("design", ["stride", "dilation", "base"])
@pytest.mark.parametrize("size", range(2, 34))
def test_default_designs_reach_one_number(design, size):
    for shape in [(3, size, size), (2, size, 16), (1, 5, size)]:
        P.Convolution(shape, design)


def test_filters_are_unit_and_directions_too():
    proj, _, theta = make((3, 16, 16), CUSTOM[:1] + [P.ConvLayer(2, channels=3), P.ConvLayer()])
    for k in proj.unpack(theta):
        np.testing.assert_allclose((k ** 2).sum((2, 3, 4)), 1.0)
    np.testing.assert_array_equal(proj.pack(proj.unpack(theta)), theta)
    proj, _, theta = make((3, 16, 16), "stride")
    np.testing.assert_allclose((proj.directions(theta) ** 2).sum(1), 1.0)


def test_one_full_kernel_is_sliced_wasserstein():
    rng = np.random.default_rng(3)
    X, Y = rng.normal(size=(30, 3, 4, 4)), rng.normal(size=(20, 3, 4, 4)) + 0.2
    theta = st.SphereIID().sample(50, 48, rng=0, like=X)
    got = st.convolution_sliced_wasserstein(X, Y, layers=[P.ConvLayer()], theta=theta)
    np.testing.assert_allclose(got, st.sliced_wasserstein(X.reshape(30, -1), Y.reshape(20, -1), theta=theta))


def test_metric_is_a_lower_bound_and_matches_the_reference_projection():
    ot = pytest.importorskip("ot")
    rng = np.random.default_rng(4)
    X, Y = rng.normal(size=(25, 3, 8, 8)), rng.normal(size=(20, 3, 8, 8)) * 1.5
    a, b = rng.dirichlet(np.ones(25)), rng.dirichlet(np.ones(20))
    res = st.sliced_cost_details(X.reshape(25, -1), Y.reshape(20, -1), a, b, rng=0, n_projections=20,
                                 projection=P.Convolution((3, 8, 8)))
    proj = P.Convolution((3, 8, 8))
    u, v = (reference(proj, Z, res.theta) for Z in (X, Y))
    np.testing.assert_allclose(res.costs, [ot.wasserstein_1d(p, q, a, b, p=2) for p, q in zip(u, v)])
    value = st.convolution_sliced_wasserstein(X, Y, a, b, rng=0, n_projections=20)
    np.testing.assert_allclose(value ** 2, res.costs.mean())
    assert res.costs.max() <= ot.emd2(a, b, ot.dist(X.reshape(25, -1), Y.reshape(20, -1)))


def test_pipeline_options():
    rng = np.random.default_rng(5)
    X, Y = rng.normal(size=(24, 192)), rng.normal(size=(24, 192)) + 0.1
    for act in (None, np.tanh):
        kw = dict(projection=P.Convolution((3, 8, 8), activation=act), n_projections=30, rng=0)
        full = st.sliced_cost(X, Y, **kw)
        np.testing.assert_allclose(st.sliced_cost(X, Y, chunk_size=7, **kw), full)
        batch = st.sliced_cost(np.stack([X, Y]), Y, **kw)
        np.testing.assert_allclose(batch, [full, 0.0], atol=1e-12)
    P_ = P.Convolution((3, 8, 8))
    est = st.estimate_n_projections(X, Y, projection=P_, rng=0, rtol=0.2)
    assert est.n_projections >= 1
    assert st.sliced_wasserstein(X, Y, projection=P_, n_projections="auto", rng=0) > 0
    value, plan = st.lifted_sliced_ot(X, Y, projection=P_, ground_cost=st.lifted.Euclidean(2), rng=0)
    assert value >= st.sliced_cost(X, Y, projection=P_, reduce="min", rng=0) and np.isclose(plan.w.sum(), 1.0)
    assert st.convolution_sliced_wasserstein(X.reshape(24, 12, 16), Y.reshape(24, 12, 16), rng=0) > 0


@pytest.mark.parametrize("activation", [None, torch.tanh])
def test_gradcheck(activation):
    shape = (2, 6, 7)
    proj, X, theta = make(shape, "stride", activation, n=3, L=2)
    X, theta = (torch.tensor(z, requires_grad=True) for z in (X, theta))
    assert torch.autograd.gradcheck(proj, (X, theta))
    tproj = P.Convolution((3, 11, 10), CUSTOM[:1] + [P.ConvLayer()], activation=activation)
    X = torch.randn(3, 330, dtype=torch.float64, requires_grad=True)
    theta = tproj.default_sampler().sample(2, 330, rng=0, like=X).requires_grad_()
    assert torch.autograd.gradcheck(tproj, (X, theta))


@needs_jax
def test_jax_gradient_matches_torch():
    rng = np.random.default_rng(6)
    X, Y = rng.normal(size=(9, 3, 8, 8)), rng.normal(size=(7, 3, 8, 8))
    theta = make((3, 8, 8), "dilation")[2]
    Xt = torch.tensor(X, requires_grad=True)
    st.convolution_sliced_wasserstein(Xt, torch.tensor(Y), layers="dilation", theta=torch.tensor(theta)).backward()
    g = jax.jit(jax.grad(lambda x: st.convolution_sliced_wasserstein(
        x, jnp.asarray(Y), layers="dilation", theta=jnp.asarray(theta))))(jnp.asarray(X))
    np.testing.assert_allclose(g, Xt.grad.numpy(), atol=1e-12)
    k = jax.random.key(0)
    f = jax.jit(lambda x, key: st.convolution_sliced_wasserstein(x, jnp.asarray(Y), rng=key, n_projections=10))
    assert f(jnp.asarray(X), k) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no cuda")
def test_cuda():
    X, Y = torch.randn(64, 3, 32, 32), torch.randn(64, 3, 32, 32) * 1.2
    for act in (None, torch.tanh):
        cpu = st.convolution_sliced_wasserstein(X, Y, rng=0, n_projections=20, activation=act)
        gpu = st.convolution_sliced_wasserstein(X.cuda(), Y.cuda(), rng=0, n_projections=20, activation=act)
        assert gpu.device.type == "cuda" and torch.isclose(cpu, gpu.cpu(), rtol=1e-4)


@pytest.mark.parametrize("gray", [False, True])
def test_every_function_takes_images(gray):
    rng = np.random.default_rng(0)
    shape = (12, 8) if gray else (3, 12, 8)
    X, Y = rng.normal(size=(14,) + shape), rng.normal(size=(11,) + shape) + 0.3
    fx, fy = X.reshape(14, -1), Y.reshape(11, -1)
    free, sized = P.Convolution(), P.Convolution(shape)
    want = st.sliced_wasserstein(fx, fy, projection=sized, rng=0)
    for value in (st.Sliced(free)(X, Y, rng=0), st.Sliced(sized)(X, Y, rng=0), st.convolution_sliced_wasserstein(X, Y, rng=0)):
        assert value == want
    lifted = st.Lifted(free, "min", "euclidean")
    value, plan = lifted(X, Y, rng=0, return_plan=True)
    np.testing.assert_allclose(value, lifted(X, Y, rng=0), rtol=1e-12)
    np.testing.assert_allclose(value, st.Lifted(sized, "min", "euclidean")(fx, fy, rng=0), rtol=1e-12)
    np.testing.assert_allclose(plan.to_dense().sum(1), 1 / 14)
    auto = st.AutoProjections(rtol=0.2)
    assert st.sliced_cost(X, Y, projection=free, n_projections=auto, rng=0) > 0
    assert st.estimate_n_projections(X, Y, projection=free, rng=0).n_projections >= 1
    assert st.sliced_barycentric(X, Y, projection=free, rng=0).shape == X.shape
    if not gray:
        two = st.sliced_wasserstein(np.stack([X, X]), Y, projection=free, rng=0)
        np.testing.assert_allclose(two, [want, want], rtol=1e-12)


def test_errors():
    with pytest.raises(ValueError, match="give the size"):
        P.Convolution().param_shape(48)
    with pytest.raises(ValueError, match="images must have"):
        st.sliced_cost(np.zeros((4, 10)), np.zeros((4, 10)), projection=P.Convolution(), rng=0)
    with pytest.raises(ValueError, match="design"):
        P.Convolution(layers="strided")
    with pytest.raises(ValueError, match="not to one number"):
        P.Convolution((3, 8, 8), [P.ConvLayer(2, stride=2)])
    with pytest.raises(ValueError, match="does not fit"):
        P.Convolution((3, 4, 4), [P.ConvLayer(5)])
    with pytest.raises(ValueError, match="images must have shape"):
        st.sliced_cost(np.zeros((4, 10)), np.zeros((4, 10)), projection=P.Convolution((3, 4, 4)), rng=0)
    with pytest.raises(ValueError, match="design"):
        P.Convolution((3, 4, 4), "strided")
    with pytest.raises(ValueError, match="same size"):
        st.convolution_sliced_wasserstein(np.zeros((2, 3, 4, 4)), np.zeros((2, 1, 4, 4)))
    with pytest.raises(ValueError, match="channels"):
        st.convolution_sliced_wasserstein(np.zeros((2, 48)), np.zeros((2, 48)))


def test_barycentric_projection_of_images_keeps_their_shape():
    images = np.random.default_rng(0).normal(size=(5, 2, 8, 8))
    options = dict(projection=st.projections.Convolution(), n_projections=20, rng=0)
    moved = st.sliced_barycentric(images, images + 1, **options)
    np.testing.assert_allclose(moved, st.sliced_plan(images, images + 1, **options).barycentric(images + 1), rtol=1e-12)
    assert moved.shape == images.shape


def test_signals_are_images_of_height_one():
    rng = np.random.default_rng(3)
    X, Y = rng.random((7, 1, 12)), rng.random((5, 1, 12))
    with_size, without = P.Convolution((1, 12)), P.Convolution()
    want = st.sliced_wasserstein(X, Y, projection=without, rng=0)
    np.testing.assert_allclose(st.sliced_wasserstein(X, Y, projection=with_size, rng=0), want, rtol=1e-12)
    rows = st.sliced_wasserstein(X[:, 0], Y[:, 0], projection=with_size, rng=0)
    batch = st.sliced_wasserstein(np.stack([X[:, 0]] * 2), Y[:, 0], projection=with_size, rng=0)
    np.testing.assert_allclose([rows, *batch], [want] * 3, rtol=1e-12)


def test_messages_say_what_to_change():
    theta = np.ones((2, 5))
    for use in (P.Convolution().unpack, P.Convolution().directions):
        with pytest.raises(ValueError, match="give the size"):
            use(theta)
    with pytest.raises(ValueError, match="for one cloud, pass X.reshape"):
        st.sliced_wasserstein(np.zeros((5, 8, 8)), np.zeros((6, 8, 8)), rng=0)
    with pytest.raises(ValueError, match="pass w.reshape"):
        st.sliced_wasserstein(np.zeros((12, 2)), np.zeros((12, 2)), np.ones((3, 4)) / 12, rng=0)


def test_feature_maps_of_size_one_give_no_warning():
    import warnings

    maps = np.random.default_rng(0).random((5, 64, 1, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        st.convolution_sliced_wasserstein(maps, maps + 1, rng=0)
    with pytest.warns(UserWarning, match="channels last"):
        st.convolution_sliced_wasserstein(np.zeros((2, 16, 16, 3)), np.zeros((2, 16, 16, 3)), rng=0)
