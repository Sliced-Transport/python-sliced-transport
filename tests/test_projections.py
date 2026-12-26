# SPDX-License-Identifier: MIT
"""The collection of projections (Gaussian, manifold, product), sliced and lifted, and Gaussian mixtures.

Busemann functions are checked against their definition, the limit of d(x, gamma(t)) - t; geodesic projections
against a numerical minimization over the geodesic; lifted costs against scipy / closed forms.
"""

import numpy as np
import pytest
from _arrays import BACKENDS, jax, jnp, needs_jax, needs_torch, to_b, to_np, torch

import sliced_transport as st

ot = pytest.importorskip("ot")
sl = pytest.importorskip("scipy.linalg")
P = st.projections
C = st.lifted


def spd(rng, K, d, eps=0.3):
    B = rng.normal(size=(K, d, d))
    return B @ B.transpose(0, 2, 1) / d + eps * np.eye(d)


def mixture(seed, K, d=3):
    rng = np.random.default_rng(seed)
    return st.GaussianMixture(rng.dirichlet(np.ones(K)), rng.normal(size=(K, d)) * 2, spd(rng, K, d))


def mix_to(g, backend):
    return st.GaussianMixture(*(to_b(z, backend) for z in (g.weights, g.means, g.covariances)))


def bw2(m, S, n, T):
    r = sl.sqrtm(S)
    return ((m - n) ** 2).sum() + np.trace(S + T - 2 * np.real(sl.sqrtm(r @ T @ r)))


def sphere(rng, n):
    Z = rng.normal(size=(n, 3))
    return Z / np.linalg.norm(Z, axis=1, keepdims=True)


def lorentz(rng, n, d, c=1.0):
    s = rng.normal(size=(n, d))
    return np.concatenate([np.sqrt(1 / c ** 2 + (s ** 2).sum(1, keepdims=True)), s], 1)


def ball(x, c=1.0):
    """Hyperboloid -> Poincare ball."""
    return x[:, 1:] / (1 + c * x[:, :1])


def cases():
    rng = np.random.default_rng(0)
    A = spd(rng, 1, 4)[0]
    hyp = lorentz(rng, 12, 3), lorentz(rng, 9, 3)
    mats = [spd(rng, k, 3).reshape(k, 9) for k in (12, 9)]
    vec = rng.normal(size=(12, 4)), rng.normal(size=(9, 4)) + 1
    gau = [st.encode_gaussians(rng.normal(size=(k, 2)), spd(rng, k, 2)) for k in (12, 9)]
    prod = [np.concatenate([a, b], 1) for a, b in zip(vec, mats)]
    prod_cost = C.HybridDistance([(C.Euclidean(), 4), (C.LogEuclideanDistance(), 9)])
    normals = [z[:, :3] / np.linalg.norm(z[:, :3], axis=1, keepdims=True) for z in vec]
    mesh = [np.concatenate([a, b], 1) for a, b in zip(vec, normals)]
    mesh_cost = C.HybridDistance([(C.Euclidean(), 4), (C.SphereGeodesic(), 3)])
    out = [(P.Lorentz(k), hyp, C.LorentzDistance()) for k in ("busemann", "geodesic")]
    out += [(P.Poincare(k), [ball(z) for z in hyp], C.PoincareDistance()) for k in ("busemann", "geodesic")]
    out += [(P.SPDLogEuclidean(), mats, C.LogEuclideanDistance()), (P.SPDLogCholesky(), mats, None),
            (P.SPDAffineInvariant(), mats, C.AffineInvariantDistance()), (P.Mahalanobis(A), vec, C.MahalanobisDistance(A)),
            (P.HierarchicalHybrid([(P.Linear(), 4), (P.SPDLogEuclidean(), 9)]), prod, prod_cost),
            (P.Circular(0.7), vec, C.Euclidean()),
            (P.HierarchicalHybrid([(P.Linear(), 4), (P.Circular(), 3)]), mesh, mesh_cost)]
    out += [(k(), gau, C.BuresWasserstein())
            for k in (P.GaussianMix, P.GaussianSMix, P.GaussianBusemann, P.GaussianBusemann1D)]
    return out


CASES = cases()
IDS = [f"{type(c[0]).__name__}-{getattr(c[0], 'kind', '')}" for c in CASES]


@pytest.mark.parametrize("proj, data, ground", CASES, ids=IDS)
def test_sliced_and_lifted_on_every_backend(proj, data, ground):
    X, Y = data
    theta = proj.default_sampler().sample(20, X.shape[1], rng=0, like=X)
    assert theta.shape == (20,) + tuple(proj.param_shape(X.shape[1])) and proj.default_sampler().iid
    U = proj(X, theta)
    assert U.shape == (20, 12) and np.all(np.isfinite(U))
    ref = st.sliced_cost(X, Y, projection=proj, theta=theta)
    np.testing.assert_allclose(ref, st.sliced_cost_from_projections(U, proj(Y, theta)), rtol=1e-12)
    batched = st.sliced_cost(np.stack([X, X]), Y, projection=proj, theta=theta, chunk_size=6)
    np.testing.assert_allclose(batched, [ref, ref], rtol=1e-10)
    assert st.sliced_cost(X, Y, projection=proj, n_projections=st.AutoProjections(rtol=0.3, atol=0.1), rng=0) > 0
    c = ground or C.Euclidean()
    M = np.asarray(c(np.repeat(X, 9, 0), np.tile(Y, (12, 1)))).reshape(12, 9)
    exact = ot.emd2(ot.unif(12), ot.unif(9), M)
    lifted = {}
    for red in ("min", "mean", st.SmallestK(3)):
        value, plan = st.lifted_sliced_ot(X, Y, projection=proj, theta=theta, ground_cost=c, reduce=red)
        D = plan.to_dense()
        np.testing.assert_allclose(D.sum(1), 1 / 12, rtol=1e-10)
        np.testing.assert_allclose(D.sum(0), 1 / 9, rtol=1e-10)
        np.testing.assert_allclose(value, (D * M).sum(), rtol=1e-9)
        np.testing.assert_allclose(value, (plan.costs * plan.slice_weights).sum(), rtol=1e-9)
        assert value >= exact * (1 - 1e-10)
        lifted[str(red)] = value
    assert lifted["min"] <= lifted["SmallestK(k=3)"] <= lifted["mean"]
    for backend in BACKENDS[1:]:
        Xb, Yb, tb = (to_b(z, backend) for z in (X, Y, theta))
        np.testing.assert_allclose(to_np(st.sliced_cost(Xb, Yb, projection=proj, theta=tb)), ref, rtol=1e-8)
        v, _ = st.lifted_sliced_ot(Xb, Yb, projection=proj, theta=tb, ground_cost=c)
        np.testing.assert_allclose(to_np(v), lifted["min"], rtol=1e-8)
        rng = jax.random.key(0) if backend == "jax" else 0
        assert np.isfinite(to_np(st.sliced_cost(Xb, Yb, projection=proj, n_projections=8, rng=rng)))


@needs_torch
@pytest.mark.parametrize("proj, data, ground", CASES, ids=IDS)
def test_gradients(proj, data, ground):
    X, Y = (torch.tensor(z[:5]) for z in data)
    theta = proj.default_sampler().sample(3, X.shape[1], rng=1, like=X)
    D = torch.tensor(np.random.default_rng(2).normal(size=X.shape))
    for k in (2, 3):
        if type(proj).__name__.startswith("SPD") and k == 3:
            D = (D.reshape(5, 3, 3) + D.reshape(5, 3, 3).transpose(1, 2)).reshape(5, 9)
        if type(proj).__name__.startswith("Gauss") and k == 2:
            S = D[:, 2:].reshape(5, 2, 2)
            D = torch.cat([D[:, :2], (S + S.transpose(1, 2)).reshape(5, 4)], 1)
        if isinstance(proj, P.HierarchicalHybrid) and proj.factors[1][1] == 9 and k == 3:
            S = D[:, 4:].reshape(5, 3, 3)
            D = torch.cat([D[:, :4], (S + S.transpose(1, 2)).reshape(5, 9)], 1)
    D = 0.01 * D
    fs = [lambda X: st.sliced_cost(X, Y, projection=proj, theta=theta)]
    if ground is not None:
        fs.append(lambda X: st.lifted_sliced_ot(X, Y, projection=proj, theta=theta, ground_cost=ground)[0])
    for f in fs:
        Xg = X.clone().requires_grad_(True)
        (g,) = torch.autograd.grad(f(Xg), Xg)
        fd = (f(X + 1e-4 * D) - f(X - 1e-4 * D)) / 2e-4
        np.testing.assert_allclose((g * D).sum().item(), fd.item(), rtol=1e-4, atol=1e-9)


@needs_jax
def test_jit_and_isotropic_covariances():
    rng = np.random.default_rng(0)
    m, n = jnp.asarray(rng.normal(size=(5, 3))), jnp.asarray(rng.normal(size=(5, 3)))
    eye = jnp.broadcast_to(jnp.eye(3), (5, 3, 3))
    for proj in (P.GaussianMix(), P.GaussianBusemann()):
        th = proj.default_sampler().sample(6, 12, rng=0, like=m)

        def f(S, proj=proj, th=th):
            X, Y = st.encode_gaussians(m, S), st.encode_gaussians(n, 2.0 * eye)
            return (st.sliced_cost(X, Y, projection=proj, theta=th)
                    + st.lifted_sliced_ot(X, Y, projection=proj, theta=th, ground_cost=C.BuresWasserstein())[0])

        np.testing.assert_allclose(jax.jit(f)(eye), f(eye), rtol=1e-10)
        assert np.all(np.isfinite(jax.jit(jax.grad(f))(eye)))


@pytest.mark.parametrize("c", [1.0, 0.5])
def test_hyperbolic_definitions(c):
    rng = np.random.default_rng(1)
    x = lorentz(rng, 6, 2, c)
    v = st.SphereIID().sample(4, 2, rng=0, like=x)
    K = -c ** 2
    dist = C.LorentzDistance(1, curvature=K)

    def geo(t):
        t = np.asarray(t)[None, :, None]
        return np.concatenate([np.cosh(c * t).repeat(4, 0) / c, np.sinh(c * t) * v[:, None] / c], -1)

    B = P.Lorentz("busemann", K)(x, v)
    np.testing.assert_allclose(dist(x[None], geo([12.0]).repeat(6, 1)) - 12.0, B, atol=1e-4)
    t = np.linspace(-6, 6, 12001)
    d = dist(x[:, None, None], geo(t)[None])
    np.testing.assert_allclose(t[d.argmin(-1)].T, P.Lorentz("geodesic", K)(x, v), atol=1e-3)
    y = ball(x, c)
    for kind in ("busemann", "geodesic"):
        np.testing.assert_allclose(P.Poincare(kind, K)(y, v), P.Lorentz(kind, K)(x, v), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(C.PoincareDistance(2, K)(y[:3], y[3:]), dist(x[:3], x[3:]) ** 2, rtol=1e-9)
    want = np.arccosh(c ** 2 * (x[:3, 0] * x[3:, 0] - (x[:3, 1:] * x[3:, 1:]).sum(1))) / c
    np.testing.assert_allclose(dist(x[:3], x[3:]), want, rtol=1e-7)
    assert np.all(dist(x, x) == 0)


def test_spd_definitions():
    rng = np.random.default_rng(2)
    S = spd(rng, 4, 3)
    X = S.reshape(4, 9)
    th = P.SPDAffineInvariant().default_sampler().sample(3, 9, rng=0, like=X)
    A = th.reshape(3, 3, 3)
    np.testing.assert_allclose((th ** 2).sum(1), 1)
    np.testing.assert_allclose(A, A.transpose(0, 2, 1), atol=1e-14)

    def d(A, M, t):
        E = sl.expm(-t / 2 * A)
        return np.linalg.norm(np.log(np.linalg.eigvalsh(E @ M @ E)))

    lim = [[2 * (d(a, M, 14.0) - 14.0) - (d(a, M, 7.0) - 7.0) for M in S] for a in A]
    np.testing.assert_allclose(P.SPDAffineInvariant()(X, th), lim, atol=0.05)
    np.testing.assert_allclose(P.SPDLogEuclidean()(X, th), [[(a * sl.logm(M)).sum() for M in S] for a in A], rtol=1e-9)
    diag = np.stack([np.diag(np.diag(M)) for M in S]).reshape(4, 9)
    D = np.stack([np.diag(v / np.linalg.norm(v)) for v in rng.normal(size=(3, 3))]).reshape(3, 9)
    np.testing.assert_allclose(P.SPDAffineInvariant()(diag, D), -P.SPDLogEuclidean()(diag, D), atol=1e-10)
    G = rng.normal(size=(3, 3))
    c = C.AffineInvariantDistance()
    GX = (G @ S @ G.T).reshape(4, 9)
    np.testing.assert_allclose(c(GX[:2], GX[2:]), c(X[:2], X[2:]), rtol=1e-8)
    M = P.Mahalanobis(S[0])
    v = M.default_sampler().sample(5, 3, rng=0, like=X)
    np.testing.assert_allclose(np.einsum("li,ij,lj->l", v, S[0], v), 1.0, rtol=1e-10)


def test_gaussian_busemann_definition():
    g = mixture(0, 6)
    proj = P.GaussianBusemann()
    th = proj.default_sampler().sample(4, 12, rng=0, like=g.means)
    np.testing.assert_allclose((th ** 2).sum(1), 1.0)
    t = 1e4
    lim = np.empty((4, 6))
    for l in range(4):
        v, T = th[l, :3], th[l, 3:].reshape(3, 3)
        R = np.eye(3) + t * T
        for k in range(6):
            lim[l, k] = np.sqrt(bw2(t * v, R @ R, g.means[k], g.covariances[k])) - t
    np.testing.assert_allclose(proj(g.points, th), lim, atol=1e-2)
    one = P.GaussianBusemann1D()
    th = one.default_sampler().sample(4000, 12, rng=0, like=g.means)
    a, b = th[:, 3], th[:, 4]
    np.testing.assert_allclose(a ** 2 + b ** 2, 1.0)
    assert np.all(b >= 0) and abs(np.histogram(a, 4, (-1, 1))[0] / 1000 - 1).max() < 0.12
    s = np.sqrt(np.einsum("li,kij,lj->lk", th[:, :3], g.covariances, th[:, :3]))
    np.testing.assert_allclose(one(g.points, th), -a[:, None] * (th[:, :3] @ g.means.T) - b[:, None] * (s - 1))


@pytest.mark.parametrize("kind", ["mix", "smix", "b", "b1d"])
def test_mixtures(kind):
    g, h = mixture(1, 8), mixture(2, 6)
    M = st.gmm.bures_wasserstein_matrix(g.means, g.covariances, h.means, h.covariances)
    np.testing.assert_allclose(M[2, 3], bw2(g.means[2], g.covariances[2], h.means[3], h.covariances[3]), rtol=1e-9)
    mw2 = ot.emd2(g.weights, h.weights, M)
    v, plan = st.gmm.lifted_sliced_mixture_transport(g, h, projection=kind, n_projections=5, rng=0)
    np.testing.assert_allclose(v, (plan.to_dense() * M).sum(), rtol=1e-9)
    res = st.gmm.optimize_mixture_slice(g, h, projection=kind, n_projections=5, rng=0, n_steps=15)
    assert mw2 * (1 - 1e-9) <= res.value <= res.initial_value * (1 + 1e-9)
    assert np.all(np.diff(res.history) <= 0) and res.history.shape == (17,)
    np.testing.assert_allclose(res.value, res.history[-1], rtol=1e-9)
    assert st.gmm.sliced_mixture_wasserstein(g, g, projection=kind, rng=0) < 1e-7 < st.gmm.sliced_mixture_wasserstein(
        g, h, projection=kind, rng=0)
    nx = st.backends.get_backend(g.means)
    proj = st.gmm._projection(kind)
    th = proj.default_sampler().sample(7, 12, rng=0, like=g.means)
    np.testing.assert_allclose(proj.normalize(nx, proj.unconstrained(nx, th, 3), 3), th, atol=1e-7)


@pytest.mark.parametrize("backend", BACKENDS)
def test_mixture_map(backend):
    g, h = mixture(3, 5), mixture(4, 4)
    _, plan = st.gmm.lifted_sliced_mixture_transport(mix_to(g, backend), mix_to(h, backend), n_projections=1,
                                                     theta=to_b(P.GaussianBusemann1D().default_sampler().sample(
                                                         3, 12, rng=0, like=g.means), backend), reduce="mean")
    x = np.random.default_rng(0).normal(size=(11, 3))
    got = to_np(st.gmm.mixture_map(mix_to(g, backend), mix_to(h, backend), plan)(to_b(x, backend), batch_size=4))
    D = to_np(plan.to_dense())
    logp = np.stack([np.log(w) - 0.5 * np.linalg.slogdet(S)[1]
                     - 0.5 * np.einsum("ni,ij,nj->n", x - m, np.linalg.inv(S), x - m)
                     for w, m, S in zip(g.weights, g.means, g.covariances)], 1)
    r = np.exp(logp - logp.max(1, keepdims=True))
    r /= r.sum(1, keepdims=True)
    want = 0
    for i in range(5):
        R = np.real(sl.sqrtm(g.covariances[i]))
        Ri = np.linalg.inv(R)
        for j in range(4):
            A = Ri @ np.real(sl.sqrtm(R @ h.covariances[j] @ R)) @ Ri
            want = want + (r[:, i] * D[i, j] / g.weights[i])[:, None] * (h.means[j] + (x - g.means[i]) @ A)
    np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-10)


def test_errors():
    g = mixture(0, 3)
    with pytest.raises(TypeError):
        st.lifted_sliced_ot(g.points, g.points, projection=P.GaussianBusemann1D())
    with pytest.raises(ValueError, match="positive definite"):
        st.GaussianMixture(g.weights, g.means, -g.covariances)
    with pytest.raises(ValueError, match="sum to one"):
        st.GaussianMixture(2 * g.weights, g.means, g.covariances)
    with pytest.raises(ValueError):
        st.GaussianMixture(g.weights, g.means[:, :2], g.covariances)
    with pytest.raises(ValueError, match="d \\+ d\\^2"):
        st.sliced_cost(np.zeros((3, 5)), np.zeros((3, 5)), projection=P.GaussianMix())
    with pytest.raises(ValueError):
        st.sliced_cost(np.zeros((3, 5)), np.zeros((3, 5)), projection=P.SPDLogEuclidean())
    with pytest.raises(ValueError):
        st.gmm.sliced_mixture_wasserstein(g, g, projection="busemann")
    with pytest.raises(ValueError):
        P.Lorentz("horo")
    with pytest.raises(ValueError):
        P.Poincare(curvature=1.0)
    with pytest.raises(ValueError):
        P.HierarchicalHybrid([(P.SphereToCircle(), 3)])
    with pytest.raises(ValueError):
        P.Circular(0.0)
    with pytest.raises(ValueError):
        C.HybridDistance([])
    with pytest.raises(ValueError, match="dimension 5"):
        C.HybridDistance([(C.Euclidean(), 5)])(np.zeros((2, 4)), np.zeros((2, 4)))


def test_lifted_sliced_plan_min_beats_every_slice():
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(20, 4)), rng.normal(size=(15, 4)) + 1
    theta = st.SphereIID().sample(30, 4, rng=0, like=X)
    per = st.sliced_cost_details(X, Y, theta=theta, ground_cost="euclidean").costs
    v, plan = st.lifted_sliced_ot(X, Y, theta=theta, ground_cost="euclidean")
    np.testing.assert_allclose(v, per.min(), rtol=1e-12)
    np.testing.assert_allclose(plan.costs, per, rtol=1e-12)
    k = st.SmallestK(4)
    np.testing.assert_allclose(k(per), np.sort(per)[:4].mean())
    np.testing.assert_allclose((k.weights(per) * per).sum(), k(per))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("p", [1.0, 2.0, 3.0])
def test_mahalanobis_distance_and_lifted_version(backend, p):
    spatial = pytest.importorskip("scipy.spatial.distance")
    rng = np.random.default_rng(11)
    A = spd(rng, 1, 4)[0]
    X, Y = rng.normal(size=(15, 4)), rng.normal(size=(12, 4)) + 0.5
    a, b = rng.dirichlet(np.ones(15)), rng.dirichlet(np.ones(12))
    D = spatial.cdist(X, Y, "mahalanobis", VI=A) ** p
    c = C.MahalanobisDistance(A, p)
    got = to_np(c(to_b(X, backend)[:, None], to_b(Y, backend)[None]))
    np.testing.assert_allclose(got, D, rtol=1e-10)
    kw = dict(projection=P.Mahalanobis(A), n_projections=40, rng=0)
    args = [to_b(z, backend) for z in (X, Y, a, b)]
    value, plan = st.lifted_sliced_ot(*args, ground_cost=c, **kw)
    exact = ot.emd2(a, b, D)
    sliced = float(st.sliced_cost(*args, cost=p, reduce="max", **kw))
    assert sliced <= exact * (1 + 1e-10) <= float(value) * (1 + 2e-10)
    np.testing.assert_allclose(to_np(plan.w) @ D[to_np(plan.i), to_np(plan.j)], float(value))


def test_mahalanobis_identity_is_euclidean_and_gradient_at_zero():
    x = np.random.default_rng(12).normal(size=(6, 3))
    np.testing.assert_allclose(C.MahalanobisDistance(np.eye(3), 1)(x, x[::-1]), C.Euclidean(1)(x, x[::-1]))
    with pytest.raises(ValueError, match="dimension"):
        C.MahalanobisDistance(np.eye(2))(x, x)
    if torch is not None:
        z = torch.tensor(x, requires_grad=True)
        C.MahalanobisDistance(np.eye(3), 1)(z, torch.tensor(x)).sum().backward()
        assert torch.isfinite(z.grad).all()


def test_circular_definition_and_linear_limit():
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(30, 4)), rng.normal(size=(25, 4)) + 0.5
    theta = st.SphereIID().sample(15, 4, rng=0, like=X)
    want = np.linalg.norm(X[None] - 2.5 * theta[:, None], axis=-1)
    np.testing.assert_allclose(P.Circular(2.5)(X, theta), want, rtol=0, atol=1e-11)
    far = st.sliced_cost(X, Y, projection=P.Circular(1e5), theta=theta)
    np.testing.assert_allclose(far, st.sliced_cost(X, Y, theta=theta), rtol=1e-3)
    per_slice = [ot.wasserstein_1d(u, v, p=2) for u, v in
                 zip(want, np.linalg.norm(Y[None] - 2.5 * theta[:, None], axis=-1))]
    np.testing.assert_allclose(st.sliced_cost(X, Y, projection=P.Circular(2.5), theta=theta), np.mean(per_slice),
                               rtol=1e-10)


@needs_torch
def test_circular_gradient_at_the_center():
    theta = torch.eye(3, dtype=torch.float64)[:1]
    X = theta.clone().requires_grad_(True)
    u = P.Circular(1.0)(X, theta)
    (g,) = torch.autograd.grad(u.sum(), X)
    assert u.item() == 0.0 and torch.equal(g, torch.zeros_like(g))


def test_hierarchical_hybrid_definition():
    rng = np.random.default_rng(1)
    X, Y = (np.concatenate([rng.normal(size=(n, 3)), sphere(rng, n)], 1) for n in (20, 16))
    proj = P.HierarchicalHybrid([(P.Linear(), 3), (P.Circular(0.8), 3)])
    theta = proj.default_sampler().sample(12, 6, rng=0, like=X)
    psi, t1, t2 = theta[:, :2], theta[:, 2:5], theta[:, 5:]
    for block in (psi, t1, t2):
        np.testing.assert_allclose(np.linalg.norm(block, axis=1), 1.0, rtol=1e-12)

    def merged(Z):
        g1, g2 = t1 @ Z[:, :3].T, np.linalg.norm(Z[None, :, 3:] - 0.8 * t2[:, None], axis=-1)
        return psi[:, :1] * g1 + psi[:, 1:] * g2

    np.testing.assert_allclose(proj(X, theta), merged(X), atol=1e-12)
    want = np.mean([ot.wasserstein_1d(u, v, p=2) for u, v in zip(merged(X), merged(Y))])
    np.testing.assert_allclose(st.sliced_wasserstein(X, Y, projection=proj, theta=theta) ** 2, want, rtol=1e-10)
    first = theta.copy()
    first[:, :2] = [1.0, 0.0]
    np.testing.assert_allclose(st.sliced_cost(X, Y, projection=proj, theta=first),
                               st.sliced_cost(X[:, :3], Y[:, :3], theta=t1), rtol=1e-10)
    nested = P.HierarchicalHybrid([(proj, 6), (P.Linear(), 2)])
    Z = rng.normal(size=(7, 2))
    assert np.isfinite(st.sliced_cost(np.c_[X[:7], Z], np.c_[Y[:7], Z], projection=nested, n_projections=9, rng=0))


def test_gaussians_without_spread():
    torch = pytest.importorskip("torch")
    means = torch.randn(4, 2, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    X = st.encode_gaussians(means, torch.zeros(4, 2, 2, dtype=torch.float64)).requires_grad_()
    Y = st.encode_gaussians(means + 1, torch.eye(2, dtype=torch.float64).expand(4, 2, 2))
    st.sliced_wasserstein(X, Y, projection=P.GaussianBusemann1D(), rng=0).backward()
    assert torch.isfinite(X.grad).all()
    with pytest.raises(ValueError, match="covariances of X.* not positive definite"):
        st.sliced_wasserstein(X, Y, projection=P.GaussianMix(), rng=0)


@pytest.mark.parametrize("A", [np.diag([1.0, -2.0, 3.0]), np.diag([1.0, 0.0, 3.0]), np.triu(np.ones((3, 3))), np.full((3, 3), np.nan)])
def test_mahalanobis_needs_a_symmetric_positive_definite_matrix(A):
    X, Y = np.random.default_rng(0).normal(size=(2, 20, 3))
    with pytest.raises(ValueError, match="symmetric positive definite"):
        st.sliced_wasserstein(X, Y, projection=P.Mahalanobis(A), rng=0)
    with pytest.raises(ValueError, match="symmetric positive definite"):
        st.lifted_sliced_ot(X, Y, ground_cost=C.MahalanobisDistance(A), rng=0)


@pytest.mark.parametrize("name", ["Poincare", "Lorentz"])
def test_hyperbolic_gradient_on_the_line_of_the_parameter(name):
    """Rounding can put |theta - x|^2 below its bound for a point on the line of theta: the gradient must stay."""
    torch = pytest.importorskip("torch")
    projection = getattr(P, name)()
    theta = torch.tensor([[1.0, 0.0]], dtype=torch.float64)

    def value(t):
        x = torch.stack([t, 0 * t])
        x = x if name == "Poincare" else torch.stack([(1 + t * t) ** 0.5, t, 0 * t])
        return projection(x[None], theta)[0, 0]

    for start in np.linspace(-0.9, 0.9, 19):
        t = torch.tensor(start, dtype=torch.float64, requires_grad=True)
        gradient, = torch.autograd.grad(value(t), t)
        with torch.no_grad():
            difference = (value(t + 1e-6) - value(t - 1e-6)) / 2e-6
        np.testing.assert_allclose(gradient.item(), difference.item(), rtol=1e-5)
