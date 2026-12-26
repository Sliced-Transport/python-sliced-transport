# SPDX-License-Identifier: MIT
"""Nonlinear OSW and the observable Wasserstein distance (sliced_transport.nonlinear).

Ground truth: the exact ``W_2^2`` of POT (``ot.emd2``), which every value must not exceed, and the Lipschitz
property of the maps checked on random pairs.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import sliced_transport as st
import sliced_transport.nonlinear as nl

DT = torch.float64
FAST = dict(max_iter=100, check_every=25)


def _pair(n=64, m=None, d=3, shift=1.5, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = n if m is None else m
    X = torch.randn(n, d, generator=g, dtype=DT)
    Y = 0.6 * torch.randn(m, d, generator=g, dtype=DT) + shift
    return X, Y


def _exact_w2sq(X, Y, a=None, b=None):
    ot = pytest.importorskip("ot")
    X, Y = X.detach().numpy(), Y.detach().numpy()
    a = np.full(len(X), 1.0 / len(X)) if a is None else a.numpy()
    b = np.full(len(Y), 1.0 / len(Y)) if b is None else b.numpy()
    return float(ot.emd2(a, b, ot.dist(X, Y)))


def _lipschitz_ratio(G, d, n_pairs=400, seed=0):
    """Largest ||G(x) - G(y)|| / ||x - y|| over random pairs at several distances."""
    g = torch.Generator().manual_seed(seed)
    x = 2.0 * torch.randn(n_pairs, d, generator=g, dtype=DT)
    radius = 10.0 ** torch.randint(-3, 2, (n_pairs, 1), generator=g).to(DT)
    y = x + radius * torch.randn(n_pairs, d, generator=g, dtype=DT)
    with torch.no_grad():
        return float(((G(x) - G(y)).norm(dim=1) / (x - y).norm(dim=1)).max())


@pytest.mark.parametrize("L", [1, 3])
@pytest.mark.parametrize("train_map", [None, True])
def test_distance_to_point_is_1_lipschitz(L, train_map):
    d = 4
    g = torch.Generator().manual_seed(L)
    G = nl.DistanceToPoint(d, n_functions=L, n_anchors=4, train_map=train_map).to(DT)
    with torch.no_grad():
        G.linear.copy_(torch.randn(L, d, d, generator=g, dtype=DT))
        G.anchors.copy_(torch.randn(L, 4, d, generator=g, dtype=DT))
        G.log_scales.copy_(5.0 * torch.randn(L, 4, generator=g, dtype=DT))
    assert G(torch.zeros(7, d, dtype=DT)).shape == (7, L)
    assert _lipschitz_ratio(G, d) <= 1 + 1e-9


@pytest.mark.parametrize("L", [1, 3])
def test_lipschitz_net_is_1_lipschitz_in_eval_mode(L):
    d = 4
    g = torch.Generator().manual_seed(L)
    G = nl.LipschitzNet(d, n_functions=L, depth=3, width=16, generator=g).to(DT)
    with torch.no_grad():
        for p in G.parameters():
            p.copy_(torch.randn(p.shape, generator=g, dtype=DT))
    G.eval()
    assert G(torch.zeros(7, d, dtype=DT)).shape == (7, L)
    assert _lipschitz_ratio(G, d) <= 1 + 1e-9


def test_trained_models_are_1_lipschitz_on_raw_points():
    X, Y = _pair(d=3)
    for model in ("dist", "net"):
        res = nl.nonlinear_osw(X, Y, model=model, n_functions=2, width=16, **FAST)
        assert not res.model.training
        assert _lipschitz_ratio(res.model, 3) <= 1 + 1e-9


def test_init_anchors_uses_sample_points():
    Z = torch.randn(20, 3, generator=torch.Generator().manual_seed(0), dtype=DT)
    G = nl.DistanceToPoint(3, n_functions=2, n_anchors=4).to(DT).init_anchors(Z, torch.Generator().manual_seed(1))
    dist = torch.cdist(G.anchors.detach().reshape(-1, 3), Z).min(1).values
    assert float(dist.max()) == 0.0


@pytest.mark.parametrize("model", ["dist", "net"])
def test_value_is_a_lower_bound_of_w2sq(model):
    X, Y = _pair(n=64, d=3)
    res = nl.nonlinear_osw(X, Y, model=model, n_functions=3, width=16, **FAST)
    exact = _exact_w2sq(X, Y)
    assert 0 < float(res.value) <= exact * (1 + 1e-9)
    assert float(res.value) > 0.3 * exact


@pytest.mark.parametrize("model", ["dist", "net"])
def test_lower_bound_with_weights_and_unequal_sizes(model):
    X, Y = _pair(n=48, m=70, d=2)
    g = torch.Generator().manual_seed(3)
    a = torch.rand(48, generator=g, dtype=DT) + 0.1
    b = torch.rand(70, generator=g, dtype=DT) + 0.1
    a, b = a / a.sum(), b / b.sum()
    res = nl.nonlinear_osw(X, Y, a, b, model=model, n_functions=2, width=16, **FAST)
    assert 0 < float(res.value) <= _exact_w2sq(X, Y, a, b) * (1 + 1e-9)
    assert res.costs.shape == (2,)


def test_user_module_is_trained_in_place():
    class Linear(torch.nn.Module):
        """x -> x @ (w / ||w||): 1-Lipschitz for every w."""

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor([[1.0], [0.0], [0.0]], dtype=DT))

        def forward(self, x):
            return x @ (self.w / self.w.norm())

    X, Y = _pair(d=3)
    module = Linear()
    res = nl.nonlinear_osw(X, Y, model=module, lr=0.05, **FAST)
    assert res.model.map is module and res.costs.shape == (1,)
    start = st.sliced_cost_from_projections(X[:, :1].T, Y[:, :1].T, cost=2.0)
    assert float(start) * (1 - 1e-9) <= float(res.value) <= _exact_w2sq(X, Y) * (1 + 1e-9)
    assert float(res.value) > 2.0 * float(start)


@pytest.mark.parametrize("model,L,progressive", [("dist", 1, True), ("dist", 3, True), ("dist", 3, False),
                                                  ("net", 1, True), ("net", 2, True)])
def test_training_does_not_decrease_the_value(model, L, progressive):
    X, Y = _pair(shift=3.0)
    kw = dict(model=model, n_functions=L, width=16, progressive=progressive, rng=1)
    start = nl.nonlinear_osw(X, Y, max_iter=0, **kw)
    res = nl.nonlinear_osw(X, Y, **FAST, **kw)
    assert start.n_iter == 0
    assert 0 < res.n_iter <= 100 * (2 if progressive and L > 1 else 1)
    assert float(res.value) > 0
    assert float(res.value) >= float(start.value) * (1 - 1e-9)
    assert isinstance(res.converged, bool)


def test_stopping_rule():
    X, Y = _pair(shift=3.0)
    res = nl.nonlinear_osw(X, Y, model="dist", n_functions=1, max_iter=2000, check_every=10, rtol=0.5, patience=1)
    assert res.converged and res.n_iter < 2000 and res.n_iter % 10 == 0


@pytest.mark.parametrize("model", ["dist", "net"])
def test_same_seed_same_value_and_model_reproduces_value(model):
    X, Y = _pair(n=64, m=80)
    kw = dict(model=model, n_functions=3, width=16, rng=5, **FAST)
    r1, r2 = nl.nonlinear_osw(X, Y, **kw), nl.nonlinear_osw(X, Y, **kw)
    assert float(r1.value) == float(r2.value)
    assert torch.equal(r1.costs, r2.costs)
    P, Q = r1.model(X), r1.model(Y)
    assert P.shape == (64, 3) and Q.shape == (80, 3)
    again = st.sliced_cost_from_projections(P.T, Q.T, cost=2.0, reduce="mean") * 3
    assert float(again) == pytest.approx(float(r1.value), rel=1e-12)
    assert float(r1.costs.sum()) == pytest.approx(float(r1.value), rel=1e-12)
    assert not r1.costs.requires_grad


def test_default_number_of_functions():
    X, Y = _pair(n=32, d=2)
    assert nl.nonlinear_osw(X, Y, max_iter=0).costs.shape == (4,)
    X, Y = _pair(n=32, d=7)
    assert nl.nonlinear_osw(X, Y, max_iter=0).costs.shape == (10,)


def test_value_is_invariant_to_translation_and_scales_quadratically():
    X, Y = _pair()
    kw = dict(model="dist", n_functions=2, rng=0, **FAST)
    v = float(nl.nonlinear_osw(X, Y, **kw).value)
    assert float(nl.nonlinear_osw(3.0 * X + 7.0, 3.0 * Y + 7.0, **kw).value) == pytest.approx(9.0 * v, rel=1e-6)


@pytest.mark.parametrize("model", ["dist", "net"])
def test_gradient_in_the_points(model):
    X, Y = _pair()
    X.requires_grad_(True)
    res = nl.nonlinear_osw(X, Y, model=model, n_functions=2, width=16, **FAST)
    res.value.backward()
    assert X.grad.shape == X.shape and bool(torch.isfinite(X.grad).all())
    assert float(X.grad.abs().sum()) > 0
    assert all(p.grad is None for p in res.model.parameters())


def test_gradient_matches_finite_differences_with_the_model_fixed():
    X, Y = _pair(n=16, d=2)
    res = nl.nonlinear_osw(X, Y, model="dist", n_functions=2, **FAST)

    def value(T):
        return (st.sliced_cost_from_projections(res.model(T).T, res.model(Y).T, cost=2.0) * 2).reshape(())

    Xr = X.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(nl.nonlinear_osw(Xr, Y, model="dist", n_functions=2, **FAST).value, Xr)
    (ref,) = torch.autograd.grad(value(Xr), Xr)
    assert torch.allclose(grad, ref, rtol=1e-9, atol=1e-12)


def test_observable_wasserstein():
    X, Y = _pair()
    res = nl.observable_wasserstein(X, Y, n_anchors=3, **FAST)
    inner = res.model.map
    assert res.costs.shape == (1,) and res.model(X).shape == (64, 1)
    assert isinstance(inner, nl.DistanceToPoint) and inner.anchors.shape == (1, 3, 3)
    assert not inner.linear.requires_grad
    assert torch.equal(inner.linear[0], torch.eye(3, dtype=DT))
    assert 0 < float(res.value) <= _exact_w2sq(X, Y) * (1 + 1e-9)
    same = nl.nonlinear_osw(X, Y, model="dist", n_functions=1, n_anchors=3, init="random", **FAST)
    assert float(same.value) == float(res.value)
    with pytest.raises(TypeError):
        nl.observable_wasserstein(X, Y, n_functions=2)


def test_invalid_inputs():
    X, Y = _pair(n=8)
    with pytest.raises(ValueError):
        nl.nonlinear_osw(X, Y, model="spline")
    with pytest.raises(ValueError):
        nl.nonlinear_osw(X, Y[:, :2])
    with pytest.raises(ValueError):
        nl.nonlinear_osw(X, Y, torch.ones(5, dtype=DT) / 5)
    with pytest.raises(TypeError):
        nl.nonlinear_osw(X.numpy(), Y.numpy())
    with pytest.raises(ValueError):
        nl.LipschitzNet(3, width=7)
    for wrong in (dict(init="zero"), dict(init=()), dict(lr=()), dict(n_starts=0), dict(n_nonlinear=4),
                  dict(n_nonlinear=2, n_functions=2), dict(orthonormalize="qr")):
        with pytest.raises(ValueError):
            nl.nonlinear_osw(X, Y, **wrong)


@pytest.mark.parametrize("L", [1, 2, 3, 5])
def test_linear_start_is_the_linear_map(L):
    g = torch.Generator().manual_seed(L)
    Z, A = torch.randn(200, 3, generator=g, dtype=DT), torch.randn(L, 3, generator=g, dtype=DT)
    A = A / torch.linalg.matrix_norm(A, ord=2)
    for G, sign, tol in ((nl.LipschitzNet.from_linear(A, Z, width=16, generator=g), 1, 1e-6),
                         (nl.DistanceToPoint.from_linear(A, Z), -1, 1e-4)):
        with torch.no_grad():
            gap = G.eval()(Z) - sign * Z @ A.T
        assert float((gap - gap.mean(0)).abs().max()) < tol
        assert _lipschitz_ratio(G, 3) <= 1 + 1e-9


@pytest.mark.parametrize("model", ["dist", "net"])
def test_not_below_linear_osw(model):
    rng = np.random.default_rng(1)
    X = torch.tensor(rng.standard_t(3, size=(80, 4)))
    Y = torch.tensor(rng.normal(size=(80, 4)) * [0.3, 1, 1, 2])
    linear = float(st.optimize_slices(X, Y, n_projections=8, rng=0).value)
    res = nl.nonlinear_osw(X, Y, model=model, width=16, **FAST)
    assert float(res.value) >= linear * (1 - 1e-3)
    assert float(res.value) <= _exact_w2sq(X, Y) * (1 + 1e-9)
    assert {t["init"] for t in res.trials} == {"random", "linear"}
    assert max(t["value"] for t in res.trials) == pytest.approx(float(res.value), rel=1e-9)


def test_linear_start_uses_the_seed():
    X, Y = _pair(n=40, d=3)
    kw = dict(model="dist", init="linear", n_functions=8, max_iter=0)
    values = [float(nl.nonlinear_osw(X, Y, rng=s, **kw).value) for s in (3, 3, 4)]
    assert values[0] == values[1] != values[2]


def test_circle_and_center_needs_a_nonlinear_map():
    t = torch.arange(200, dtype=DT) * 2 * np.pi / 200
    Y = torch.stack([t.cos(), t.sin()], 1)
    X = Y.clone()
    X[::10] = 0
    res = nl.nonlinear_osw(X, Y, max_iter=300)
    assert 0.08 < float(res.value) <= 0.1 * (1 + 1e-9)


def test_high_dimension_keeps_the_other_directions_linear():
    X, Y = _pair(n=60, d=12)
    res = nl.nonlinear_osw(X, Y, width=16, **FAST)
    assert isinstance(res.model.map, nl.PartialMap) and res.costs.shape == (12,)
    assert _lipschitz_ratio(res.model, 12) <= 1 + 1e-9
    basis = float(st.optimize_slices(X, Y, constraint="orthonormal").value)
    assert basis * (1 - 1e-3) <= float(res.value) <= _exact_w2sq(X, Y) * (1 + 1e-9)
    assert max(t["value"] for t in res.trials) == pytest.approx(float(res.value), rel=1e-9)
    assert nl.nonlinear_osw(X, Y, n_nonlinear=3, model="dist", max_iter=0).model.map.k == 3
    assert not isinstance(nl.nonlinear_osw(X, Y, n_functions=2, max_iter=0).model.map, nl.PartialMap)


def test_several_starts_rates_and_optimizers():
    X, Y = _pair()
    kw = dict(n_functions=2, width=16, init="random", max_iter=50, check_every=25)
    res = nl.nonlinear_osw(X, Y, lr=(1e-3, 1e-2), n_starts=2, **kw)
    assert [(t["init"], t["lr"]) for t in res.trials] == [("random", 1e-3)] * 2 + [("random", 1e-2)] * 2
    single = nl.nonlinear_osw(X, Y, lr=1e-3, **kw)
    assert res.trials[0]["value"] == pytest.approx(float(single.value), rel=1e-9)
    seen = []

    def sgd(groups):
        seen.append([g["lr"] for g in groups])
        return torch.optim.SGD(groups)

    nl.nonlinear_osw(X, Y, optimizer=sgd, lr=0.02, **kw)
    assert seen == [[0.02], [0.02]]


def test_the_two_orthonormalizations():
    g = torch.Generator().manual_seed(0)
    for shape in ((5, 5), (8, 3), (3, 8)):
        W = torch.randn(*shape, generator=g, dtype=DT)
        for f in nl._ORTHONORMAL.values():
            Q = f(W)
            S = Q.T @ Q if shape[0] >= shape[1] else Q @ Q.T
            assert torch.allclose(S, torch.eye(len(S), dtype=DT), atol=1e-6)
    X, Y = _pair()
    assert float(nl.nonlinear_osw(X, Y, orthonormalize="bjorck", n_functions=2, width=16, **FAST).value) > 0


def test_initial_weights_do_not_depend_on_the_default_type():
    from sliced_transport.nonlinear import _randn

    generator = torch.Generator()
    try:
        draws = []
        for dtype in (torch.float32, torch.float64):
            torch.set_default_dtype(dtype)
            draws.append(_randn((4, 3), generator.manual_seed(0), torch.zeros(1, dtype=torch.float64), 3 ** 0.5))
    finally:
        torch.set_default_dtype(torch.float32)
    assert torch.equal(*draws)
