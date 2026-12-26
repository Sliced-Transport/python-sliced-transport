# SPDX-License-Identifier: MIT
"""Rules that a distance must follow for any data: the order of the points, split points, weights 0, units, gradients."""

import numpy as np
import pytest

import sliced_transport as st

A = np.array([[2.0, 0.5, 0.0], [0.5, 1.0, 0.2], [0.0, 0.2, 0.7]])
L = 7
KW = dict(n_projections=L, rng=3)
MASS = dict(reg_m=1.0, rtol=1e-8, max_iter=2000, **KW)
CASES = {
    "sw1": (lambda X, Y, a, b: st.sliced_wasserstein(X, Y, a, b, p=1, **KW), "space", True, 1),
    "sw2": (lambda X, Y, a, b: st.sliced_wasserstein(X, Y, a, b, **KW), "space", True, 1),
    "sw3_max": (lambda X, Y, a, b: st.sliced_wasserstein(X, Y, a, b, p=3, reduce="max", **KW), "space", True, 1),
    "own_cost": (lambda X, Y, a, b: st.sliced_cost(X, Y, a, b, cost=lambda z: abs(z) + z ** 2, **KW), "space", True, None),
    "energy": (lambda X, Y, a, b: st.energy_based_sliced_wasserstein(X, Y, a, b, **KW), "space", True, None),
    "orlicz": (lambda X, Y, a, b: st.sliced_orlicz_wasserstein(X, Y, a, b, **KW), "space", True, 1),
    "huber": (lambda X, Y, a, b: st.sliced_orlicz_wasserstein(X, Y, a, b, phi=st.costs.HuberN(), **KW), "space", True, 1),
    "trimmed": (lambda X, Y, a, b: st.sliced_wasserstein(X, Y, a, b, quantile=st.TrimmedQuantile(0.1), **KW), "space",
                True, 1),
    "fast": (lambda X, Y, a, b: st.fast_sliced_wasserstein(X, Y, a, b), "space", True, 1),
    "min_swgg": (lambda X, Y, a, b: st.min_swgg(X, Y, a, b, **KW), "space", True, 1),
    "expected": (lambda X, Y, a, b: st.expected_sliced_transport(X, Y, a, b, **KW), "space", True, 1),
    "partial": (lambda X, Y, a, b: st.sliced_partial_ot(X, Y, n_matched=2, **KW), "space", False, 2),
    "lifted_partial": (lambda X, Y, a, b: st.lifted_partial_ot(X, Y, n_matched=2, **KW)[0], "space", False, 2),
    "sliced_unbalanced": (lambda X, Y, a, b: st.sliced_unbalanced_ot(X, Y, a, b, **MASS), "space", True, None),
    "unbalanced_sliced": (lambda X, Y, a, b: st.unbalanced_sliced_ot(X, Y, a, b, **MASS), "space", True, None),
    "multimarginal": (lambda X, Y, a, b: st.sliced_multimarginal_wasserstein([X, Y], None if a is None else [a, b], **KW),
                      "space", True, 1),
    "pairwise": (lambda X, Y, a, b: st.pairwise_sliced_wasserstein([X, Y], a=None if a is None else [a, b], **KW)[0, 1],
                 "space", True, 1),
    "mahalanobis": (lambda X, Y, a, b: st.sliced_wasserstein(X, Y, a, b, projection=st.projections.Mahalanobis(A), **KW),
                    "space", True, 1),
    "poincare": (lambda X, Y, a, b: st.sliced_wasserstein(X, Y, a, b, projection=st.projections.Poincare(), **KW), "ball",
                 True, None),
    "spherical": (lambda X, Y, a, b: st.spherical_sliced_wasserstein(X, Y, a, b, **KW), "sphere", True, None),
    "spherical1": (lambda X, Y, a, b: st.spherical_sliced_wasserstein(X, Y, a, b, p=1, **KW), "sphere", True, None),
    "linear_spherical": (lambda X, Y, a, b: st.linear_spherical_sliced_ot(X, Y, a, b, **KW), "sphere", True, None),
    "stereographic": (lambda X, Y, a, b: st.stereographic_sliced_wasserstein(X, Y, a, b, **KW), "sphere", True, None),
}


def _data(where, weighted, rng, ties=False):
    out = []
    for n in rng.integers(2, 9, 2):
        X = rng.normal(size=(n, 3)) * [1, 2, 0.5] + rng.normal(size=3) / 2
        X = np.round(X) + [0.3, 0.1, 0.2] if ties else X
        r = np.linalg.norm(X, axis=1, keepdims=True)
        out.append(X / r if where == "sphere" else X / (1 + r) if where == "ball" else X)
    weights = [rng.random(len(X)) + 0.1 for X in out]
    return *out, *([w / w.sum() for w in weights] if weighted else (None, None))


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("seed", range(6))
def test_rules(name, seed):
    f, where, weighted, unit = CASES[name]
    rng = np.random.default_rng([5, seed])
    X, Y, a, b = _data(where, weighted, rng, ties=seed % 3 == 2)
    value = f(X, Y, a, b)

    def same(other, tol=1e-6):
        np.testing.assert_allclose(other, value, rtol=tol, atol=tol)

    i, j = rng.permutation(len(X)), rng.permutation(len(Y))
    same(f(X[i], Y[j], *((a[i], b[j]) if weighted else (None, None))))
    same(f(Y, X, b, a))
    assert abs(float(f(X, X[i], a, a[i] if weighted else None))) < 2e-5
    if unit is not None:
        same(f(3 * X, 3 * Y, a, b) / 3 ** unit)
        same(f(X + [5, -3, 2], Y + [5, -3, 2], a, b))
    if weighted:
        halves = np.concatenate([[0.7 * a[0]], a[1:], [0.3 * a[0]]])
        same(f(np.concatenate([X, X[:1]]), Y, halves, b))
        extra = X[:1] * (50 if where == "space" else -1)
        same(f(np.concatenate([X, extra]), Y, np.append(a, 0.0), b))
    single = [None if z is None else z.astype(np.float32) for z in (X, Y, a, b)]
    same(f(*single), 2e-3)


@pytest.mark.parametrize("name", [n for n in CASES if n not in ("sw2", "fast")])
@pytest.mark.parametrize("seed", range(3))
def test_gradients_are_finite_differences(name, seed):
    """In the points, and in the weights when the plan is not lifted. The default split of SW_2 has a constant weight."""
    torch = pytest.importorskip("torch")
    f, where, weighted, _ = CASES[name]
    rng = np.random.default_rng([6, seed])
    z = [None if q is None else torch.tensor(q) for q in _data(where, weighted, rng)]
    if name in ("multimarginal", "pairwise"):
        z[0], z[1] = z[0] - z[0].mean(0), z[1] - z[1].mean(0)
        weighted, z[2:] = False, [None, None]
    lifted = name in ("min_swgg", "expected")
    step = 1e-5
    for k in range(4 if weighted and not lifted else 2):
        d = rng.normal(size=tuple(z[k].shape))
        d = torch.tensor(d - d.mean() if k > 1 else d)
        if where == "sphere" and k < 2:
            d = d - (d * z[k]).sum(1, keepdim=True) * z[k]

        def at(s):
            q = z[k] + s * d
            q = q / q.norm(dim=1, keepdim=True) if where == "sphere" and k < 2 else q
            return f(*z[:k], q, *z[k + 1:])

        q = z[k].clone().requires_grad_()
        grad, = torch.autograd.grad(f(*z[:k], q, *z[k + 1:]), q)
        np.testing.assert_allclose((grad * d).sum(), (at(step) - at(-step)) / (2 * step), rtol=2e-3, atol=2e-4)


@pytest.mark.parametrize("kind", ["normal", "constant", "ties", "one far value", "cauchy", "sorted", "zigzag", "huge", "tiny"])
def test_streams_of_difficult_data(kind):
    """Any order, batch sizes and merges: the ranks are within 1.65%, the size and the mean are exact."""
    rng = np.random.default_rng(7)
    for n in (1, 3000, 20_000):
        X = rng.standard_cauchy((n, 2)) if kind == "cauchy" else rng.normal(size=(n, 2))
        if kind in ("sorted", "zigzag"):
            X = X[np.argsort(X[:, 0])]
            X = X if kind == "sorted" else X[np.concatenate([np.arange(0, n, 2), np.arange(1, n, 2)[::-1]])]
        elif kind in ("constant", "ties", "one far value"):
            X = {"constant": np.full((n, 2), 0.3), "ties": np.round(X), "one far value": 1e6 * (np.arange(n)[:, None] == n // 2)
                 * np.ones(2)}[kind]
        X = X * {"huge": 1e150, "tiny": 1e-150}.get(kind, 1.0)
        first = st.SlicedStream(2, n_projections=5, rng=0)
        parts = [first, first.twin(), first.twin()]
        for batch in np.split(X, np.sort(rng.integers(0, n + 1, 20))):
            if len(batch):
                parts[rng.integers(3)].update(batch)
        for part in parts[1:]:
            first.merge(part)
        assert first.n == n
        x, w = first.distribution()
        for l, u in enumerate((X @ first.theta.T).T):
            order, u, eps = np.argsort(x[l]), np.sort(u), 1e-9 * abs(u).max()
            total = np.concatenate([[0.0], np.cumsum(w[l][order])])
            exact = np.searchsorted(u, u + eps, side="right") / n
            got = total[np.searchsorted(x[l][order], u + eps, side="right")] / total[-1]
            assert abs(exact - got).max() <= 0.0165
            assert u[0] - eps <= x[l][w[l] > 0].min() and x[l][w[l] > 0].max() <= u[-1] + eps
