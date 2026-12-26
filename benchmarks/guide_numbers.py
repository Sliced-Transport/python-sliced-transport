# SPDX-License-Identifier: MIT
"""Recomputes the measured numbers in the text of the user guide that come from no example or other benchmark.

Each function belongs to one page of ``docs/user_guide`` and gives the lines of its table, with the settings.
The parts ``timing`` and ``gpu`` measure times, which depend on the computer (``gpu`` needs an NVIDIA GPU and
PyTorch); close other programs first.

Usage::

    python benchmarks/guide_numbers.py                    # all parts, about 10 minutes; writes outputs/guide_numbers.md
    python benchmarks/guide_numbers.py orlicz line        # prints some parts
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import sliced_transport as st
from sliced_transport.backends import get_backend
from sliced_transport.costs import ExpN, HuberN
from sliced_transport.metric import _weigh_split


def percent(x, digits=1):
    return f"{100 * x:.{digits}f}%"


def changed_copy(d, n=500, shift=2.0, spread=3.0, axes="same", seed=0):
    """A sample of N(0, I), and a copy with another spread along some axes and a mean moved along the first one."""
    X = np.random.default_rng(seed).normal(size=(n, d))
    scale = np.ones(d)
    if axes == "same":
        scale[0] = spread
    else:
        scale[1:] = spread
    Y = X * scale
    Y[:, 0] += shift
    return X, Y


def split_table(n_projections=200_000):
    """Relative standard error of SW_2^2 with 100 projections, for the three values of ``split_mean``."""
    yield "| dimension, change | `False` | `True` | `'auto'` |\n|---|---|---|---|"
    for axes, name in (("same", "shift and spread along the same axis"), ("other", "shift along one axis, spread along the others")):
        for d in (2, 10):
            X, Y = changed_copy(d, axes=axes)
            cells = []
            for split in (False, True, "auto"):
                costs = st.sliced_cost_details(X, Y, n_projections=n_projections, rng=1, split_mean=split).costs
                cells.append(percent(costs.std() / 10 / costs.mean(), 2))
            yield f"| {d}, {name} | " + " | ".join(cells) + " |"


def split_weight(pool=60_000):
    """Shift of the value because the weight is estimated from the same L projections: largest over 18 pairs of clouds."""
    nx, worst = get_backend(np.zeros(1)), {3: 0.0, 10: 0.0, 30: 0.0}
    for d in (2, 10, 50):
        for shift, spread, axes in ((0.5, 1.5, "same"), (0.5, 1.5, "other"), (2, 3, "same"), (2, 3, "other"),
                                    (1, 0.5, "same"), (1, 0.5, "other")):
            X, Y = changed_copy(d, 100, shift, spread, axes)
            theta = st.SphereIID().sample(pool, d, rng=2, like=X)
            z = X.mean(0) - Y.mean(0)
            scale = z @ z / d
            split = np.concatenate([np.mean((np.sort(t @ (X - X.mean(0)).T) - np.sort(t @ (Y - Y.mean(0)).T)) ** 2, 1)
                                    for t in np.split(theta, 12)]) + scale
            gap = (theta @ z) ** 2 - scale
            best = np.clip(-np.mean((split - split.mean()) * gap) / np.mean(gap * gap), 0, 1)
            for L in worst:
                m, k = pool // L, pool // L * L
                value = _weigh_split(nx, split[:k].reshape(m, 1, L), np.broadcast_to(z, (m, 1, 1, d)),
                                     theta[:k].reshape(m, 1, L, d), np.full((m, 1, 1), scale))
                fixed = (split + best * gap)[:k]
                worst[L] = max(worst[L], abs(value.mean() - fixed.mean()) / fixed.mean())
    yield "largest shift over 18 pairs: " + ", ".join(f"{percent(w, 2)} with {L} projections" for L, w in worst.items())


def batch_size(steps=600, d=8):
    """backends.md: standard deviation learned by the model x = s z, z ~ N(0, I), from batches of N(0, I)."""
    found = []
    for n in (8, 32, 256):
        rng, s, last = np.random.default_rng(0), 0.5, []
        for _ in range(steps):
            Z, Y = rng.normal(size=(2, n, d))
            theta = st.SphereIID().sample(50, d, rng=rng, like=Z)
            u, v = np.sort(theta @ Z.T), np.sort(theta @ Y.T)
            s -= 0.05 * 2 * np.mean(u * (s * u - v))
            last.append(s)
        found.append(f"{np.mean(last[steps // 2:]):.2f} with batches of {n}")
    yield "learned standard deviation (true value 1): " + ", ".join(found)


def fair_barycenter():
    """barycenters.md: the clouds and calls of the page."""
    rng = np.random.default_rng(0)
    clouds = [rng.normal(size=(300, 2)), rng.normal(size=(300, 2)) * [2.0, 0.5] + [6, 0], rng.normal(size=(200, 2)) * 0.5 + [0, 3]]
    for fair in (False, True):
        Z = st.sliced_wasserstein_barycenter(clouds, n_points=250, fair=fair, rng=0)
        yield f"fair={fair}: " + ", ".join(f"{st.sliced_wasserstein(Z, c, n_projections=1000, rng=1):.2f}" for c in clouds)


def equal_law(d=10):
    """choose.md: SW between two samples of N(0, I)."""
    for n, repeats in ((100, 50), (1000, 20), (10_000, 5)):
        values = []
        for r in range(repeats):
            X, Y = np.random.default_rng(r).normal(size=(2, n, d))
            values.append(st.sliced_wasserstein(X, Y, rng=r))
        yield f"n = {n}: SW = {np.mean(values):.3f}"


def line(seeds=100):
    """line.md: ten outliers among 500 points in dimension 5, with and without trimming."""
    values = np.zeros((seeds, 4))
    for seed in range(seeds):
        X, Y = np.random.default_rng(seed).normal(size=(2, 500, 5))
        bad = Y.copy()
        bad[:10] = 30
        values[seed] = [st.sliced_wasserstein(X, Z, quantile=q, rng=seed)
                        for q in (None, st.TrimmedQuantile(0.05)) for Z in (Y, bad)]
    a, b, c, e = values.mean(0)
    yield f"all points: {a:.2f}, then {b:.2f} with outliers; TrimmedQuantile(0.05): {c:.2f}, then {e:.2f}"


def orlicz(seeds=20):
    """orlicz.md: growth of the distances when 10 of 1,000 points move by 20 along the first axis."""
    distances = {
        "Orlicz, HuberN(1)": lambda X, Y, s: st.sliced_orlicz_wasserstein(X, Y, phi=HuberN(1.0), rng=s),
        "SW_1": lambda X, Y, s: st.sliced_wasserstein(X, Y, p=1, rng=s),
        "Orlicz, HuberN(2)": lambda X, Y, s: st.sliced_orlicz_wasserstein(X, Y, phi=HuberN(2.0), rng=s),
        "SW_2": lambda X, Y, s: st.sliced_wasserstein(X, Y, p=2, rng=s),
        "Orlicz, ExpN(2)": lambda X, Y, s: st.sliced_orlicz_wasserstein(X, Y, phi=ExpN(2.0), rng=s)}
    factors = {name: [] for name in distances}
    for seed in range(seeds):
        X, Y = np.random.default_rng(seed).normal(size=(2, 1000, 5))
        Y += 0.5
        moved = Y.copy()
        moved[:10, 0] += 20
        for name, f in distances.items():
            factors[name].append(f(X, moved, seed) / f(X, Y, seed))
    for name, r in factors.items():
        yield f"{name}: {np.mean(r):.2f}"


def average_plan(seeds=20):
    """plans.md: variance of the barycentric projection of the average plan, divided by that of Y."""
    share = []
    for seed in range(seeds):
        X, Y = np.random.default_rng(seed).normal(size=(2, 500, 10))
        T = st.sliced_barycentric(X, Y, n_projections=200, rng=seed)
        share.append(T.var(0).sum() / Y.var(0).sum())
    yield f"variance of T(X) / variance of Y, d = 10, L = 200: {percent(np.mean(share))}"


def geodesic_rounding():
    """projections.md: error of the geodesic coordinate of the point at distance t on the geodesic itself."""
    theta = st.SphereIID().sample(200, 3, rng=0, like=np.zeros(1))
    for dtype, t in ((np.float32, 8.0), (np.float64, 15.0)):
        points = (np.tanh(t / 2) * theta).astype(dtype)
        found = np.array([st.projections.Poincare("geodesic")(x[None], w[None]) for x, w in zip(points, theta.astype(dtype), strict=True)])
        yield f"{dtype.__name__}, distance {t:g}: largest error {np.abs(np.abs(found) - t).max():.2g}"


def sinkhorn_iterations(n=200):
    """regularized.md: iterations until the marginal error is below 1e-6, with 5 seeds."""
    from sliced_transport import regularized as reg
    for eps in (1, 0.1, 0.03, 0.01, 0.003):
        counts = []
        for d in (2, 10):
            for seed in range(5):
                X, Y = np.random.default_rng(seed).normal(size=(2, n, d))
                C = ((X[:, None] - Y[None]) ** 2).sum(-1)
                w = np.full(n, 1 / n)
                ref = st.sliced_reference_plan(X, Y, rng=seed)
                kw = dict(n_iter=20_000, check_every=10)
                nx, a, b, C, ref = reg._prepare_sinkhorn(w, w, C, ref, eps * C.mean(), kw["n_iter"], kw["check_every"])
                log = reg._sinkhorn(nx, a, b, C, ref, eps * C.mean(), tol=1e-6, log_domain=True, return_log=True, warn=False, **kw)[1]
                counts.append(log["n_iter"])
        yield f"eps / mean(C) = {eps}: median {np.median(counts):.0f} iterations, {min(counts)} to {max(counts)}"


def cdf_error(seeds=20):
    """streaming_cdf.md: relative error of the estimate from distribution functions."""
    for d in (3, 10):
        X = np.random.default_rng(0).normal(size=(1500, d))
        Y = np.random.default_rng(1).normal(size=(800, d)) + 1
        true = st.sliced_wasserstein(X, Y, n_projections=20_000, rng=0)
        for L in (1000, 20_000):
            errors = []
            for seed in range(seeds):
                mu = st.CDFStream(d, radius=8.0, n_projections=L, rng=seed)
                nu = mu.twin()
                mu.update(X)
                nu.update(Y)
                errors.append(st.cdf_sliced_wasserstein(mu, nu) / true - 1)
            yield f"d = {d}, {L} projections: relative error {percent(np.sqrt(np.mean(np.square(errors))))}"


def groups(runs=5):
    """transfer.md: share of the moved points whose nearest neighbor in the second cloud is of their own group."""
    from scipy.spatial import cKDTree
    shares = []
    for run in range(runs):
        rng = np.random.default_rng(run)
        centers = 2 * rng.normal(size=(4, 30))
        la, lb = np.repeat(np.arange(4), [100, 200, 300, 400]), np.repeat(np.arange(4), [400, 300, 200, 100])
        A, B = centers[la] + rng.normal(size=(1000, 30)), centers[lb] + rng.normal(size=(1000, 30)) + 0.5
        scale = np.concatenate([A, B]).std(0)
        A, B = A / scale, B / scale
        row = []
        for reg_m in (None, 1.0, 0.1):
            wa = wb = None
            if reg_m:
                _, wa, wb = st.unbalanced_sliced_ot(A, B, reg_m=reg_m, rng=0, return_weights=True)
            moved = st.SliceMatchingMap(n_steps=10, n_quantiles=20, rng=0).fit(A, B, wa, wb).transform(A)
            row.append(np.mean(lb[cKDTree(B).query(moved)[1]] == la))
        shares.append(row)
    a, b, c = np.mean(shares, 0)
    yield f"map alone {percent(a)}, reg_m=1.0 {percent(b)}, reg_m=0.1 {percent(c)}"


def half_torus():
    """unbalanced.md: colors moved from a torus (1,000 points) to a half torus (500 points)."""
    def torus(n, rng, half):
        u, v = rng.uniform(0, np.pi if half else 2 * np.pi, n), rng.uniform(0, 2 * np.pi, n)
        r = 1 + 0.4 * np.cos(v)
        return np.stack([r * np.cos(u), r * np.sin(u), 0.4 * np.sin(v)], 1)

    errors, plain = [], []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        X, Y = torus(500, rng, True), torus(1000, rng, False)
        cx, cy = (0.5 + Z / 2.8 for Z in (X, Y))
        _, wx, wy = st.unbalanced_sliced_ot(X, Y, reg_m=0.1, rng=0, return_weights=True)
        _, P = st.sliced_regularized_ot(X, Y, wx / wx.sum(), wy / wy.sum(), eps=0.05, rng=0, return_plan=True, warn=False)
        errors.append(np.abs(P @ cy / P.sum(1, keepdims=True) - cx).mean())
        plain.append(np.abs(cy.mean(0) - cx).mean())
    yield f"mean color error {np.mean(errors):.3f}, with one average color {np.mean(plain):.3f}"


def triangle(starts=400):
    """optimal.md: value of OSW from random starts on the triangle of the page (exact value 1)."""
    sys.path.insert(0, str(HERE.parent / "examples" / "optimized_slicing"))
    from small_pairs import triangle_pair
    X, Y = triangle_pair()
    for L in (3, 12):
        values = []
        for seed in range(starts):
            init = np.random.default_rng(seed).normal(size=(L, 2))
            init /= np.linalg.norm(init, 2)
            values.append(st.optimize_slices(X, Y, n_projections=L, init=init).value)
        yield f"{L} projections: median {np.median(values):.2f} over {starts} random starts"


def high_dimension(pairs=20, n=100, L=1024):
    """qmc_details.md: relative RMSE of the samplers on SW_2^2 above dimension 3, without the exact mean term."""
    samplers = {"Monte Carlo": st.SphereIID(), "GQSW": st.GaussianQMC(), "DQSW": st.EnergyQMC("distance"), "CQSW": st.EnergyQMC()}
    yield "| d | " + " | ".join(samplers) + " |\n" + "|---" * (len(samplers) + 1) + "|"
    for d in (4, 5, 10, 16, 32):
        fine = st.GaussianQMC(scramble=True).sample(2**14, d, rng=0, like=np.zeros(1))
        sets = {name: sampler.sample(L, d, rng=0, like=np.zeros(1)) for name, sampler in samplers.items()}
        errors = []
        for pair in range(pairs):
            rng = np.random.default_rng([d, pair])
            X, Y = rng.normal(size=(2, n, d))
            Y = Y * rng.uniform(0.5, 1.5, d) + 0.5 * rng.normal(size=d)
            cost = lambda theta: np.mean((np.sort(theta @ X.T) - np.sort(theta @ Y.T)) ** 2)
            sets["Monte Carlo"] = samplers["Monte Carlo"].sample(L, d, rng=rng, like=X)
            true = cost(fine)
            errors.append([cost(theta) / true - 1 for theta in sets.values()])
        yield f"| {d} | " + " | ".join(f"{e:.1e}" for e in np.sqrt(np.mean(np.square(errors), 0))) + " |"


def median_ms(f, repeats=20, wait=lambda: None):
    f()
    seconds = []
    for _ in range(repeats):
        wait()
        t = time.perf_counter()
        f()
        wait()
        seconds.append(time.perf_counter() - t)
    return 1000 * statistics.median(seconds)


def timing():
    """choose.md and qmc.md: exact OT with POT, and the time to compute a set of directions."""
    import ot
    for n in (1000, 3000):
        X, Y = np.random.default_rng(0).normal(size=(2, n, 10))
        yield f"ot.emd2, n = {n}, d = 10: {median_ms(lambda: ot.emd2([], [], ot.dist(X, Y), numItermax=10**6), 3) / 1000:.2f} s"
    for L in (100, 256):
        times = []
        for d in (3, 10, 32, 128):
            t = time.perf_counter()
            st.EnergyQMC("variance").sample(L, d, rng=0, like=np.zeros(1))
            times.append(time.perf_counter() - t)
        yield f"EnergyQMC('variance'), {L} directions: at most {max(times):.1f} s in dimension 3, 10, 32 and 128"


def gpu():
    """accuracy.md and backends.md: cost of the default split and of ``check_values`` for a loss with its gradient."""
    import torch
    if not torch.cuda.is_available():
        yield "no NVIDIA GPU"
        return
    yield torch.cuda.get_device_name() + ", PyTorch " + torch.__version__
    generator = torch.Generator("cuda").manual_seed(0)

    def step(n, d, L, **options):
        X, Y = (torch.randn(n, d, device="cuda", generator=generator) for _ in range(2))

        def f():
            x = X.clone().requires_grad_(True)
            st.sliced_cost(x, Y, n_projections=L, rng=generator, **options).backward()
        return median_ms(f, 100, torch.cuda.synchronize)

    yield (f"256 points, 256 projections, d = 3: {step(256, 3, 256):.1f} ms, with split_mean=False "
           f"{step(256, 3, 256, split_mean=False):.1f} ms")
    for n in (256, 20_000):
        off = step(n, 50, 100)
        st.check_values(True)
        on = step(n, 50, 100)
        st.check_values(False)
        yield f"{n} points, 100 projections, d = 50: {off:.1f} ms, with check_values(True) {on:.1f} ms"


PARTS = {f.__name__: f for f in (split_table, split_weight, batch_size, fair_barycenter, equal_law, line, orlicz, average_plan,
                                 geodesic_rounding, sinkhorn_iterations, cdf_error, groups, half_torus, triangle, high_dimension, timing, gpu)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parts", nargs="*", help=", ".join(PARTS) + " (default: all, and write the results)")
    names = parser.parse_args(argv).parts
    text = "# Measured numbers of the user guide\n"
    for name in names or PARTS:
        part = PARTS[name]
        text += f"\n## {name}\n\n{part.__doc__.strip()}\n\n"
        print(f"\n{name}", flush=True)
        for row in part():
            print(row, flush=True)
            text += row + ("\n" if row.startswith("|") else "\n\n")
    if not names:
        (HERE / "outputs" / "guide_numbers.md").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
