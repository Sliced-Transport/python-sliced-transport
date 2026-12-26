# SPDX-License-Identifier: MIT
"""Transport between Gaussian mixtures: distances, couplings of components, and a map for color transfer.

A Gaussian mixture is a discrete measure whose atoms are Gaussians. The projections of the library send
each Gaussian to one number, so two mixtures are compared by sorting their components.
"""

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import ot
from matplotlib.patches import Ellipse
from PIL import Image
from sklearn.datasets import make_moons
from sklearn.mixture import GaussianMixture as Fit

import sliced_transport as st
from sliced_transport import gmm

BLUE, RED, GREEN, ORANGE, PURPLE = "#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7"

def fit(X, K, seed):
    """Expectation-maximization fit as a library mixture."""
    m = Fit(K, random_state=seed, reg_covar=1e-4).fit(X)
    return st.GaussianMixture(m.weights_ / m.weights_.sum(), m.means_, m.covariances_)


def exact_cost(P, Q):
    """Squared mixture-Wasserstein distance (Delon and Desolneux, 2020), solved with POT."""
    M = gmm.bures_wasserstein_matrix(P.means, P.covariances, Q.means, Q.covariances)
    return float(ot.emd2(P.weights, Q.weights, M))


def half_moons_and_ring(n, rng, seed):
    """Source: two half moons. Target: a noisy ring next to them."""
    X = make_moons(n, noise=0.07, random_state=seed)[0]
    t = rng.uniform(0, 2 * np.pi, n)
    Y = np.stack([1.2 * np.cos(t), 1.2 * np.sin(t)], 1) + 0.08 * rng.standard_normal((n, 2)) + [3.2, 0.3]
    return X, Y


def compare_projections(P, Q, exact, counts, reps, seed):
    """For each projection: the sliced distance, and the cost of the cheapest projection against the exact cost."""
    distance, ratio = {}, {}
    for kind in ("mix", "smix", "b", "b1d"):
        distance[kind] = float(gmm.sliced_mixture_wasserstein(P, Q, projection=kind, n_projections=500, rng=seed))
        ratio[kind] = [float(np.mean([gmm.lifted_sliced_mixture_transport(P, Q, projection=kind, n_projections=L, rng=r)[0]
                                      for r in range(reps)])) / exact for L in counts]
    return distance, ratio


def exact_w2(X, Y):
    """Exact Wasserstein distance between two clouds of points (POT)."""
    return float(ot.emd2([], [], ot.dist(X, Y))) ** 0.5


def map_points(quick, seed, rng, out):
    """Couple the components of two mixtures, map the points of the source, and check the result."""
    n, K = (500, 6) if quick else (3000, 12)
    counts = [1, 10, 100] if quick else [1, 3, 10, 30, 100, 300, 1000]
    X, Y = half_moons_and_ring(n, rng, seed)
    P, Q = fit(X, K, seed), fit(Y, K, seed)
    exact = exact_cost(P, Q)
    distance, ratio = compare_projections(P, Q, exact, counts, 3 if quick else 20, seed)
    better = gmm.optimize_mixture_slice(P, Q, n_projections=10, n_steps=20 if quick else 100, rng=seed)

    _, plan = gmm.lifted_sliced_mixture_transport(P, Q, n_projections=300, rng=seed)
    mapped = gmm.mixture_map(P, Q, plan)(X)

    half = n // 2
    plot_transport(X, Y, mapped, P, Q, plan, counts, ratio, out / "mixture_transport.png")
    return {"components": K, "exact_cost": exact, "sliced_distance": distance,
            "lifted_cost_over_exact": {kind: dict(zip(map(str, counts), r)) for kind, r in ratio.items()},
            "optimized_slice": {"start_over_exact": better.initial_value / exact,
                                "end_over_exact": float(better.value) / exact},
            "exact_W2_to_target": {"source": exact_w2(X[:half], Y[:half]),
                                   "mapped source": exact_w2(mapped[:half], Y[:half]),
                                   "two halves of the target": exact_w2(Y[half:2 * half], Y[:half])}}


def map_colors(quick, seed, rng, out):
    """Color transfer: a mixture is fitted to the pixels of each image, then every pixel is mapped."""
    step = 8 if quick else 1
    photos = HERE.parent / "color_transfer" / "images"
    A, B = (np.asarray(Image.open(photos / f))[::step, ::step] / 255.0 for f in ("mountain.jpg", "sunset.jpg"))
    pixels_A, pixels_B = A.reshape(-1, 3), B.reshape(-1, 3)
    some_A, some_B = (p[rng.permutation(len(p))[:5000]] for p in (pixels_A, pixels_B))
    P, Q = fit(some_A, 10, seed), fit(some_B, 10, seed)
    start = time.perf_counter()
    _, plan = gmm.lifted_sliced_mixture_transport(P, Q, n_projections=500, rng=seed)
    mapped = np.clip(gmm.mixture_map(P, Q, plan)(pixels_A), 0, 1)
    seconds = time.perf_counter() - start

    theta = st.SphereIID().sample(200, 3, rng=1, like=A)
    plot_colors(A, B, mapped.reshape(A.shape), out / "mixture_colors.png")
    return {"pixels": len(pixels_A), "seconds_plan_and_map": round(seconds, 2),
            "SW2_before": float(st.sliced_wasserstein(pixels_A, pixels_B, theta=theta)),
            "SW2_after": float(st.sliced_wasserstein(mapped, pixels_B, theta=theta))}


def run(quick, seed, out):
    """Both experiments; returns the numbers."""
    rng = np.random.default_rng(seed)
    results = map_points(quick, seed, rng, out)
    results["color_transfer"] = map_colors(quick, seed, rng, out)
    return results


def draw_mixture(ax, mixture, color):
    """One ellipse per component, at two standard deviations."""
    for w, m, S in zip(mixture.weights, mixture.means, mixture.covariances):
        lam, V = np.linalg.eigh(S)
        ax.add_patch(Ellipse(m, *(4 * np.sqrt(lam)), angle=np.degrees(np.arctan2(V[1, 0], V[0, 0])),
                             color=color, alpha=0.25 + min(0.5, w), lw=0))


def plot_transport(X, Y, mapped, P, Q, plan, counts, ratio, path):
    """Top: the coupling of the components and the mapped points. Bottom: the cost against the number of projections."""
    with plt.rc_context({"font.size": 13, "axes.titlesize": 14, "legend.fontsize": 12}):
        fig = plt.figure(figsize=(9, 7.8))
        grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.5))
        left, right, bottom = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
        draw_mixture(left, P, BLUE)
        draw_mixture(left, Q, RED)
        W = plan.to_dense()
        for i, j in zip(*np.nonzero(W > 1e-6)):
            left.plot(*np.stack([P.means[i], Q.means[j]]).T, color="0.3", lw=2 + 4.8 * W[i, j] ** 0.5, alpha=0.7)
        left.set(title="coupling of the components", aspect="equal")
        right.scatter(*Y[:800].T, s=5, color=RED, alpha=0.4, label="target")
        right.scatter(*X[:800].T, s=5, color=BLUE, alpha=0.4, label="source")
        right.scatter(*mapped[:800].T, s=5, color=GREEN, alpha=0.8, label="mapped source")
        right.legend(markerscale=3, ncols=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12),
                     columnspacing=1, handletextpad=0.2)
        right.set(title="map between the mixtures", aspect="equal")
        lines = {"mix": dict(label="Mix-SW", color=BLUE, marker="o"),
                 "smix": dict(label="SMix-W", color=ORANGE, marker="s", ls="--"),
                 "b": dict(label="Busemann", color=GREEN, marker="^"),
                 "b1d": dict(label="Busemann, 1D", color=PURPLE, marker="D", ls="--")}
        for kind, r in ratio.items():
            bottom.plot(counts, r, lw=2.8, ms=9, **lines[kind])
        bottom.axhline(1, color="0.3", lw=2, ls=":", label="exact cost")
        bottom.set(xscale="log", xlabel="number of projections", ylabel="lifted cost / exact cost",
                   title="cheapest projection against the exact cost")
        bottom.set_yticks([1, 1.05, 1.1, 1.15, 1.2])
        bottom.legend(frameon=False, fontsize=13, handlelength=3)
        fig.tight_layout()
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)


def plot_colors(A, B, C, path):
    """The two images and the recolored one."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))
    for ax, image, name in zip(axes, (A, B, C), ("source", "target colors", "mixture map")):
        ax.imshow(image)
        ax.set(title=name, xticks=[], yticks=[])
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="small smoke test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: outputs, or outputs/quick)")
    cfg = ap.parse_args(argv)
    out = cfg.out or HERE / "outputs" / ("quick" if cfg.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    results = run(cfg.quick, cfg.seed, out)
    results["seconds"] = round(time.perf_counter() - start, 1)
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(results, indent=1))
    return results


if __name__ == "__main__":
    main()
