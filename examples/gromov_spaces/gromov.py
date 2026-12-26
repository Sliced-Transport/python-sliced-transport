# SPDX-License-Identifier: MIT
"""Comparing clouds that live in different spaces with the sliced Gromov-Wasserstein distance.

Three families of 3D shapes are observed in spaces of dimension 3 to 8, each in its own coordinates. The
distances between all pairs should reveal the families. A simple baseline compares the sorted eigenvalues of
the covariance matrices, which do not depend on the coordinates either. The script then matches the points of a
cloud with those of its copy in 8D, where the right partner is known, and compares with the solver of POT.
"""

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.append(str(HERE.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import ot
import render3d

import sliced_transport as st


def shape(kind, n, rng):
    """Centered 3D cloud with unit mean squared norm."""
    t, s = 2 * np.pi * rng.random((2, n))
    if kind == "ring":
        X = np.stack([np.cos(t), np.sin(t), 0.1 * rng.standard_normal(n)], 1)
    elif kind == "helix":
        X = np.stack([0.5 * np.cos(2 * t), 0.5 * np.sin(2 * t), t / np.pi - 1], 1)
    else:
        X = 0.25 * rng.standard_normal((n, 3)) + np.where(s < 1.5, 1.0, -0.3)[:, None] * [1, 0, 0]
    X = X - X.mean(0)
    return X / np.sqrt(np.mean(np.sum(X**2, 1)))


def observe(X, dim, rng):
    """The same cloud in ``dim`` dimensions: a random orthonormal map and a little noise."""
    Q = np.linalg.qr(rng.standard_normal((dim, 3)))[0]
    return X @ Q.T + 0.02 * rng.standard_normal((len(X), dim))


def distances(clouds, n_projections, n_starts):
    """Matrix of the sliced Gromov-Wasserstein distances between clouds of any dimensions."""
    dim = max(X.shape[1] for X in clouds)
    clouds = [np.pad(X, ((0, 0), (0, dim - X.shape[1]))) for X in clouds]
    D = np.zeros((len(clouds), len(clouds)))
    for i in range(len(clouds)):
        for j in range(i):
            D[i, j] = D[j, i] = st.sliced_gromov_wasserstein(clouds[i], clouds[j], n_projections=n_projections,
                                                             n_starts=n_starts, rng=0, max_iter=100, rtol=1e-4)
    return D


def match_points(X, Y):
    """For every point of X, its partner in Y, from the lifted sliced Gromov-Wasserstein plan."""
    _, plan = st.lifted_gromov_wasserstein(X, Y, n_projections=100, rng=0, max_iter=100, rtol=1e-4)
    return plan.to_dense().argmax(1)


def eigenvalue_distances(clouds):
    """Euclidean distances between the sorted eigenvalues of the covariance matrices, padded with zeros."""
    spectra = np.zeros((len(clouds), max(X.shape[1] for X in clouds)))
    for row, X in zip(spectra, clouds):
        row[:X.shape[1]] = np.linalg.eigvalsh(np.cov(X.T, bias=True))[::-1]
    return np.linalg.norm(spectra[:, None] - spectra[None], axis=-1)


def match_points_pot(X, Y, n_starts=1):
    """The same with the Gromov-Wasserstein solver of POT, on the matrices of squared distances.

    The first start is the default one, the others are random matchings. The plan with the lowest cost is kept.
    """
    n, rng, best = len(X), np.random.default_rng(0), (np.inf, None)
    for k in range(n_starts):
        start = np.eye(n)[rng.permutation(n)] / n if k else None
        plan, log = ot.gromov.gromov_wasserstein(ot.dist(X, X), ot.dist(Y, Y), symmetric=True, G0=start, log=True)
        best = min(best, (float(log["gw_dist"]), plan), key=lambda pair: pair[0])
    return best[1].argmax(1)


def shuffled_copy(kind, n, rng):
    """A 3D cloud, its noisy copy in 8D with the points in another order, and the right partner of every point."""
    X, order = shape(kind, n, rng), rng.permutation(n)
    return X, observe(X, 8, rng)[order], np.argsort(order)


def right_place(X, partner, truth, k=5):
    """For every point, whether its partner is the copy of the point itself or of one of its k nearest neighbors."""
    D = ot.dist(X, X)
    source = np.argsort(truth)[partner]
    return (D < D[np.arange(len(X)), source][:, None]).sum(1) <= k


def matching_quality(kinds, n, repeats, seed, path, plain=False):
    """Share of points sent to the right place by the methods, for ``repeats`` pairs of every family."""
    methods = {"lifted sliced Gromov-Wasserstein": match_points, "Gromov-Wasserstein (POT)": match_points_pot,
               "Gromov-Wasserstein (POT), 20 starts": partial(match_points_pot, n_starts=20)}
    shares = {name: {kind: [] for kind in kinds} for name in methods}
    seconds = dict.fromkeys(methods, 0.0)
    for kind in kinds:
        for r in range(repeats):
            X, Y, truth = shuffled_copy(kind, n, np.random.default_rng([seed, r]))
            for name, method in methods.items():
                start = time.perf_counter()
                partner = method(X, Y)
                seconds[name] += (time.perf_counter() - start) / (repeats * len(kinds))
                shares[name][kind].append(float(right_place(X, partner, truth).mean()))
                if kind == "helix" and r == 0 and method is match_points:
                    example = X, Y, partner, truth
    plot_matching(*example, path, plain)
    return {"points": n, "pairs_per_family": repeats, "share_at_the_right_place": shares, "seconds_per_pair": seconds}


def correct_neighbours(D, kinds):
    """Number of clouds whose nearest cloud is of the same family."""
    nearest = np.where(np.eye(len(kinds)), np.inf, D).argmin(1)
    return int(sum(kinds[i] == kinds[j] for i, j in enumerate(nearest)))


def make_clouds(copies, n, rng):
    """``copies`` clouds of each family, each in its own space."""
    kinds = [k for k in ("ring", "helix", "blobs") for _ in range(copies)]
    dims = [int(d) for d in rng.integers(3, 9, len(kinds))]
    return kinds, dims, [observe(shape(k, n, rng), d, rng) for k, d in zip(kinds, dims)]


def run(quick, seed, out, n_seeds=1):
    rng = np.random.default_rng(seed)
    n, copies = (40, 2) if quick else (100, 4)
    kinds, dims, clouds = make_clouds(copies, n, rng)
    D = distances(clouds, 30, 2)
    same = np.equal.outer(kinds, kinds)
    apart = ~np.eye(len(kinds), dtype=bool)
    within, between = [D[same & apart].mean()], [D[~same].mean()]
    correct = {"sliced Gromov-Wasserstein": [correct_neighbours(D, kinds)],
               "covariance eigenvalues": [correct_neighbours(eigenvalue_distances(clouds), kinds)]}
    for s in range(seed + 1, seed + n_seeds):
        _, _, others = make_clouds(copies, n, np.random.default_rng(s))
        others_D = distances(others, 30, 2)
        within.append(others_D[same & apart].mean())
        between.append(others_D[~same].mean())
        correct["sliced Gromov-Wasserstein"].append(correct_neighbours(others_D, kinds))
        correct["covariance eigenvalues"].append(correct_neighbours(eigenvalue_distances(others), kinds))
    results = {"dimensions": dims, "mean_distance_within_a_family": float(np.mean(within)),
               "mean_distance_between_families": float(np.mean(between)),
               "clouds": len(kinds), "correct_nearest_neighbours_per_seed": correct}
    plot(D, kinds, dims, out / "gromov_spaces.png", rng, quick)
    results["matching"] = matching_quality(list(dict.fromkeys(kinds)), n, 2 if quick else 15, seed, out / "matching.png",
                                           quick)
    return results


def plot(D, kinds, dims, path, rng, plain=False):
    fig = plt.figure(figsize=(12, 3.8))
    grid = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.5])
    for k, kind in enumerate(dict.fromkeys(kinds)):
        ax = fig.add_subplot(grid[k])
        cloud = shape(kind, 600, rng)
        render3d.draw(ax, render3d.place([cloud])(cloud), "#0072B2", radius=0.03, plain=plain)
        ax.set_title(kind)
    ax = fig.add_subplot(grid[3])
    image = ax.imshow(D, cmap="viridis")
    names = [f"{k}, {d}D" for k, d in zip(kinds, dims)]
    ax.set_xticks([])
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_title("sliced Gromov-Wasserstein")
    fig.colorbar(image, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_matching(X, Y, partner, truth, path, plain=False):
    """A helix, its copy in 8D with the colors carried by the plan, and where along the helix every point is sent."""
    fig = plt.figure(figsize=(12, 4.2))
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05])
    Y3 = (Y - Y.mean(0)) @ np.linalg.svd(Y - Y.mean(0), full_matrices=False)[2][[1, 2, 0]].T
    color = X[:, 2]
    carried = np.empty(len(Y))
    carried[partner] = color
    Y3[:, 2] *= np.sign(carried @ Y3[:, 2])
    for k, (Z, c, title) in enumerate(((X, color, "helix, 3D"), (Y3, carried, "its copy, 8D (main axes)"))):
        ax = fig.add_subplot(grid[k])
        colors = plt.get_cmap("viridis")(plt.Normalize(color.min(), color.max())(c))
        render3d.draw(ax, render3d.place([Z])(Z), colors, radius=0.035, plain=plain)
        ax.set_title(title)
    ax = fig.add_subplot(grid[2])
    ax.axline((0, 0), slope=1, color="0.4", lw=2, ls="--", label="the right place")
    ax.scatter(color, color[np.argsort(truth)[partner]], s=22, c=color, cmap="viridis", zorder=3)
    ax.set(xlabel="position of the point along the helix", ylabel="position of its match")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="small smoke test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-seeds", type=int, default=None, help="sets of clouds for the neighbors (default 10, quick 1)")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: outputs, or outputs/quick)")
    cfg = ap.parse_args(argv)
    out = cfg.out or HERE / "outputs" / ("quick" if cfg.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    results = run(cfg.quick, cfg.seed, out, cfg.n_seeds or (1 if cfg.quick else 10))
    results["seconds"] = round(time.perf_counter() - start, 1)
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(results, indent=1))
    return results


if __name__ == "__main__":
    main()
