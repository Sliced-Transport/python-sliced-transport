# SPDX-License-Identifier: MIT
"""Recognizing 3D objects from their point clouds, with sliced Wasserstein vectors.

Eight kinds of objects are built from boxes and tubes of random sizes, seen from a random side, and sampled with 150 to
500 noisy points. Every cloud becomes one vector (``st.sliced_wasserstein_embedding``), and a new cloud gets the kind of
the closest training vector. Three simple descriptions of a cloud and exact optimal transport are compared.
"""

import argparse
import json
import sys
import time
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
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsClassifier

import sliced_transport as st

COLORS = {"table": "#0072B2", "chair": "#E69F00", "stool": "#009E73", "lamp": "#D55E00", "shelf": "#56B4E9",
          "bed": "#CC79A7", "bottle": "#8C6D1F", "cup": "#2F4358"}
KINDS = list(COLORS)
STYLES = {"SW vectors": ("#0072B2", "o"), "histograms along the axes": ("#E69F00", "s"),
          "counts in 6 x 6 x 6 cells": ("#009E73", "^"), "moments": ("#CC79A7", "D")}


def box(center, size):
    return "box", center, size


def tube(center, radius, height, top_radius=None):
    return "tube", center, (radius, radius if top_radius is None else top_radius, height)


def legs(width, depth, height):
    return [box((0.45 * i * width, 0.45 * j * depth, height / 2), (0.06, 0.06, height)) for i in (-1, 1) for j in (-1, 1)]


def parts(kind, rng):
    """The boxes and tubes of one object, with random sizes."""
    u = rng.uniform
    if kind == "table":
        w, d, h = u(0.95, 1.55), u(0.6, 1), u(0.6, 1)
        return [box((0, 0, h), (w, d, 0.06)), *legs(w, d, h)]
    if kind == "chair":
        w, seat, back = u(0.5, 0.7), u(0.45, 0.6), u(0.5, 0.7)
        return [box((0, 0, seat), (w, w, 0.06)), *legs(w, w, seat), box((0, w / 2, seat + back / 2), (w, 0.06, back))]
    if kind == "stool":
        r, h = u(0.2, 0.35), u(0.6, 1)
        feet = [tube((0.8 * r * np.cos(t), 0.8 * r * np.sin(t), h / 2), 0.03, h) for t in (0, 2.1, 4.2)]
        return [tube((0, 0, h), r, 0.06), *feet]
    if kind == "lamp":
        h = u(1, 1.5)
        return [tube((0, 0, 0.03), u(0.15, 0.25), 0.06), tube((0, 0, h / 2), 0.03, h),
                tube((0, 0, h), u(0.25, 0.35), u(0.25, 0.4), top_radius=0.15)]
    if kind == "shelf":
        w, d, h = u(0.65, 1.05), u(0.25, 0.4), u(1, 1.5)
        boards = [box((0, 0, z), (w, d, 0.06)) for z in np.linspace(0.03, h, rng.integers(3, 6))]
        return [*boards, *(box((i * w / 2, 0, h / 2), (0.06, d, h)) for i in (-1, 1))]
    if kind == "bed":
        w, length, head = u(0.6, 1), u(1.3, 1.7), u(0.5, 0.8)
        return [box((0, 0, 0.3), (w, length, 0.2)), box((0, length / 2, head / 2), (w, 0.06, head)), *legs(w, length, 0.25)]
    if kind == "bottle":
        r, h = u(0.15, 0.25), u(0.6, 0.9)
        return [tube((0, 0, h / 2), r, h), tube((0, 0, h + 0.1), r, 0.2, top_radius=0.06), tube((0, 0, h + 0.3), 0.06, 0.2)]
    r, h = u(0.25, 0.35), u(0.5, 0.7)
    return [tube((0, 0, h / 2), 0.8 * r, h, top_radius=r), box((r + 0.12, 0, h / 2), (0.05, 0.05, h / 2)),
            *(box((r + 0.05, 0, z * h), (0.15, 0.05, 0.05)) for z in (0.25, 0.75))]


def sample_part(part, rng, density=4000):
    """Points spread evenly on the surface of a box, or on the side and the bottom of a tube."""
    shape, center, size = part
    if shape == "box":
        faces = np.array([size[1] * size[2], size[0] * size[2], size[0] * size[1]])
        n = rng.poisson(2 * faces.sum() * density)
        X, axis = rng.random((n, 3)) - 0.5, rng.choice(3, n, p=faces / faces.sum())
        X[np.arange(n), axis] = rng.choice([-0.5, 0.5], n)
        return X * size + center
    bottom, top, height = size
    n, m = rng.poisson(np.pi * density * np.array([(bottom + top) * height, bottom**2]))
    z, angle = np.append(rng.random(n), np.zeros(m)), 2 * np.pi * rng.random(n + m)
    r = np.append(bottom + (top - bottom) * z[:n], bottom * np.sqrt(rng.random(m)))
    return np.stack([r * np.cos(angle), r * np.sin(angle), (z - 0.5) * height], 1) + center


def make_object(kind, rng, noise=0.02):
    """A cloud of 150 to 500 noisy points, turned around the vertical axis, centered and scaled."""
    X = np.concatenate([sample_part(part, rng) for part in parts(kind, rng)])
    X = X[rng.choice(len(X), rng.integers(150, 501), replace=False)]
    angle = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(angle), np.sin(angle)
    X = X @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + noise * rng.standard_normal(X.shape)
    X = X - X.mean(0)
    return X / np.sqrt((X**2).sum(1).mean())


def dataset(per_kind, seed):
    """``per_kind`` clouds of every kind, and their labels."""
    rng = np.random.default_rng(seed)
    labels = np.tile(np.arange(len(KINDS)), per_kind)
    return [make_object(KINDS[k], rng) for k in labels], labels


def describe(clouds):
    """Name -> array with one row per cloud."""
    def moments(X):
        return np.concatenate([np.cov(X.T)[np.triu_indices(3)], (X**3).mean(0)])

    edges = np.linspace(-2, 2, 7)
    inside = [np.clip(X, -1.999, 1.999) for X in clouds]
    M = np.array([moments(X) for X in clouds])
    return {"SW vectors": st.sliced_wasserstein_embedding(clouds, n_projections=50, rng=0),
            "histograms along the axes": np.array([np.concatenate([np.histogram(x, 20, (-2, 2))[0] / len(X) for x in X.T])
                                                   for X in inside]),
            "counts in 6 x 6 x 6 cells": np.array([np.histogramdd(X, (edges,) * 3)[0].ravel() / len(X) for X in inside]),
            "moments": (M - M.mean(0)) / M.std(0)}


def accuracies(train_sizes, n_test, n_seeds):
    """Accuracy of the nearest neighbor for every description, number of training clouds per kind, and seed."""
    result = {name: {str(size): [] for size in train_sizes} for name in STYLES}
    most = max(train_sizes) * len(KINDS)
    for seed in range(n_seeds):
        clouds, labels = dataset(max(train_sizes) + n_test, seed)
        for name, F in describe(clouds).items():
            for size in train_sizes:
                train = slice(0, size * len(KINDS))
                model = KNeighborsClassifier(1).fit(F[train], labels[train])
                result[name][str(size)].append(float(model.score(F[most:], labels[most:])))
    return result


def against_exact(n_train, n_test, seed):
    """Accuracy and seconds with exact optimal transport and with the vectors, on the same clouds."""
    clouds, labels = dataset(n_train + n_test, seed)
    train = n_train * len(KINDS)
    start = time.perf_counter()
    D = np.array([[ot.emd2([], [], ot.dist(X, Y)) for Y in clouds[:train]] for X in clouds[train:]])
    exact = {"accuracy": float((labels[D.argmin(1)] == labels[train:]).mean()), "seconds": time.perf_counter() - start}
    start = time.perf_counter()
    E = st.sliced_wasserstein_embedding(clouds, n_projections=50, rng=0)
    nearest = ot.dist(E[train:], E[:train]).argmin(1)
    sliced = {"accuracy": float((labels[nearest] == labels[train:]).mean()), "seconds": time.perf_counter() - start}
    return {"training_clouds": train, "test_clouds": len(clouds) - train, "exact": exact, "sliced": sliced}


def run(quick, seed, out):
    sizes, n_test, n_seeds = ([2, 4], 4, 2) if quick else ([2, 5, 10, 20, 40], 25, 5)
    results = {"accuracy": accuracies(sizes, n_test, n_seeds), "against_exact": against_exact(*((2, 2) if quick else (5, 10)), seed)}
    clouds, labels = dataset(8 if quick else 60, seed)
    plot(clouds, labels, results["accuracy"], out / "objects.png", seed)
    return results


def plot(clouds, labels, accuracy, path, seed, plain=False):
    """One cloud of every kind, a map of the vectors, and the accuracy against the number of training clouds."""
    with plt.rc_context({"font.size": 12}):
        fig = plt.figure(figsize=(12, 9.6))
        grid = fig.add_gridspec(3, 8, height_ratios=[1.5, 1.5, 2.9])
        for k, kind in enumerate(KINDS):
            ax = fig.add_subplot(grid[k // 4, 2 * (k % 4):2 * (k % 4) + 2])
            render3d.draw(ax, render3d.place(clouds[k:k + 1])(clouds[k]), COLORS[kind], radius=0.035, plain=plain)
            ax.set_title(kind, color=COLORS[kind], fontsize=15)
        ax = fig.add_subplot(grid[2, :4])
        E = st.sliced_wasserstein_embedding(clouds, n_projections=50, rng=0)
        Z = TSNE(random_state=seed, perplexity=min(30, len(E) / 4)).fit_transform(E)
        for k, kind in enumerate(KINDS):
            ax.scatter(*Z[labels == k].T, s=22, color=COLORS[kind], label=kind)
        ax.set(title="map of the vectors, one point per cloud", xticks=[], yticks=[])
        ax.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.01), frameon=False, handletextpad=0.1,
                  columnspacing=1.2, markerscale=1.5)
        ax = fig.add_subplot(grid[2, 4:])
        for name, (color, marker) in STYLES.items():
            sizes = [int(size) for size in accuracy[name]]
            ax.plot(sizes, [np.mean(v) for v in accuracy[name].values()], color=color, marker=marker, lw=2.8, ms=8, label=name)
        ax.set(xscale="log", xlabel="training clouds of every kind", title="share of new clouds recognized")
        ax.set_xticks(sizes, sizes)
        ax.minorticks_off()
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="lower right")
        fig.tight_layout()
        fig.savefig(path, dpi=130)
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
