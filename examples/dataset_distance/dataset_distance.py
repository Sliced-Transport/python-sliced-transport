# SPDX-License-Identifier: MIT
"""Distance between labeled datasets: the sliced optimal transport dataset distance (s-OTDD).

A labeled dataset is a cloud of pairs (feature, label), where a label is the distribution q_y of the features of its
class. A projection maps a pair to one number (K. Nguyen, H. Nguyen, T. Pham, N. Ho, "Lightspeed Geometric Dataset Distance
via Sliced Optimal Transport", ICML 2025):

    psi_1 <theta, x> + sum_i psi_{i+1} E_{z ~ q_y}[<theta, z>^{lambda_i}] / lambda_i!

with theta and psi uniform on spheres and lambda_i drawn from a zero-truncated Poisson law of rate i. ``project`` below
computes these numbers, and PST solves the 1D problems (``s_otdd``). The reference is the optimal transport dataset
distance (OTDD, Alvarez-Melis and Fusi, 2020), with exact optimal transport between the classes and between the datasets.

Vertical sliced Wasserstein (``st.vertical_sliced_wasserstein``) is shown too. It compares the two collections of classes.

1. Random pairs of subsets of the digits: s-OTDD against OTDD.
2. The same images with more and more wrong labels: a distance that ignores the labels sees nothing.

Usage: python dataset_distance.py [--quick]      (needs matplotlib, pot, scipy, scikit-learn)
"""

import argparse
import json
import sys
import time
from math import factorial
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ot
from scipy.stats import spearmanr
from sklearn.datasets import load_digits

import sliced_transport as st


def draw_slices(L, d, rng, k=5):
    """Directions theta (L, d), weights psi (L, k + 1) and orders lambda (L, k) of the moments."""
    theta = st.SphereIID().sample(L, d, rng=rng, like=np.zeros(1))
    psi = st.SphereIID().sample(L, k + 1, rng=rng, like=np.zeros(1))
    orders = rng.poisson(np.arange(1, k + 1), size=(L, k))
    while (orders == 0).any():
        orders = np.where(orders == 0, rng.poisson(np.arange(1, k + 1), size=(L, k)), orders)
    return theta, psi, orders


def project(X, labels, theta, psi, orders):
    """Coordinates (L, n) of the pairs (feature, label): one number per pair and projection."""
    u = theta @ X.T
    names, index, counts = np.unique(labels, return_inverse=True, return_counts=True)
    share = np.eye(len(names))[index] / counts
    moments, power = np.zeros((orders.max() + 1, len(u), len(names))), np.ones_like(u)
    for j in range(1, len(moments)):
        power = power * u
        moments[j] = power @ share / factorial(j)
    rows = np.arange(len(u))
    label_part = sum(psi[:, i + 1, None] * moments[order, rows] for i, order in enumerate(orders.T))
    return psi[:, :1] * u + label_part[:, index]


def s_otdd(X, x_labels, Y, y_labels, *, L=2000, seed=0, p=2):
    """Sliced optimal transport dataset distance."""
    slices = draw_slices(L, X.shape[1], np.random.default_rng(seed))
    u, v = project(X, x_labels, *slices), project(Y, y_labels, *slices)
    return float(st.sliced_cost_from_projections(u, v, cost=p)) ** (1 / p)


def otdd(X, x_labels, Y, y_labels):
    """Reference: W_2 with the cost |x - y|^2 + W_2^2(class of x, class of y)."""
    M = ot.dist(X, Y)
    labels = np.zeros_like(M)
    for c in np.unique(x_labels):
        for e in np.unique(y_labels):
            block = np.ix_(x_labels == c, y_labels == e)
            labels[block] = ot.emd2([], [], M[block])
    return float(np.sqrt(ot.emd2([], [], M + labels, numItermax=10**6)))


def classes(X, labels):
    """List of the images of each class, and the share of each class."""
    names, counts = np.unique(labels, return_counts=True)
    return [X[labels == c] for c in names], counts / len(labels)


def vsw(X, x_labels, Y, y_labels, *, L=2000, seed=0):
    """Vertical sliced Wasserstein between the two collections of classes, each class with its share of the images."""
    (Xs, a), (Ys, b) = classes(X, x_labels), classes(Y, y_labels)
    bandwidth = float(np.median(ot.dist(X[:200], Y[:200], metric="euclidean")))
    return float(st.vertical_sliced_wasserstein(Xs, Ys, weights_x=a, weights_y=b, bandwidth=bandwidth, n_projections=L, rng=seed))


def subset(X, y, rows, rng):
    """At most 400 images of 2 to 10 random classes, taken among ``rows``, with their labels."""
    classes = rng.choice(10, rng.integers(2, 11), replace=False)
    rows = rows[np.isin(y[rows], classes)][: rng.integers(150, 401)]
    return X[rows], y[rows]


def compare_with_otdd(X, y, pairs, L, rng):
    """One row (OTDD, s-OTDD, SW of the images, VSW, seconds of s-OTDD, OTDD and VSW) per random pair of subsets."""
    table = []
    for _ in range(pairs):
        first, second = np.array_split(rng.permutation(len(X)), 2)
        A, a = subset(X, y, first, rng)
        B, b = subset(X, y, second, rng)
        t0 = time.perf_counter()
        ours = s_otdd(A, a, B, b, L=L)
        t1 = time.perf_counter()
        exact = otdd(A, a, B, b)
        t2 = time.perf_counter()
        vertical = vsw(A, a, B, b, L=L)
        t3 = time.perf_counter()
        images_only = float(st.sliced_wasserstein(A, B, n_projections=L, rng=0))
        table.append((exact, ours, images_only, vertical, t1 - t0, t2 - t1, t3 - t2))
    return np.array(table)


def shuffle_labels(X, y, shares, seeds, L):
    """OTDD, s-OTDD, SW and VSW (4, seeds, shares) when a share of the labels of the second dataset is shuffled."""
    values = np.zeros((4, seeds, len(shares)))
    for s in range(seeds):
        order = np.random.default_rng(100 + s).permutation(len(X))
        A, B = order[:400], order[400:800]
        for k, share in enumerate(shares):
            wrong = y[B].copy()
            chosen = np.random.default_rng(s).permutation(400)[: int(share * 400)]
            wrong[chosen] = np.random.default_rng(200 + s).permutation(wrong[chosen])
            values[0, s, k] = otdd(X[A], y[A], X[B], wrong)
            values[1, s, k] = s_otdd(X[A], y[A], X[B], wrong, L=L, seed=s)
            values[2, s, k] = float(st.sliced_wasserstein(X[A], X[B], n_projections=L, rng=s))
            values[3, s, k] = vsw(X[A], y[A], X[B], wrong, L=L, seed=s)
    return values


def compare_times(X, y, sizes, L, rng):
    """Seconds (sizes, 2) of s-OTDD and OTDD between two datasets of n images: digits drawn again, with some noise."""
    def draw(n):
        rows = rng.integers(0, len(X), n)
        return np.clip(X[rows] + 0.05 * rng.normal(size=(n, X.shape[1])), 0, 1), y[rows]

    seconds = []
    for n in sizes:
        (A, a), (B, b) = draw(n), draw(n)
        t0 = time.perf_counter()
        s_otdd(A, a, B, b, L=L)
        t1 = time.perf_counter()
        otdd(A, a, B, b)
        seconds.append((t1 - t0, time.perf_counter() - t1))
    return np.array(seconds)


def plot(table, correlation, shares, ratio, sizes, seconds, path):
    """s-OTDD against OTDD, growth of the four distances with the share of shuffled labels, and the times."""
    plt.rcParams.update({"font.size": 13, "legend.fontsize": 12})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
    axes[0].scatter(table[:, 0], table[:, 1], s=22, color="#1F7FC4", alpha=0.8, lw=0)
    axes[0].set(xlabel="OTDD (exact)", ylabel="s-OTDD",
                title=f"Labeled subsets (rank correlation {correlation:.2f})")
    for name, color, r in zip(("OTDD (exact)", "s-OTDD", "SW, without the labels", "VSW"),
                              ("#2F4358", "#1F7FC4", "#D98324", "#4C9F70"), ratio, strict=True):
        axes[1].plot(100 * shares, r.mean(0), "o-", color=color, label=name, ms=4)
        axes[1].fill_between(100 * shares, r.min(0), r.max(0), color=color, alpha=0.15, lw=0)
    axes[1].set(xlabel="shuffled labels (%)", ylabel="distance / distance with true labels", title="Wrong labels")
    axes[1].legend(frameon=False)
    for name, color, t in (("OTDD (exact)", "#2F4358", seconds[:, 1]), ("s-OTDD", "#1F7FC4", seconds[:, 0])):
        axes[2].plot(sizes, t, "o-", color=color, label=name, lw=2, ms=5)
    axes[2].set(xlabel="images per dataset", ylabel="seconds", title="Time")
    axes[2].legend(frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    """Both experiments; writes the figure and the numbers."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="fewer pairs and projections")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    out = Path(args.out) if args.out else HERE / "outputs" / ("quick" if args.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    pairs, L, seeds = (10, 300, 2) if args.quick else (80, 2000, 10)

    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    table = compare_with_otdd(X, y, pairs, L, np.random.default_rng(0))
    shares = np.linspace(0, 1, 6)
    values = shuffle_labels(X, y, shares, seeds, L)
    ratio = values / values[:, :, :1]

    sizes = (400, 800) if args.quick else (400, 1000, 2000, 3000, 4000)
    seconds = compare_times(X, y, sizes, L, np.random.default_rng(1))
    result = {"spearman with OTDD": {"s-OTDD": spearmanr(table[:, 0], table[:, 1]).statistic,
                                     "SW of the images": spearmanr(table[:, 0], table[:, 2]).statistic,
                                     "VSW": spearmanr(table[:, 0], table[:, 3]).statistic},
              "median seconds": {"s-OTDD": float(np.median(table[:, 4])), "OTDD": float(np.median(table[:, 5])),
                                 "VSW": float(np.median(table[:, 6]))},
              "growth with all labels shuffled": dict(zip(("OTDD", "s-OTDD", "SW", "VSW"), ratio[:, :, -1].mean(1).tolist())),
              "seconds for n images per dataset": {str(n): {"s-OTDD": t[0], "OTDD": t[1]}
                                                   for n, t in zip(sizes, seconds.tolist(), strict=True)}}
    plot(table, result["spearman with OTDD"]["s-OTDD"], shares, ratio, sizes, seconds,
         out / "dataset_distance.png")
    (out / "dataset_distance.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main()
