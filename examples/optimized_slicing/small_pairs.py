# SPDX-License-Identifier: MIT
"""Four small pairs that explain OSW: which projections it uses, and when max-SW and orthogonal projections are not enough.

The pairs are those of K. Nguyen, "Optimal Sliced Wasserstein via Slicing Measures" (arXiv:2612.38371).

    python small_pairs.py            # a few seconds, writes outputs/small_pairs.png and .json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import sliced_transport as st

BLUE, ORANGE, LIGHT, SLATE = "#0072B2", "#D55E00", "#8FBFDC", "#3d4a5c"


def rotation(degrees):
    c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    return np.array([[c, -s], [s, c]])


def gaussian_pair(n=1000, seed=0):
    """A round Gaussian and a stretched one, turned by 25 degrees."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 2)), rng.normal(size=(n, 2)) * [2.2, 0.6] @ rotation(25).T


def triangle_pair():
    """The corners of a triangle and their opposites."""
    angles = np.deg2rad([90, 210, 330])
    X = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    return X, -X


def crossing_pair():
    """Two points moved along two segments that cross."""
    return np.array([[-3.0, -1.0], [-9.0, 3.0]]), np.array([[9.0, 3.0], [3.0, -1.0]])


def circle_pair(n=1000):
    """A circle, and the same circle with 10% of its points moved to the center."""
    angles = 2 * np.pi * np.arange(n) / n
    Y = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    X = Y.copy()
    X[::10] = 0
    return X, Y


PAIRS = {"Gaussian": gaussian_pair, "Triangle": triangle_pair, "Crossing": crossing_pair,
         "Circle and center": circle_pair}


def osw(X, Y, n_projections=12, n_starts=5):
    """OSW from the best of a few random starts: every value is a lower bound, so the largest is kept."""
    runs = [st.optimize_slices(X, Y, n_projections=n_projections, rng=seed) for seed in range(n_starts)]
    return max(runs, key=lambda run: run.value)


def bounds(X, Y):
    """The lower bounds of W2 squared, and W2 squared itself."""
    cost = ((X[:, None] - Y[None]) ** 2).sum(-1)
    pairs = linear_sum_assignment(cost)
    return {
        "2 x SW": 2 * st.sliced_wasserstein(X, Y, n_projections=2000, rng=0) ** 2,
        "max-SW": st.max_sliced_wasserstein(X, Y) ** 2,
        "orthogonal projections": st.optimal_sliced_wasserstein(X, Y, orthonormal=True) ** 2,
        "OSW": osw(X, Y).value,
        "best radius": st.solve_line(np.linalg.norm(X, axis=1), np.linalg.norm(Y, axis=1)).cost,
        "W2 squared": cost[pairs].mean(),
    }


def osw_projections(X, Y):
    """Angles in degrees and weights of the OSW projections."""
    theta = osw(X, Y).theta
    return np.degrees(np.arctan2(theta[:, 1], theta[:, 0])) % 180, (theta ** 2).sum(1)


def figure(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 14, "text.color": SLATE, "axes.edgecolor": SLATE, "axes.labelcolor": SLATE,
                         "xtick.color": SLATE, "ytick.color": SLATE})
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), height_ratios=[1.15, 1], layout="constrained")
    grid = np.linspace(0, 180, 361)
    theta = np.stack([np.cos(np.deg2rad(grid)), np.sin(np.deg2rad(grid))], axis=1)
    for (name, make), top, low in zip(PAIRS.items(), *axes):
        X, Y = make()
        small = len(X) < 10
        if small:
            i, j = linear_sum_assignment(((X[:, None] - Y[None]) ** 2).sum(-1))
            for x, y in zip(X[i], Y[j]):
                top.annotate("", y, x, arrowprops={"arrowstyle": "->", "color": LIGHT, "lw": 3})
        top.scatter(*Y.T, s=60 if small else 14, color=ORANGE, label="target", alpha=1 if small else 0.5)
        top.scatter(*X.T, s=60 if small else 5, color=BLUE, label="source", alpha=1 if small else 0.5)
        top.set(title=name, xticks=[], yticks=[])
        top.set_aspect("equal", adjustable="datalim")
        top.margins(0.12)
        top.spines[:].set_visible(False)
        cost = st.sliced_cost_details(X, Y, theta=theta).costs
        low.plot(grid, cost, color=BLUE, lw=3)
        angle, weight = osw_projections(X, Y)
        at = np.interp(angle, grid, cost)
        low.scatter(angle, at, s=140 * weight + 12, color=ORANGE, zorder=3, label="OSW projections")
        low.set(xlabel="direction (degrees)", xticks=[0, 45, 90, 135, 180], ylim=(0, 1.15 * cost.max()))
        low.spines[["top", "right"]].set_visible(False)
    axes[0, 1].legend(frameon=False, loc="center")
    axes[1, 0].set_ylabel("squared 1D distance")
    axes[1, 3].legend(frameon=False, loc="center")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="write to outputs/quick/")
    args = parser.parse_args(argv)
    out = HERE / "outputs" / ("quick" if args.quick else "")
    figure(out / "small_pairs.png")
    results = {name: {key: float(value) for key, value in bounds(*make()).items()} for name, make in PAIRS.items()}
    (out / "small_pairs.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
