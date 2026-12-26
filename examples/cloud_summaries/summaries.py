# SPDX-License-Identifier: MIT
"""Compare patients from small summaries of their cells, and combine the summaries of several hospitals.

Every synthetic patient is a cloud of cells with five measurements. Part 1 replaces each cloud by a sketch of a few
weighted points per projection and searches the most similar patient, with bounds that exclude most of the others.
Part 2 keeps the cells in three hospitals, which only send averages, and compares the pooled cells with a reference.

Usage: python summaries.py [--quick]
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

import sliced_transport as st

BLUE, RED, GREEN = "#0072B2", "#D55E00", "#009E73"
D = 5


def make_patients(n_patients, n_cells, seed=0):
    """Clouds (n_i, 5): the same four kinds of cells in different proportions and places, the last kind rare and far."""
    rng = np.random.default_rng(seed)
    centers = np.concatenate([rng.normal(scale=2.5, size=(3, D)), np.full((1, D), 6.0)])
    clouds = []
    for _ in range(n_patients):
        n = int(rng.integers(n_cells // 2, n_cells))
        share = np.append(rng.dirichlet([4, 4, 4]), rng.uniform(0, 0.06))
        kind = rng.choice(4, n, p=share / share.sum())
        clouds.append((centers + rng.normal(scale=0.35, size=(4, D)))[kind] + rng.normal(size=(n, D)))
    return clouds


def nearest(distances):
    return np.where(np.eye(len(distances), dtype=bool), np.inf, distances).argmin(1)


def compare_sketches(clouds, sizes, n_projections=50):
    """Error, storage and nearest patients of sketches with the same projections, against all the cells."""
    N, pairs = len(clouds), np.triu_indices(len(clouds), 1)
    theta = st.SphereIID().sample(n_projections, D, rng=0, like=clouds[0])
    start = time.perf_counter()
    exact = st.pairwise_sliced_wasserstein(clouds, theta=theta)
    rows = [{"n_atoms": None, "numbers": int(sum(map(len, clouds)) / N * D), "seconds": time.perf_counter() - start}]
    for n_atoms in sizes:
        start = time.perf_counter()
        sketches = [st.sliced_sketch(X, n_atoms=n_atoms, theta=theta) for X in clouds]
        build = time.perf_counter() - start
        value, low, high = np.zeros((3, N, N))
        for i, j in zip(*pairs):
            value[i, j], low[i, j], high[i, j] = st.sketch_sliced_wasserstein(sketches[i], sketches[j], return_bounds=True)
        value, low, high = (M + M.T for M in (value, low, high))
        best = nearest(value)
        limit = np.where(np.eye(N, dtype=bool), np.inf, high).min(1, keepdims=True)
        excluded = (low > limit).sum(1) / (N - 1)
        levels = st.pairwise_sliced_wasserstein(clouds, theta=theta,
                                                quantile=st.GridQuantile(2 * n_atoms))
        rows.append({"n_atoms": n_atoms, "numbers": 2 * n_atoms * n_projections, "build_seconds": build,
                     "error": float(np.abs(value - exact)[pairs].max()),
                     "error_quantiles": float(np.abs(levels - exact)[pairs].max()),
                     "width": float((high - low)[pairs].mean()),
                     "inside": float(((low <= exact + 1e-9) & (exact <= high + 1e-9))[pairs].mean()),
                     "same_nearest": float((best == nearest(exact)).mean()),
                     "excluded": float(excluded.mean())})
    return rows


def combine_hospitals(clouds, counts, repeats):
    """Relative error of the distance from combined distribution functions, for several numbers of projections."""
    sites, reference = clouds[:3], clouds[3]
    exact = float(st.sliced_wasserstein(np.concatenate(sites), reference, n_projections=5000, rng=0))
    errors = []
    for n_projections in counts:
        values = []
        for seed in range(repeats):
            target = st.CDFStream(D, radius=20.0, n_projections=n_projections, rng=seed).update(reference)
            parts = [target.twin().update(X) for X in sites]
            pooled = target.twin()
            for part in parts:
                pooled.merge(part)
            values.append(float(st.cdf_sliced_wasserstein(pooled, target)))
        errors.append(float(np.sqrt(np.mean((np.array(values) / exact - 1) ** 2))))
    return {"exact": exact, "n_projections": list(counts), "relative_error": errors}


def plot(sketches, hospitals, path):
    rows = sketches[1:]
    sizes = [r["n_atoms"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1), layout="constrained")
    axes[0].loglog(sizes, [r["error_quantiles"] for r in rows], "s--", color=RED, label="equal levels, same storage")
    axes[0].loglog(sizes, [r["error"] for r in rows], "o-", color=BLUE, label="sketch")
    axes[0].set(xlabel="points per projection", ylabel="largest error of a distance")
    axes[0].set_yticks([0.1, 0.2, 0.5, 1], ["0.1", "0.2", "0.5", "1"])
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].plot(sizes, [100 * r["same_nearest"] for r in rows], "o-", color=BLUE, label="nearest patient is correct")
    axes[1].plot(sizes, [100 * r["excluded"] for r in rows], "^--", color=GREEN, label="patients excluded by the bounds")
    axes[1].set(xscale="log", xlabel="points per projection", ylabel="share (%)", ylim=(-4, 134), yticks=range(0, 101, 25))
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    axes[2].loglog(hospitals["n_projections"], [100 * e for e in hospitals["relative_error"]], "o-", color=BLUE)
    axes[2].set(xlabel="projections", ylabel="error of the pooled distance (%)")
    axes[2].set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    axes[2].minorticks_off()
    for ax in axes[:2]:
        ax.set_xticks(sizes, [str(s) for s in sizes])
        ax.minorticks_off()
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=Path, help="folder of the results")
    args = parser.parse_args(argv)
    args.out = args.out or (HERE / "outputs" / "quick" if args.quick else HERE / "outputs")
    args.out.mkdir(parents=True, exist_ok=True)
    clouds = make_patients(8 if args.quick else 30, 600 if args.quick else 2000)
    sketches = compare_sketches(clouds, (4, 16) if args.quick else (2, 4, 8, 16))
    counts = (500, 5000) if args.quick else (300, 1000, 3000, 10_000, 30_000)
    hospitals = combine_hospitals(clouds, counts, 3 if args.quick else 20)
    plot(sketches, hospitals, args.out / "summaries.png")
    results = {"sketches": sketches, "hospitals": hospitals}
    (args.out / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results, indent=1))
    return results


if __name__ == "__main__":
    main()
