# SPDX-License-Identifier: MIT
"""Optimized projections in high dimension: how close can a sliced lower bound get to W_2^2?

Optimal Sliced Wasserstein (OSW) optimizes the slicing measure instead of drawing random directions. This script
compares it with random projections, max-SW, max-K-SW and nonlinear versions, as shares of the exact cost.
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
import torch

import sliced_transport as st
from sliced_transport.nonlinear import nonlinear_osw, observable_wasserstein


def clouds(name, n, d, seed):
    """Two clouds in R^d that differ in at most three coordinates, in a random rotation.

    For "same mean and covariance" the second cloud is mapped to have exactly the sample moments of the first one.
    """
    rng = np.random.default_rng(seed)
    X, Y = 0.3 * rng.standard_normal((n, d)), 0.3 * rng.standard_normal((n, d))
    if name == "shift and scale":
        X[:, :3] *= 3
        Y[:, :3] = Y[:, :3] * [1, 6, 3] + [2, 0, 0]
    elif name == "same mean and covariance":
        X[:, :2] += 2 * rng.choice([-1, 1], (n, 2))
        Y[:, :2] = np.sqrt(4 + 0.3**2) * rng.standard_normal((n, 2))
        whiten = np.linalg.inv(np.linalg.cholesky(np.cov(Y.T, bias=True)))
        Y = (Y - Y.mean(0)) @ whiten.T @ np.linalg.cholesky(np.cov(X.T, bias=True)).T + X.mean(0)
    else:
        for Z, r in ((X, 1.0), (Y, 3.0)):
            t = rng.uniform(0, 2 * np.pi, n)
            Z[:, 0] += r * np.cos(t)
            Z[:, 1] += r * np.sin(t)
    R = np.linalg.qr(rng.standard_normal((d, d)))[0]
    return X @ R, Y @ R, R


PAIRS = {"shift and scale": 3, "two circles": 2, "same mean and covariance": 2}


def gaussian_bound(X, Y):
    """Gelbrich's lower bound of W_2^2 from the means and covariances; exact between Gaussian distributions."""
    A, B = (np.cov(Z.T, bias=True) for Z in (X, Y))
    cross = np.linalg.svd(np.linalg.cholesky(A).T @ np.linalg.cholesky(B), compute_uv=False).sum()
    return max(float(np.sum((X.mean(0) - Y.mean(0)) ** 2) + np.trace(A) + np.trace(B) - 2 * cross), 0.0)


def lower_bounds(X, Y, steps, seed):
    """Every value is a lower bound of W_2^2. The ready-made functions return distances, hence the squares."""
    d = X.shape[1]
    tX, tY = torch.as_tensor(X), torch.as_tensor(Y)
    sw = st.sliced_cost(X, Y, n_projections=2000, rng=seed)
    return {
        f"OSW, L = {d}": st.optimal_sliced_wasserstein(X, Y) ** 2,
        f"OSW, L = {d}, random start": st.optimal_sliced_wasserstein(X, Y, init="random", rng=seed) ** 2,
        f"OSW, L = {3 * d}": st.optimal_sliced_wasserstein(X, Y, n_projections=3 * d, rng=seed) ** 2,
        "max-3-SW (sum)": 3 * st.max_k_sliced_wasserstein(X, Y, k=3) ** 2,
        "max-SW": st.max_sliced_wasserstein(X, Y) ** 2,
        "observable Wasserstein": observable_wasserstein(tX, tY, max_iter=steps, rng=seed).value,
        "nonlinear OSW (dist)": nonlinear_osw(tX, tY, model="dist", max_iter=steps, rng=seed).value,
        "nonlinear OSW (net)": nonlinear_osw(tX, tY, model="net", max_iter=steps, rng=seed).value,
        "Gaussian bound": gaussian_bound(X, Y),
        "d x SW, random": d * sw,
        "max of 2000 random": st.sliced_cost(X, Y, n_projections=2000, rng=seed, reduce="max"),
        "SW, random": sw}


def exact_cost(X, Y):
    """W_2^2 between the two clouds."""
    return float(ot.emd2([], [], ot.dist(X, Y), numItermax=1_000_000))


def signal_share(X, Y, R, k):
    """Share of the best direction that lies in the k coordinates where the clouds differ."""
    best = st.optimize_slices(X, Y, constraint="sphere").theta[0]
    return float(np.sum((R @ best)[:k] ** 2))


def by_dimension(dims, n, repetitions):
    """Shares of the exact cost reached by three sliced lower bounds, for growing dimension."""
    out = {}
    for name in ("shift and scale", "two circles"):
        out[name] = {}
        for d in dims:
            shares = {"OSW": [], "max-SW": [], "d x SW, random": []}
            for seed in range(repetitions):
                X, Y, _ = clouds(name, n, d, seed)
                exact = exact_cost(X, Y)
                shares["OSW"].append(float(st.optimal_sliced_wasserstein(X, Y) ** 2) / exact)
                shares["max-SW"].append(float(st.max_sliced_wasserstein(X, Y) ** 2) / exact)
                shares["d x SW, random"].append(d * float(st.sliced_cost(X, Y, n_projections=2000, rng=seed)) / exact)
            out[name][str(d)] = {method: float(np.mean(values)) for method, values in shares.items()}
    return out


def run(quick, seed, out):
    """The pairs of clouds and the figure; returns the numbers."""
    n, d, steps = (150, 10, 100) if quick else (1000, 30, 500)
    results = {"n": n, "d": d}
    for name, k in PAIRS.items():
        X, Y, R = clouds(name, n, d, seed)
        exact = exact_cost(X, Y)
        results[name] = {"exact_W2_squared": exact,
                         "share_of_exact": {m: float(v) / exact for m, v in lower_bounds(X, Y, steps, seed).items()},
                         "exact_cost_in_the_differing_coordinates_over_exact":
                             exact_cost((X @ R.T)[:, :k], (Y @ R.T)[:, :k]) / exact,
                         "max_projection_mass_in_the_signal_subspace": signal_share(X, Y, R, k)}
    plot(results, d, out / "lower_bounds.png")
    results["by_dimension"] = by_dimension((3, 6), 100, 1) if quick else by_dimension((3, 5, 10, 20, 50, 100), 1000, 3)
    plot_dimensions(results["by_dimension"], out / "dimension.png")
    return results


def plot_dimensions(results, path):
    """The shares against the dimension, one panel per pair of clouds."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    styles = {"OSW": ("#009E73", "^", "OSW, d projections"), "max-SW": ("#0072B2", "o", "Max-SW, 1 projection"),
              "d x SW, random": ("0.35", "s", r"$d \times$ SW, random projections")}
    for ax, (name, rows) in zip(axes, results.items()):
        for method, (color, marker, label) in styles.items():
            ax.plot([int(d) for d in rows], [row[method] for row in rows.values()], color=color, marker=marker, lw=2.5, ms=7,
                    label=label)
        ax.set(xscale="log", title=name, xlabel="dimension $d$", ylim=(0, 1.05))
        ax.set_xticks([int(d) for d in rows], list(rows))
        ax.minorticks_off()
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(r"lower bound / exact $W_2^2$")
    axes[1].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot(results, d, path):
    """Bars of the lower bounds, as shares of the exact cost."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    colors = ["#0072B2"] * 3 + ["#8FBFDC"] * 2 + ["#E6A57E"] * 3 + ["#009E73"] + ["0.6"] * 3
    for ax, name in zip(axes, PAIRS):
        share = results[name]["share_of_exact"]
        bars = ax.barh(range(len(share)), list(share.values()), color=colors)
        ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=2)
        ax.set_yticks(range(len(share)), [m.replace("d x SW", r"$d \times$ SW") for m in share])
        ax.axvline(1, color="0.3", lw=0.8, ls=":")
        ax.set(title=f"{name} ($d = {d}$)", xlim=(0, 1.1), xlabel=r"value / exact $W_2^2$ of the samples")
    axes[0].invert_yaxis()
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
