# SPDX-License-Identifier: MIT
"""Quantile estimators for sliced distances: a few gross outliers, small samples, and a robust fit.

A sliced distance compares quantile functions, one pair per projection. ``quantile=`` replaces the empirical ones by another
estimate. The data come from Gaussians, where the distance between the two distributions is known on every projection, so the
errors are exact. The last part uses the distance as a loss to align a template with contaminated points.

Usage: python robust_quantiles.py [--quick]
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
from sklearn.datasets import make_moons

import sliced_transport as st

BLUE, RED = "#0072B2", "#D55E00"
RULES = {"default": None, "TrimmedQuantile(0.05)": st.TrimmedQuantile(0.05),
         "TrimmedQuantile(0.1)": st.TrimmedQuantile(0.1),
         "LinearQuantile()": st.LinearQuantile(), "SplineQuantile()": st.SplineQuantile(),
         "KernelQuantile(0.05)": st.KernelQuantile(0.05), "KernelQuantile(0.2)": st.KernelQuantile(0.2)}
STYLES = {"default": ("#2F4358", "-", "o"), "TrimmedQuantile(0.05)": ("#E69F00", "--", "s"),
          "TrimmedQuantile(0.1)": ("#009E73", "-", "D"), "LinearQuantile()": ("0.55", ":", "^"),
          "KernelQuantile(0.05)": ("#56B4E9", "--", "v"), "KernelQuantile(0.2)": ("#CC79A7", "-", "P")}
PAIRS = {"equal": (0.0, 1.0), "shift": (1.0, 1.0), "spread": (0.0, 1.5)}
DIM = 5


def slices(n_projections, seed=0):
    """Random directions, shared by all the repeats."""
    return st.SphereIID().sample(n_projections, DIM, rng=np.random.default_rng(seed), like=np.zeros(1))


def true_distance(shift, scale, theta):
    """Sliced W2 between N(0, I) and N(shift e_0, scale^2 I) on the projections theta (closed form)."""
    return float(np.sqrt(np.mean((shift * theta[:, 0]) ** 2) + (scale - 1) ** 2))


def draw(pair, n, repeats, outliers, rng):
    """Clouds X and Y (repeats, n, DIM). A share of the rows of Y is replaced by points around (10, ..., 10)."""
    shift, scale = PAIRS[pair]
    X, Y = rng.standard_normal((2, repeats, n, DIM))
    Y = scale * Y
    Y[..., 0] += shift
    k = round(outliers * n)
    Y[:, :k] = 10 + rng.standard_normal((repeats, k, DIM))
    return X, Y


def errors(pair, n, repeats, outliers, theta, seed):
    """Error of every rule over the repeats: root mean square, its standard error, and mean (bias)."""
    X, Y = draw(pair, n, repeats, outliers, np.random.default_rng(seed))
    truth, table = true_distance(*PAIRS[pair], theta), {}
    for name, rule in RULES.items():
        e = np.asarray(st.sliced_wasserstein(X, Y, theta=theta, quantile=rule)) - truth
        rmse = np.sqrt(np.mean(e ** 2))
        table[name] = {"rmse": float(rmse), "rmse_se": float(np.std(e ** 2, ddof=1) / np.sqrt(repeats) / (2 * rmse)),
                       "bias": float(e.mean())}
    return {"truth": truth, "rules": table}


LOSSES = {"SW2": {"p": 2}, "SW1": {"p": 1}, "trimmed SW2": {"p": 2, "quantile": st.TrimmedQuantile(0.1)}}
ANGLE, SCALES, SHIFT = 0.6, (1.3, 0.8), (0.5, 0.5)


def true_map(X):
    """The linear map that the fit has to find."""
    c, s = np.cos(ANGLE), np.sin(ANGLE)
    return X * SCALES @ np.array([[c, s], [-s, c]]) + SHIFT


def template_and_data(outliers, rng, n_template=300, n_data=500):
    """Two moons, and other two moons after the true map; a share of these is replaced by a group far away."""
    X, Y = (make_moons(n, noise=0.05, random_state=int(rng.integers(2 ** 31)))[0] for n in (n_template, n_data))
    Y, k = true_map(Y), round(outliers * n_data)
    Y[:k] = [5.0, 4.0] + 0.3 * rng.standard_normal((k, 2))
    return X, Y


def minimize(move, parameters, Y, options, steps, seed, n_projections=30, lr=0.05):
    """Adam on the sum of the distances between the clouds move() and Y (repeats, n, 2); new projections at every step."""
    optimizer = torch.optim.Adam(parameters, lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for step in range(steps):
        optimizer.zero_grad()
        st.sliced_wasserstein(move(), Y, n_projections=n_projections, rng=seed + step, **options).sum().backward()
        optimizer.step()
        schedule.step()
    return move().detach().numpy().astype(float)


def fit_map(X, Y, options, steps, seed):
    """Move the templates X (repeats, n, 2) with one linear map and one shift per repeat."""
    X, Y = (torch.as_tensor(Z, dtype=torch.float32) for Z in (X, Y))
    A = torch.eye(2).repeat(len(X), 1, 1).requires_grad_()
    b = torch.zeros(len(X), 1, 2, requires_grad=True)
    return minimize(lambda: X @ A + b, [A, b], Y, options, steps, seed)


def fit_points(Y, options, steps, seed, n_points=300, start=0.05):
    """Move every point of the clouds freely, from a small group at the median of the data."""
    noise = np.random.default_rng(seed).standard_normal((len(Y), n_points, 2))
    X = torch.as_tensor(np.median(Y, axis=1, keepdims=True) + start * noise, dtype=torch.float32).requires_grad_()
    return minimize(lambda: X, [X], torch.as_tensor(Y, dtype=torch.float32), options, steps, seed)


def exact_w2(X, Y):
    """Exact W2 between two clouds (POT)."""
    return float(np.sqrt(ot.emd2([], [], ot.dist(X, Y), numItermax=1_000_000)))


def summary(values):
    """Mean and standard deviation over the repeats."""
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}


def pairs(share, repeats, seed):
    """One template and one data cloud per repeat."""
    drawn = [template_and_data(share, np.random.default_rng([seed, 3, r])) for r in range(repeats)]
    return tuple(np.stack(Z) for Z in zip(*drawn))


def map_errors(shares, repeats, steps, seed):
    """Distance between the moved template and its true position (RMSE over the points)."""
    table, example = {}, None
    for share in shares:
        X, Y = pairs(share, repeats, seed)
        moved = {name: fit_map(X, Y, options, steps, seed) for name, options in LOSSES.items()}
        table[str(share)] = {name: summary(np.sqrt(np.mean(np.sum((Z - true_map(X)) ** 2, -1), -1)))
                             for name, Z in moved.items()}
        if share == 0.05:
            example = Y[0], {name: Z[0] for name, Z in moved.items()}
    return table, example


def point_errors(share, repeats, steps, seed):
    """Exact W2 between clouds of free points and new clean points, for several numbers of steps."""
    X, Y = pairs(share, repeats, seed)
    clean = true_map(X)
    return {str(k): {name: summary([exact_w2(A, B) for A, B in zip(fit_points(Y, LOSSES[name], k, seed), clean)])
                     for name in ("SW2", "trimmed SW2")} for k in steps}


def error_panel(ax, tables, xs, rules):
    """RMSE against xs, with a band of two standard errors."""
    for name in rules:
        color, line, marker = STYLES[name]
        y = np.array([t["rules"][name]["rmse"] for t in tables])
        se = np.array([t["rules"][name]["rmse_se"] for t in tables])
        ax.plot(xs, y, line, marker=marker, ms=5, color=color, label=name.replace("()", ""))
        ax.fill_between(xs, y - 2 * se, y + 2 * se, color=color, alpha=0.2, lw=0)


def plot_main(outliers, example, path):
    """Error against the share of outliers, and two templates aligned with contaminated points."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), width_ratios=(1.15, 1, 1))
    shares = [float(s) for s in outliers["shift"]]
    error_panel(axes[0], list(outliers["shift"].values()), [100 * s for s in shares],
                ("default", "KernelQuantile(0.2)", "TrimmedQuantile(0.05)", "TrimmedQuantile(0.1)"))
    axes[0].set_xlabel("outliers in one cloud (%)", fontsize=13)
    axes[0].set_ylabel("error of $SW_2$ (RMSE)", fontsize=13)
    axes[0].set_title("Distance with outliers", fontsize=15)
    axes[0].legend(fontsize=10.5)
    target, clouds = example
    for ax, name, title in ((axes[1], "SW2", "Fit with the default loss"),
                            (axes[2], "trimmed SW2", "Fit with TrimmedQuantile(0.1)")):
        ax.scatter(*target.T, s=14, color=RED, alpha=0.45, lw=0, label="data, 5% outliers")
        ax.scatter(*clouds[name].T, s=14, color=BLUE, lw=0, label="moved template")
        ax.set_title(title, fontsize=15)
        ax.set(xticks=[], yticks=[], xlim=(-1.7, 6.1), ylim=(-1.4, 5.2))
    axes[1].legend(fontsize=12, loc="upper left", markerscale=2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_small(samples, path):
    """Error against the number of points, for equal and for different distributions."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    titles = {"equal": "Same distribution (true $SW_2 = 0$)", "spread": "Different spread (true $SW_2 = 0.5$)"}
    for ax, (pair, title) in zip(axes, titles.items()):
        error_panel(ax, list(samples[pair].values()), [int(n) for n in samples[pair]],
                    ("default", "LinearQuantile()", "KernelQuantile(0.05)", "KernelQuantile(0.2)"))
        ax.set(xscale="log", yscale="log")
        ax.set_xticks([10, 100, 1000], ["10", "100", "1000"])
        ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5], ["0.02", "0.05", "0.1", "0.2", "0.5"])
        ax.minorticks_off()
        ax.set_xlabel("points per cloud", fontsize=13)
        ax.set_title(title, fontsize=14)
    axes[0].set_ylabel("error of $SW_2$ (RMSE)", fontsize=13)
    axes[0].legend(fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(quick, seed, out):
    """All the tables and the figures; returns the numbers."""
    theta = slices(50)
    repeats, small = (20, [20, 100]) if quick else (100, [10, 20, 50, 100, 200, 1000])
    shares = [0.0, 0.05] if quick else [0.0, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1]
    fits = {"shares": [0.05] if quick else [0.0, 0.02, 0.05, 0.08], "repeats": 2 if quick else 8, "steps": 100}
    free = {"share": 0.05, "repeats": 2 if quick else 4, "steps": [50] if quick else [100, 400]}
    outliers = {pair: {str(s): errors(pair, 200, repeats, s, theta, [seed, 1, i]) for i, s in enumerate(shares)}
                for pair in ("shift", "spread")}
    samples = {pair: {str(n): errors(pair, n, repeats, 0.0, theta, [seed, 2, n]) for n in small}
               for pair in ("equal", "spread")}
    table, example = map_errors(**fits, seed=seed)
    plot_main(outliers, example, out / "robust_quantiles.png")
    plot_small(samples, out / "small_samples.png")
    return {"settings": {"dim": DIM, "n_projections": len(theta), "repeats": repeats, "n_outlier_part": 200,
                         "seed": seed, "map": fits, "free_points": free},
            "outliers": outliers, "small_samples": samples, "map": table,
            "free_points": point_errors(**free, seed=seed)}


def print_errors(title, tables):
    """One row per rule: root mean square error (bias)."""
    print(f"\n{title}\n" + "".ljust(24) + "".join(k.ljust(17) for k in tables))
    for name in RULES:
        cells = (t["rules"][name] for t in tables.values())
        print(name.ljust(24) + "".join(f"{c['rmse']:.3f} ({c['bias']:+.3f})".ljust(17) for c in cells))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="small smoke test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: outputs, or outputs/quick)")
    args = ap.parse_args(argv)
    out = args.out or HERE / "outputs" / ("quick" if args.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    results = run(args.quick, args.seed, out)
    results["seconds"] = round(time.perf_counter() - start, 1)
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    for pair, tables in results["outliers"].items():
        print_errors(f"{pair}: RMSE (bias) against the share of outliers", tables)
    for pair, tables in results["small_samples"].items():
        print_errors(f"{pair}: RMSE (bias) against the number of points", tables)
    for key, title in (("map", "fitted map: RMSE of the moved points, against the share of outliers"),
                       ("free_points", "free points: exact W2 to clean points, against the number of steps")):
        print(f"\n{title}")
        for column, row in results[key].items():
            print(column.ljust(6) + "  ".join(f"{k}: {v['mean']:.3f} +- {v['std']:.3f}" for k, v in row.items()))
    print(f"\n{results['seconds']} s, written to {out}")
    return results


if __name__ == "__main__":
    main()
