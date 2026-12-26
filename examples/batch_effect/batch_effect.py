# SPDX-License-Identifier: MIT
"""Correct a batch effect in a table of measurements, then apply the same map to new rows.

The breast cancer table of scikit-learn is split into two batches and some held-out rows. The second batch and the
held-out rows go through a known distortion that mixes the columns. Every method learns a map from the distorted batch
to the clean one, without labels and without pairs, and moves the held-out rows. Their true values are known, so the
error is exact. The strength of the bend goes from 0 (a linear distortion) to 0.9.

Usage: python batch_effect.py [--quick]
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
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression

import sliced_transport as st

BLUE, RED = "#0072B2", "#D55E00"
FEATURES = {2: [0, 1], 4: [0, 1, 4, 6], 10: list(range(10))}
STYLES = {"no correction": ("0.5", ":"), "quantiles per feature": ("#CC79A7", "--"),
          "linear OT map": ("#009E73", "-."), "IDT": (BLUE, "-")}


def distortion(d, bend, rng):
    """A map that scales d rotated axes by 0.5 to 2, shrinks their positive half by 1 - bend, and shifts."""
    Q = np.linalg.qr(rng.standard_normal((d, d)))[0]
    scale, shift = np.exp(rng.uniform(-0.7, 0.7, d)), rng.standard_normal(d)

    def apply(X):
        U = X @ Q
        return (np.where(U > 0, (1 - bend) * U, U) * scale) @ Q.T + shift
    return apply


def make_batches(d, bend, seed, unequal=False):
    """Clean batch and labels, distorted batch, held-out rows (distorted and true) and their labels.

    With ``unequal``, the distorted batch keeps only a quarter of its benign rows.
    """
    X, y = load_breast_cancer(return_X_y=True)
    rng = np.random.default_rng(seed)
    order, n = rng.permutation(len(X)), len(X)
    clean, other, new = np.split(order, [2 * n // 5, 4 * n // 5])
    X = X[:, FEATURES[d]]
    X = (X - X[clean].mean(0)) / X[clean].std(0)
    distort = distortion(d, bend, rng)
    if unequal:
        other = other[(y[other] == 0) | (rng.random(len(other)) < 0.25)]
    return X[clean], y[clean], distort(X[other]), distort(X[new]), X[new], y[new]


def idt_map(batch, clean, new, n_steps=10, n_quantiles=20):
    """Iterative distribution transfer: the PST part."""
    return st.SliceMatchingMap(n_steps, n_quantiles=n_quantiles, rng=0).fit(batch, clean).transform(new)


def quantile_map(batch, clean, new, n_quantiles=20):
    """Match the quantiles of every feature on its own; same extrapolation as IDT."""
    levels = (np.arange(n_quantiles) + 0.5) / n_quantiles
    out = np.empty_like(new)
    for k, z in enumerate(new.T):
        x, y = np.quantile(batch[:, k], levels), np.quantile(clean[:, k], levels)
        inside = np.interp(z, x, y)
        out[:, k] = np.where(z < x[0], z - x[0] + y[0], np.where(z > x[-1], z - x[-1] + y[-1], inside))
    return out


def linear_map(batch, clean, new):
    """Optimal map between the Gaussians with the means and covariances of the two batches (POT)."""
    A, b = ot.gaussian.empirical_bures_wasserstein_mapping(batch, clean, reg=1e-6)
    return new @ A + b


METHODS = {"no correction": lambda batch, clean, new: new, "quantiles per feature": quantile_map,
           "linear OT map": linear_map, "IDT": idt_map}


def score(methods, seeds, d, bend, unequal=False):
    """Mean and standard deviation over the seeds of the error and accuracy on the held-out rows."""
    runs = {name: [] for name in (*methods, "true values")}
    for seed in seeds:
        clean, y, batch, new, truth, y_new = make_batches(d, bend, seed, unequal)
        classifier = LogisticRegression().fit(clean, y)
        moved = {name: f(batch, clean, new) for name, f in methods.items()} | {"true values": truth}
        for name, Z in moved.items():
            runs[name].append([np.sqrt(np.mean((Z - truth) ** 2)), classifier.score(Z, y_new)])
    runs = {name: np.array(r) for name, r in runs.items()}
    table = {name: {"error": r[:, 0].mean(), "error_std": r[:, 0].std(), "accuracy": r[:, 1].mean(),
                    "accuracy_std": r[:, 1].std()} for name, r in runs.items()}
    if "IDT" in methods:
        for name in ("quantiles per feature", "linear OT map"):
            table[name]["seeds_won_by_IDT"] = int(np.sum(runs["IDT"][:, 0] < runs[name][:, 0]))
    return table


def run(quick, seed, out):
    """All the tables and the figure; returns the numbers."""
    seeds = range(seed, seed + (3 if quick else 20))
    bends = [0.0, 0.8] if quick else [0.0, 0.3, 0.6, 0.8, 0.9]
    dims = [4] if quick else list(FEATURES)
    results = {"seeds": len(seeds), "bends": bends,
               "features": {str(d): {str(b): score(METHODS, seeds, d, b) for b in bends} for d in dims},
               "unequal_classes": {str(b): score(METHODS, seeds, 4, b, unequal=True) for b in (0.0, 0.8)}}
    settings = {f"{t} steps, {q} quantiles": lambda *z, t=t, q=q: idt_map(*z, t, q)
                for t in (5, 10, 20, 40) for q in (20, 256)}
    results["idt_settings"] = {str(b): score(settings, seeds, 4, b) for b in (0.0, 0.8)}
    plot(results["features"]["4"], bends, seed, out / "batch_effect.png")
    return results


def plot(table, bends, seed, path):
    """Two features before and after the correction; error against the bend."""
    clean, _, batch, new, _, _ = make_batches(4, 0.8, seed)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, Z, title in ((axes[0], new, "new rows, before"), (axes[1], idt_map(batch, clean, new), "new rows, after IDT")):
        ax.scatter(*clean[:, :2].T, s=9, color=RED, alpha=0.4, label="clean batch")
        ax.scatter(*Z[:, :2].T, s=9, color=BLUE, label="new rows")
        ax.set(title=title, xlabel="mean radius (scaled)", ylabel="mean texture (scaled)", xlim=(-4.5, 4.5),
               ylim=(-4.5, 4.5))
    axes[0].legend(loc="lower right")
    for name, (color, style) in STYLES.items():
        axes[2].plot(bends, [table[str(b)][name]["error"] for b in bends], style, marker="o", color=color, label=name)
    axes[2].set(title="error on the new rows", xlabel="bend of the distortion (0 = linear)", ylabel="RMSE", ylim=(0, None))
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def print_table(table):
    """One row per method, one column per bend: error / accuracy."""
    print("method".ljust(24) + "".join(f"bend {b}".ljust(16) for b in table))
    for name in next(iter(table.values())):
        print(name.ljust(24) + "".join(f"{t[name]['error']:.2f} / {t[name]['accuracy']:.3f}".ljust(16)
                                       for t in table.values()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="small smoke test")
    ap.add_argument("--seed", type=int, default=0, help="first seed")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: outputs, or outputs/quick)")
    cfg = ap.parse_args(argv)
    out = cfg.out or HERE / "outputs" / ("quick" if cfg.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    results = run(cfg.quick, cfg.seed, out)
    results["seconds"] = round(time.perf_counter() - start, 1)
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    for d, table in results["features"].items():
        print(f"\n{d} features: error / accuracy on the new rows")
        print_table(table)
    for key in ("unequal_classes", "idt_settings"):
        print(f"\n{key.replace('_', ' ')}, 4 features")
        print_table(results[key])
    print(f"\n{results['seconds']} s, written to {out}")
    return results


if __name__ == "__main__":
    main()
