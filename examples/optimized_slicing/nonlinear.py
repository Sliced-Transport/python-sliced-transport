# SPDX-License-Identifier: MIT
"""When do nonlinear projections help? Nonlinear OSW against linear OSW, as shares of the exact squared distance.

Five pairs of clouds. On "circle and center", "rings" and "mixture" a nonlinear map sees more than any linear projection. On
"rotation" and "heavy tails" linear projections are already hard to beat, and the nonlinear maps should not do worse.

python nonlinear.py [--quick] [--out DIR] [--device cuda]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import ot
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
import sliced_transport as st
from sliced_transport.nonlinear import nonlinear_osw, observable_wasserstein

BLUE, ORANGE, GRAY, LIGHT = "#0072B2", "#D55E00", "#8A93A0", "#8BBCE0"


def pairs(n, seed=0, d=10):
    """name: (X, Y), two clouds of n points."""
    rng = np.random.default_rng(seed)
    angle = 2 * np.pi * np.arange(n) / n
    circle = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    moved = circle.copy()
    moved[::10] = 0
    angle, radius = rng.uniform(0, 2 * np.pi, n), rng.choice([1.0, 3.0], n)
    rings = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1) + 0.1 * rng.normal(size=(n, 2))
    centers = 2 * rng.normal(size=(3, d))
    changed = centers + 1.5 * rng.normal(size=d) * np.array([[1.0], [0.0], [0.0]])
    scales = np.linspace(0.3, 2, d)
    Q = np.linalg.qr(rng.normal(size=(d, d)))[0]
    return {"circle and center": (moved, circle),
            "rings": (rings, 1.5 * rng.normal(size=(n, 2))),
            "mixture": tuple(c[rng.integers(3, size=n)] + 0.5 * rng.normal(size=(n, d)) for c in (centers, changed)),
            "rotation": (rng.normal(size=(n, d)) * scales, rng.normal(size=(n, d)) * scales @ Q),
            "heavy tails": (rng.standard_t(3, size=(n, d)), rng.normal(size=(n, d)))}


def shares(X, Y, device="cpu", seeds=(0,), **kw):
    """Lower bounds divided by the exact squared distance: mean over the seeds, seconds of a run, smallest, largest."""
    exact = ot.emd2([], [], ot.dist(X, Y), numItermax=1_000_000)
    x, y = (torch.as_tensor(Z, dtype=torch.float32, device=device) for Z in (X, Y))
    methods = {"max-SW": lambda seed: st.max_sliced_wasserstein(x, y) ** 2,
               "OSW": lambda seed: st.optimize_slices(x, y, n_projections=2 * X.shape[1], rng=seed).value,
               "observable Wasserstein": lambda seed: observable_wasserstein(x, y, rng=seed, **kw).value,
               "nonlinear OSW, dist": lambda seed: nonlinear_osw(x, y, model="dist", rng=seed, **kw).value,
               "nonlinear OSW, net": lambda seed: nonlinear_osw(x, y, rng=seed, **kw).value}
    out = {}
    for name, f in methods.items():
        start = time.perf_counter()
        values = [float(f(seed)) / exact for seed in seeds]
        out[name] = (float(np.mean(values)), (time.perf_counter() - start) / len(values), min(values), max(values))
    return out


def figure(P, results, path, device, seed, **kw):
    """Left and middle: the 2D pairs with the level lines of one learned function. Right: the shares of every pair."""
    fig = plt.figure(figsize=(12, 3.9), layout="constrained")
    left, middle, right = fig.subplots(1, 3, width_ratios=(1, 1, 1.7))
    for ax, name in ((left, "circle and center"), (middle, "rings")):
        X, Y = P[name]
        x, y = (torch.as_tensor(Z, dtype=torch.float32, device=device) for Z in (X, Y))
        G = nonlinear_osw(x, y, n_functions=1, init="random", rng=seed, **kw).model
        r = 1.15 * max(np.abs(X).max(), np.abs(Y).max())
        t = np.linspace(-r, r, 200)
        grid = np.stack(np.meshgrid(t, t), axis=-1).reshape(-1, 2)
        with torch.no_grad():
            values = G(torch.as_tensor(grid, dtype=torch.float32, device=device)).reshape(200, 200).cpu().numpy()
        ax.contour(t, t, values, levels=14, colors=GRAY, linewidths=0.7, linestyles="solid")
        ax.scatter(*Y[::2].T, s=7, color=ORANGE, alpha=0.7, lw=0, label="target")
        ax.scatter(*X[::2].T, s=7, color=BLUE, alpha=0.7, lw=0, label="source")
        ax.set(title=name, aspect="equal", xticks=[], yticks=[])
    left.legend(frameon=False, loc="lower left", fontsize=8, markerscale=2)
    methods = {"max-SW": LIGHT, "OSW": BLUE, "nonlinear OSW, dist": "#E8A06B", "nonlinear OSW, net": ORANGE}
    for k, (method, color) in enumerate(methods.items()):
        mean, _, low, high = np.array([results[name][method] for name in P]).T
        right.bar(np.arange(len(P)) + 0.2 * (k - 1.5), mean, 0.19, yerr=np.maximum((mean - low, high - mean), 0), color=color, label=method,
                  error_kw=dict(lw=1.6, capsize=2.5, ecolor="0.25"))
    right.set_xticks(np.arange(len(P)), [name.replace(" and ", " and\n") for name in P])
    right.set(ylabel=r"share of the exact $W_2^2$", ylim=(0, 1.25), yticks=np.arange(0, 1.01, 0.25))
    right.legend(frameon=False, ncols=2, fontsize=8, loc="upper right")
    right.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    out = args.out or HERE / "outputs" / ("quick" if args.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(max_iter=50) if args.quick else {}
    P = pairs(100 if args.quick else 1000, args.seed)
    seeds = range(args.seed, args.seed + (1 if args.quick else 5))
    results = {name: shares(X, Y, args.device, seeds, **kw) for name, (X, Y) in P.items()}
    for name, row in results.items():
        print(name, " | ".join(f"{method} {share:.3f} [{low:.3f}, {high:.3f}] ({seconds:.1f} s)"
                               for method, (share, seconds, low, high) in row.items()))
    figure(P, results, out / "nonlinear.png", args.device, args.seed, **kw)
    table = {name: {method: dict(zip(("share", "seconds", "smallest", "largest"), values, strict=True))
                    for method, values in row.items()} for name, row in results.items()}
    (out / "nonlinear.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    return results


if __name__ == "__main__":
    main()
