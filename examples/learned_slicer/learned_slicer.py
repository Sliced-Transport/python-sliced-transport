# SPDX-License-Identifier: MIT
"""One pair whose plan needs a nonlinear projection, then one slicer for a family of pairs."""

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

BLUE, RED, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#999999"


def make_pair(rng, n=256, angle=0.0):
    """Eight Gaussians (source) and two moons (target), both turned by the angle."""
    t = np.pi / 4 * rng.integers(0, 8, n)
    X = 5 * np.c_[np.cos(t), np.sin(t)] + 0.3 * rng.normal(size=(n, 2))
    s, upper = np.pi * rng.random(n), rng.random(n) < 0.5
    Y = np.where(upper[:, None], np.c_[np.cos(s), np.sin(s)], np.c_[1 - np.cos(s), 0.5 - np.sin(s)])
    Y = 3 * Y + 0.15 * rng.normal(size=(n, 2)) - [1.5, 0.75]
    R = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    return X @ R, Y @ R


def exact(X, Y):
    return ot.emd([], [], ot.dist(X, Y))


def cost(P, X, Y):
    return float((P * ot.dist(X, Y)).sum())


def one_pair(n_steps, seeds):
    """Costs of the plans of single pairs, and the plans of the first one."""
    rows, first = [], None
    for seed in range(seeds):
        X, Y = make_pair(np.random.default_rng(seed))
        line = st.optimize_lifted_slice(X, Y, rng=seed).plan.to_dense()
        slicer = st.LearnedSlicer(rng=seed).fit([(X, Y)], n_steps=n_steps)
        plans = {"exact OT": exact(X, Y), "best line": line, "learned network": slicer.plan(X, Y).to_dense()}
        rows.append([cost(P, X, Y) for P in plans.values()])
        first = first or (X, Y, plans, slicer)
    return dict(zip(first[2], np.mean(rows, 0).round(3).tolist())), first


def new_pairs(n_steps, n_pairs, large):
    """Costs and times on new pairs of a family, for slicers trained on other pairs of the family.

    The same slicers are also used for pairs with ``large`` points per cloud.
    """
    rng = np.random.default_rng(0)
    train, new = ([make_pair(rng, angle=rng.normal() * 0.15) for _ in range(n_pairs)] for _ in range(2))
    shared = {name: st.LearnedSlicer(kind).fit(train, n_steps=steps)
              for name, kind, steps in (("shared line", "linear", n_steps // 4), ("shared network", "mlp", n_steps))}
    methods = {
        "one random projection": lambda X, Y: st.min_swgg(X, Y, n_projections=1, rng=0) ** 2,
        **{name: s.transport_cost for name, s in shared.items()},
        "line optimized for each pair": lambda X, Y: st.optimize_lifted_slice(X, Y, rng=0).value,
        "exact OT": lambda X, Y: ot.emd2([], [], ot.dist(X, Y), numItermax=10_000_000),
    }
    big = [make_pair(rng, large, rng.normal() * 0.15) for _ in range(3)]
    return {name: {len(P[0][0]): measure(method, P) for P in (new, big)} for name, method in methods.items()}


def measure(method, pairs):
    method(*pairs[0])
    start = time.perf_counter()
    costs = [float(method(X, Y)) for X, Y in pairs]
    ms = 1e3 * (time.perf_counter() - start) / len(pairs)
    return {"cost": round(float(np.mean(costs)), 3), "sd": round(float(np.std(costs)), 3), "ms": round(ms, 2)}


def figure_pair(first, path):
    X, Y, plans, slicer = first
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.1), layout="constrained")
    for ax, (name, P) in zip(axes, plans.items()):
        i, j = np.nonzero(P > 1e-12)
        ax.plot(np.c_[X[i, 0], Y[j, 0]].T, np.c_[X[i, 1], Y[j, 1]].T, color=GREY, lw=0.4, zorder=0)
        ax.set_title(f"{name}: cost {cost(P, X, Y):.1f}")
    grid = np.stack(np.meshgrid(np.linspace(-6.5, 6.5, 200), np.linspace(-6.5, 6.5, 200)), -1)
    values = slicer.values(grid.reshape(-1, 2))
    order = np.searchsorted(np.sort(slicer.values(np.r_[X, Y])), values).reshape(200, 200) / (len(X) + len(Y))
    axes[3].contourf(grid[..., 0], grid[..., 1], order, levels=12, cmap="Greys", alpha=0.6)
    axes[3].set_title("the learned function")
    for ax in axes:
        ax.scatter(*X.T, s=8, color=BLUE, label="source")
        ax.scatter(*Y.T, s=8, color=RED, label="target")
        ax.set(xticks=[], yticks=[], aspect="equal", xlim=(-6.5, 6.5), ylim=(-6.5, 6.5))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figure_new(results, path):
    results = {name: by_size[min(by_size)] for name, by_size in results.items()}
    fig, ax = plt.subplots(figsize=(7, 2.8), layout="constrained")
    names = list(results)[::-1]
    colors = [GREEN if name.startswith("shared") else GREY for name in names]
    ax.barh(names, [results[k]["cost"] for k in names], xerr=[results[k]["sd"] for k in names], color=colors)
    ax.set_xlabel("transport cost on new pairs (mean and standard deviation)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="small smoke test, writes outputs/quick/")
    args = parser.parse_args(argv)
    out = HERE / "outputs" / ("quick" if args.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    single, first = one_pair(60 if args.quick else 1000, 1 if args.quick else 5)
    family = new_pairs(60 if args.quick else 4000, 3 if args.quick else 30, 300 if args.quick else 4000)
    results = {"one pair": single, "new pairs": family}
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    figure_pair(first, out / "learned_slicer.png")
    figure_new(family, out / "new_pairs.png")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
