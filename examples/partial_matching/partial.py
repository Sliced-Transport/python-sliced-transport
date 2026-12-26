# SPDX-License-Identifier: MIT
"""Clouds with missing parts and outliers: sliced partial and sliced unbalanced OT.

A shape is observed after a move, with a part missing and with noise points. The script finds the noise with
unbalanced sliced OT, and recovers the move with ordinary SW and with sliced partial OT. On a small version of the
same data, it draws the plans of lifted partial and unbalanced OT next to the exact partial plan of POT.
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

ANGLE, SHIFT = 0.5, np.array([0.5, -0.3])


def spiral(n, rng):
    t = np.sqrt(rng.random(n))
    return np.stack([t * np.cos(5 * t), 0.6 * t * np.sin(5 * t)], 1) + 0.015 * rng.standard_normal((n, 2))


def rotation(angle):
    c, s = torch.cos(angle), torch.sin(angle)
    return torch.stack([torch.stack([c, -s]), torch.stack([s, c])])


def data(n, noise, seed):
    """The shape, and its observation: moved, without its left part, with a share of noise points far away."""
    rng = np.random.default_rng(seed)
    X, Z = spiral(n, rng), spiral(n, rng)
    kept = Z[Z[:, 0] > np.quantile(Z[:, 0], 0.15)]
    clean = kept @ rotation(torch.tensor(ANGLE, dtype=torch.float64)).numpy().T + SHIFT
    outliers = np.array([2.5, 1.5]) + 0.3 * rng.standard_normal((int(noise * len(clean)), 2))
    return X, np.concatenate([clean, outliers]), np.arange(len(clean) + len(outliers)) >= len(clean)


def weights_without_outliers(X, Y, reg_m):
    """Ratio of the new weights of Y to the old ones: near 0 for the points that nothing explains."""
    _, _, B = st.unbalanced_sliced_ot(X, Y, reg_m=reg_m, n_projections=100, rng=0, return_weights=True)
    return B * len(Y)


def register(X, Y, loss, steps):
    """Angle and shift that minimize loss(moved X, Y), by Adam."""
    X, Y = torch.as_tensor(X), torch.as_tensor(Y)
    move = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    adam = torch.optim.Adam([move], lr=0.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(adam, steps)
    for step in range(steps):
        adam.zero_grad()
        loss(X @ rotation(move[0]).T + move[1:], Y, step).backward()
        adam.step()
        schedule.step()
    return move.detach().numpy()


def losses(n_matched):
    kw = dict(n_projections=30)
    return {"SW": lambda A, B, step: st.sliced_cost(A, B, rng=step, **kw),
            "sliced partial OT": lambda A, B, step: st.sliced_partial_ot(A, B, n_matched=n_matched, rng=step, **kw)}


def lifted_plans(X, Y, n_matched, reg_m):
    """Plans (n, m) between the original points: partial with ``n_matched`` pairs, and unbalanced."""
    _, partial = st.lifted_partial_ot(X, Y, n_matched=n_matched, n_projections=500, rng=0)
    _, unbalanced = st.lifted_unbalanced_ot(X, Y, reg_m=reg_m, reweight="once", n_projections=500, rng=0)
    return {"lifted partial OT": partial.to_dense(), "lifted unbalanced OT": unbalanced.to_dense()}


def exact_partial_plan(X, Y, n_matched):
    """Exact partial plan of POT for the squared distance, with the mass 1 / max(n, m) per point, as in PST."""
    size = max(len(X), len(Y))
    return ot.partial.partial_wasserstein(np.full(len(X), 1 / size), np.full(len(Y), 1 / size), ot.dist(X, Y),
                                          m=n_matched / size)


def compare_plans(n, seeds, path):
    """Means over small problems of the cost of every plan, and of its agreement with the exact one."""
    rows = {}
    for seed in seeds:
        X, Y, is_noise = data(n, 0.2, seed)
        n_matched = int(0.95 * (~is_noise).sum())
        exact = exact_partial_plan(X, Y, n_matched)
        plans = {"exact partial OT (POT)": exact, **lifted_plans(X, Y, n_matched, reg_m=0.3)}
        if seed == seeds[0]:
            plot_plans(X, Y, plans, path)
        for name, P in plans.items():
            row = {"matched_mass": P.sum(), "mean_squared_distance": (P * ot.dist(X, Y)).sum() / P.sum(),
                   "mass_on_noise": P[:, is_noise].sum() / P.sum()}
            if "partial" in name:
                row["same_points_of_shape"] = np.mean(used(P, 1) == used(exact, 1))
                row["same_points_of_observation"] = np.mean(used(P, 0) == used(exact, 0))
            rows.setdefault(name, []).append(row)
    return {name: {key: float(np.mean([r[key] for r in row])) for key in row[0]} for name, row in rows.items()}


def used(P, axis):
    """Points that keep at least 10% of the mass 1 / max(n, m)."""
    return P.sum(axis) > 0.1 / max(P.shape)


def run(quick, seed, out):
    n, steps = (100, 40) if quick else (300, 150)
    X, Y, is_noise = data(n, 0.2, seed)
    ratio = weights_without_outliers(X, Y, reg_m=0.3)
    results = {"points": [len(X), len(Y)], "noise_points": int(is_noise.sum()),
               "largest_weight_ratio_of_noise": float(ratio[is_noise].max()),
               "smallest_weight_ratio_of_shape": float(ratio[~is_noise].min()), "move": {}}
    n_matched = int(0.95 * (~is_noise).sum())
    moved = {}
    for name, loss in losses(n_matched).items():
        move = register(X, Y, loss, steps)
        moved[name] = X @ rotation(torch.tensor(move[0])).numpy().T + move[1:]
        truth = X @ rotation(torch.tensor(ANGLE, dtype=torch.float64)).numpy().T + SHIFT
        results["move"][name] = {"angle_error": float(abs(move[0] - ANGLE)),
                                 "mean_point_error": float(np.linalg.norm(moved[name] - truth, axis=1).mean())}
    results["n_matched"] = n_matched
    plot(X, Y, ratio, moved, out / "partial_matching.png")
    n_small, repeats = (40, 2) if quick else (60, 20)
    results["plans"] = {"points_of_shape": n_small, "problems": repeats,
                        **compare_plans(n_small, range(seed, seed + repeats), out / "plans.png")}
    return results


def plot(X, Y, ratio, moved, path):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharex=True, sharey=True)
    axes[0].scatter(*X.T, s=6, color="#0072B2", label="shape")
    axes[0].scatter(*Y.T, s=6, color="#D55E00", label="observation")
    axes[0].legend(loc="upper left", frameon=False)
    axes[0].set_title("data")
    dots = axes[1].scatter(*Y.T, s=6, c=ratio, cmap="viridis", vmin=0)
    fig.colorbar(dots, cax=axes[1].inset_axes([0.06, 0.88, 0.45, 0.05]), orientation="horizontal")
    axes[1].set_title("new weight / old weight\n(unbalanced sliced OT)")
    for ax, (name, Z) in zip(axes[2:], moved.items()):
        ax.scatter(*Y.T, s=6, color="#D55E00")
        ax.scatter(*Z.T, s=6, color="#0072B2")
        ax.set_title(f"registration with\n{name}")
    for ax in axes:
        ax.set(xticks=[], yticks=[], aspect="equal")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_plans(X, Y, plans, path):
    """One line per matched pair, darker for more mass. Gray circles are the points left out."""
    fig, axes = plt.subplots(1, len(plans), figsize=(14, 3.9), sharex=True, sharey=True)
    for ax, (name, P) in zip(axes, plans.items()):
        for i, j in zip(*np.nonzero(P > 0.01 * P.max())):
            ax.plot(*np.stack([X[i], Y[j]]).T, color="0.35", lw=0.8, alpha=float(P[i, j] / P.max()), zorder=1)
        for Z, color, axis, label in ((X, "#0072B2", 1, "shape"), (Y, "#D55E00", 0, "observation")):
            kept = used(P, axis)
            ax.scatter(*Z[kept].T, s=16, color=color, label=label, zorder=2)
            ax.scatter(*Z[~kept].T, s=16, facecolor="white", edgecolor="0.55", zorder=2,
                       label="left out" if axis == 0 else None)
        ax.set(xticks=[], yticks=[], aspect="equal")
        ax.set_title(name)
    axes[0].legend(loc="upper left", frameon=False)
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
