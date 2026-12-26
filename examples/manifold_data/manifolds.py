# SPDX-License-Identifier: MIT
"""Sliced transport on curved spaces: hyperbolic points and covariance matrices.

Left: a Riemannian gradient flow in the Poincare disk with the hyperbolic sliced Wasserstein loss.
Right: covariance matrices of multichannel signals recorded in two sessions, compared and matched with
the projections and ground costs of positive definite matrices.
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

P, C = st.projections, st.lifted
BLUE, RED = "#0072B2", "#D55E00"


def exp_map(x, v):
    """Exponential map of the Poincare ball (curvature -1) at x."""
    x2 = (x * x).sum(-1, keepdim=True)
    n = v.norm(dim=-1, keepdim=True).clamp_min(1e-15)
    y = torch.tanh(n / (1 - x2)) * v / n
    xy, y2 = (x * y).sum(-1, keepdim=True), (y * y).sum(-1, keepdim=True)
    z = ((1 + 2 * xy + y2) * x + (1 - x2) * y) / (1 + 2 * xy + x2 * y2)
    return z * torch.clamp((1 - 1e-5) / z.norm(dim=-1, keepdim=True).clamp_min(1e-15), max=1.0)


def tree_leaves(n, branches, rng):
    """Points around ``branches`` nodes near the boundary, as the leaves of a tree."""
    angle = 2 * np.pi * (rng.integers(0, branches, n) + 0.5) / branches + 0.12 * rng.standard_normal(n)
    radius = np.tanh(0.5 * (3.0 + 0.3 * rng.standard_normal(n)))
    return np.stack([radius * np.cos(angle), radius * np.sin(angle)], 1)


def exact(X, Y, cost):
    """Exact transport cost between X and Y for a ground cost of the library (POT)."""
    M = np.stack([np.asarray(cost(np.broadcast_to(x, Y.shape), Y)) for x in X])
    return float(ot.emd2([], [], np.ascontiguousarray(M)))


def poincare_flow(X, Y, steps, lr, seed, kind="busemann"):
    """Riemannian gradient flow of the sliced cost; the Riemannian gradient is ((1 - |x|^2) / 2)^2 grad."""
    X, Y = torch.as_tensor(X), torch.as_tensor(Y)
    path = [X.numpy()]
    for k in range(steps):
        X = X.requires_grad_(True)
        loss = st.sliced_cost(X, Y, projection=P.Poincare(kind), n_projections=50, rng=seed + k)
        g, = torch.autograd.grad(loss * len(X), X)
        X = X.detach()
        X = exp_map(X, -lr * ((1 - (X * X).sum(-1, keepdim=True)) / 2) ** 2 * g)
        path.append(X.numpy())
    return path


def session(n, channels, mixing, rng, length=200):
    """Covariances (n, channels^2) of signals: sources with random powers seen through a mixing matrix."""
    out = []
    for _ in range(n):
        S = rng.standard_normal((length, channels)) * np.exp(0.4 * rng.standard_normal(channels))
        Z = S @ mixing.T
        out.append((Z.T @ Z / length).ravel())
    return np.stack(out)


PROJECTIONS = {"log-Euclidean": P.SPDLogEuclidean(), "log-Cholesky": P.SPDLogCholesky(),
               "affine-invariant": P.SPDAffineInvariant()}
GROUND_COSTS = {"log-Euclidean": C.LogEuclideanDistance(2), "affine-invariant": C.AffineInvariantDistance(2)}


def compare_sessions(A, sessions, seed):
    """Sliced distance from session A to each other session: Euclidean baseline, then the projections of matrices."""
    projections = {"Euclidean": P.Linear(), **PROJECTIONS}
    return {name: [float(st.sliced_wasserstein(A, B, projection=proj, n_projections=200, rng=seed)) for B in sessions]
            for name, proj in projections.items()}


def growth(n_seeds, m, channels, size, seed):
    """Distance at a change of ``size`` divided by the distance without a change, for every seed.

    Every seed draws a new mixing matrix, a new change and new sessions. "Euclidean" is the usual sliced distance
    between the matrices seen as plain vectors.
    """
    ratio = {name: [] for name in ("Euclidean", *PROJECTIONS)}
    for s in range(seed, seed + n_seeds):
        rng = np.random.default_rng(s)
        base = np.eye(channels) + 0.3 * rng.standard_normal((channels, channels))
        change = np.eye(channels) + size * rng.standard_normal((channels, channels))
        A, same, other = (session(m, channels, mix, rng) for mix in (base, base, base @ change))
        for name, (zero, value) in compare_sessions(A, [same, other], s).items():
            ratio[name].append(value / zero)
    return {name: {"median": float(np.median(r)), "min": float(np.min(r)), "max": float(np.max(r)),
                   "above_1": int(np.sum(np.array(r) > 1))} for name, r in ratio.items()}


def match_sessions(A, B, seed):
    """Cost of the plan of the cheapest projection, divided by the exact cost, for two geometries."""
    ratio = {}
    for name, cost in GROUND_COSTS.items():
        best, _ = st.lifted_sliced_ot(A, B, projection=PROJECTIONS[name], ground_cost=cost, n_projections=300, rng=seed)
        ratio[name] = float(best) / exact(A, B, cost)
    return ratio


def run(quick, seed, out):
    """Both experiments and the figure; returns the numbers."""
    rng = np.random.default_rng(seed)
    n, steps = (100, 40) if quick else (400, 400)
    X0 = np.tanh(0.5 * 0.6) * rng.standard_normal((n, 2)) * 0.5
    Y = tree_leaves(n, 6, rng)
    path = poincare_flow(X0, Y, steps, 0.3, seed)
    cost, new = C.PoincareDistance(2), tree_leaves(n, 6, rng)
    results = {"poincare_flow": {"n": n, "steps": steps, "exact_W2_start": exact(path[0], Y, cost) ** 0.5,
                                 "exact_W2_end": exact(path[-1], Y, cost) ** 0.5,
                                 "exact_W2_new_sample": exact(new, Y, cost) ** 0.5,
                                 "held_out_W2_start": exact(path[0], new, cost) ** 0.5,
                                 "held_out_W2_end": exact(path[-1], new, cost) ** 0.5}}

    m, channels = (30, 3) if quick else (150, 4)
    base = np.eye(channels) + 0.3 * rng.standard_normal((channels, channels))
    change = rng.standard_normal((channels, channels))
    A = session(m, channels, base, rng)
    sizes = [0.0, 0.1, 0.2, 0.3, 0.4]
    sessions = [session(m, channels, base @ (np.eye(channels) + s * change), rng) for s in sizes]
    curves = compare_sessions(A, sessions, seed)
    results["sessions"] = {"matrices": m, "channels": channels, "size_of_the_change": sizes, "sliced_distance": curves,
                           "lifted_cost_over_exact": match_sessions(A, sessions[-1], seed)}
    n_seeds = 2 if quick else 10
    results["growth"] = {"seeds": n_seeds, "distance_over_distance_without_change": {
        str(s): growth(n_seeds, m, channels, s, seed) for s in (0.1, 0.2, 0.4)}}
    ratios = results["growth"]["distance_over_distance_without_change"]
    plot(path, Y, ratios["0.4"], 0.4, out / "manifold_data.png")
    return results


def draw_disk(ax, path, target):
    """The flow in the Poincare disk: start (light), way of some points, end and target."""
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="0.6"))
    ax.scatter(*target.T, s=26, color=RED, alpha=0.45, lw=0)
    ax.scatter(*path[0].T, s=12, color="#9CC9E5", lw=0)
    for i in range(0, len(target), 8):
        ax.plot(*np.stack([p[i] for p in path]).T, color=BLUE, lw=0.5, alpha=0.5)
    ax.scatter(*path[-1].T, s=12, color=BLUE, lw=0)
    ax.text(0, 0, "start", ha="center", va="center", fontsize=16, color="#1F4E6B")
    ax.text(0, 0.72, "end", ha="center", va="center", fontsize=16, color=BLUE)
    ax.text(0.86, 0.86, "target", ha="center", fontsize=16, color=RED)
    ax.set_title("Hyperbolic space (Poincar\u00e9 disk)", fontsize=16)
    ax.set(aspect="equal", xlim=(-1.05, 1.05), ylim=(-1.05, 1.05))
    ax.axis("off")


def draw_growth(ax, growth_of_size, size):
    """How much each distance grows with a change of the matrices: median and range over the seeds."""
    names = ["Euclidean", "log-Euclidean", "log-Cholesky", "affine-invariant"]
    for y, name in enumerate(reversed(names)):
        r = growth_of_size[name]
        color = "0.55" if name == "Euclidean" else BLUE
        ax.plot([r["min"], r["max"]], [y, y], color=color, lw=3, alpha=0.35, solid_capstyle="round")
        ax.plot(r["median"], y, "o", ms=11, color=color)
        ax.text(r["median"], y + 0.22, f"{r['median']:.1f}", ha="center", fontsize=14, color=color)
    ax.axvline(1, color="0.6", lw=1, ls=":")
    ax.set_yticks(range(len(names)), reversed(names), fontsize=14)
    ax.set(xscale="log", ylim=(-0.5, len(names) - 0.4))
    ax.set_xticks([1, 3, 10, 30], ["1", "3", "10", "30"], fontsize=13)
    ax.minorticks_off()
    ax.set_xlabel(f"distance with a change of {size:g} / without a change", fontsize=13)
    ax.set_title("Covariance matrices", fontsize=16)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)


def plot(path, Y, growth_of_size, size, file):
    """Left: the flow in the disk. Right: how much each distance between sessions of matrices reacts to a change."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.9), width_ratios=[1, 1.05])
    draw_disk(left, path, Y)
    draw_growth(right, growth_of_size, size)
    fig.tight_layout(w_pad=2)
    fig.savefig(file, dpi=130)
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
