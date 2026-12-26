# SPDX-License-Identifier: MIT
"""Matching large 2D point clouds: cheap transport plans from projections, and their sparse refinement.

Every projection gives a transport plan in O(n log n). The script compares ways to combine projections (reducers)
and sparse sliced-regularized OT with the exact plan, then grows n far beyond an (n, n) matrix.
"""

import argparse
import json
import sys
import time
from functools import partial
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

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SQ = st.Euclidean(2)


def clouds(n, seed):
    """Source: two half moons. Target: five blobs on a circle around them."""
    rng = np.random.default_rng(seed)
    X = make_moons(n, noise=0.05, random_state=seed)[0]
    k = rng.integers(0, 5, n)
    Y = 1.1 * np.stack([np.cos(2 * np.pi * k / 5), np.sin(2 * np.pi * k / 5)], 1) + 0.12 * rng.standard_normal((n, 2))
    return X, Y + [0.5, 0.25]


REDUCERS = {"cheapest projection": st.Min(), "10 cheapest projections": st.SmallestK(10), "softmin": st.Softmin(0.02),
            "all projections": st.Mean()}


def sliced_plans(X, Y, L, seed):
    """Name -> (transport cost, plan) for each way to combine the plans of the L projections."""
    return {name: st.lifted_sliced_ot(X, Y, ground_cost=SQ, reduce=reducer, n_projections=L, rng=seed)
            for name, reducer in REDUCERS.items()}


def random_or_descent(X, Y, budgets, seeds):
    """Cheapest projection over the exact cost: random directions, or fewer of them and a descent, for the same work.

    A search evaluates ``n_projections + n_steps * (n_samples + 1)`` projections, and ``min_swgg`` uses 20 samples.
    """
    exact = float(ot.emd2([], [], ot.dist(X, Y), numItermax=2_000_000))
    rows = []
    for start, steps in budgets:
        total = start + 21 * steps
        random = [float(st.min_swgg(X, Y, n_projections=total, rng=s)) ** 2 / exact for s in range(seeds)]
        descent = [float(st.min_swgg(X, Y, n_projections=start, n_steps=steps, rng=s)) ** 2 / exact
                   for s in range(seeds)]
        rows.append({"d": X.shape[1], "slices": total, "n_projections": start, "n_steps": steps,
                     "random": float(np.mean(random)), "descent": float(np.mean(descent)),
                     "random_min_max": [min(random), max(random)], "descent_min_max": [min(descent), max(descent)],
                     "seeds_where_descent_is_cheaper": int(np.sum(np.array(descent) < np.array(random)))})
    return rows


def with_noise(X, Y, d, seed):
    """The same 2D clouds with d - 2 more coordinates of small noise."""
    rng = np.random.default_rng(seed)
    return [np.hstack([Z, 0.1 * rng.standard_normal((len(Z), d - 2))]) for Z in (X, Y)]


def sparse_srot(X, Y, L, seed, eps):
    """Plan of sliced-regularized OT that only uses the pairs matched by at least one projection."""
    return st.sparse_sliced_regularized_ot(X, Y, eps=eps, n_projections=L, rng=seed, n_iter=20_000, tol=1e-6,
                                           return_plan=True)[1]


def cost_of(plan, X, Y):
    """Transport cost of a sparse plan."""
    return float(np.sum(plan.w * np.sum((X[plan.i] - Y[plan.j]) ** 2, 1)))


def seconds(f):
    """Time of the second call of f(); ``float`` waits for the GPU."""
    f()
    t = time.perf_counter()
    value = f()
    float(value[0] if isinstance(value, tuple) else value)
    return round(time.perf_counter() - t, 3)


def large_clouds(sizes, seed):
    """Times for large clouds, on the GPU when there is one; no (n, n) array is formed."""
    results = {"device": DEVICE}
    for size in sizes:
        A, B = (torch.as_tensor(z, dtype=torch.float32, device=DEVICE) for z in clouds(size, seed))
        cheapest = partial(st.lifted_sliced_ot, A, B, ground_cost=SQ, n_projections=50, rng=0)
        srot = partial(st.sparse_sliced_regularized_ot, A, B, eps=0.02, n_projections=50, rng=0, n_iter=100, warn=False)
        results[str(size)] = {"cheapest projection (seconds)": seconds(cheapest),
                              "sparse SROT, 100 iterations (seconds)": seconds(srot)}
    return results


def run(quick, seed, out):
    """Plans against the exact cost, times for large clouds, and the figure; returns the numbers."""
    n, L, eps = (200, 50, 0.005) if quick else (1000, 200, 0.005)
    X, Y = clouds(n, seed)
    exact = float(ot.emd2([], [], ot.dist(X, Y), numItermax=2_000_000))
    solutions = sliced_plans(X, Y, L, seed)
    srot = sparse_srot(X, Y, L, seed, eps)
    solutions[f"sparse SROT, eps = {eps}"] = cost_of(srot, X, Y), srot
    ratio = {name: float(cost) / exact for name, (cost, _) in solutions.items()}
    plot(X, Y, {name: plan for name, (_, plan) in solutions.items()}, ratio, seed, out / "matching.png")

    carried = st.sliced_barycentric(X, Y, values=Y, n_projections=L, rng=seed)
    assert np.allclose(carried, solutions["all projections"][1].barycentric(Y))

    budgets, seeds = ([(29, 11)], 2) if quick else ([(50, 10), (100, 50)], 10)
    search = [row for d in (2, 30) for A, B in [with_noise(X, Y, d, seed)]
              for row in random_or_descent(A, B, budgets, seeds)]
    return {"n": n, "n_projections": L, "exact_cost": exact, "cost_over_exact": ratio,
            "sparse_SROT_entries_over_n_squared": len(srot.w) / n**2,
            "cheapest_slice_random_or_descent": search,
            "large": large_clouds([2000] if quick else [10_000, 100_000], seed)}


def draw_plan(ax, X, Y, plan, sources):
    """Lines from some source points to where their mass goes; the width shows the share of the mass."""
    n, W = len(X), plan.to_dense()
    for i in sources:
        for j in np.nonzero(W[i] > 0.002 / n)[0]:
            share = min(1.0, float(W[i, j] * n))
            ax.plot(*np.stack([X[i], Y[j]]).T, color="0.45", lw=0.8, alpha=max(0.12, share), zorder=1)
    ax.scatter(*X.T, s=5, color="#0072B2", zorder=2)
    ax.scatter(*Y.T, s=5, color="#D55E00", zorder=2)
    ax.set(xticks=[], yticks=[], aspect="equal")


def plot(X, Y, plans, ratio, seed, path):
    """One panel per plan, with its cost."""
    order = np.random.default_rng(seed).permutation(len(X))
    fig, axes = plt.subplots(1, len(plans), figsize=(2.6 * len(plans), 2.9))
    for ax, (name, plan) in zip(axes, plans.items()):
        few = 10 if name == "all projections" else 150
        draw_plan(ax, X, Y, plan, order[:few])
        ax.set_title(name.replace("eps", r"$\varepsilon$") + f"\ncost / exact = {ratio[name]:.2f}", fontsize=11)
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
