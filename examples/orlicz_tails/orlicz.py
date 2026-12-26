# SPDX-License-Identifier: MIT
"""Two-sample tests with contaminated data: sliced Orlicz-Wasserstein with the Huber function against SW_p.

Both samples are Gaussian and contain a few points very far away. The second one also has a small group of points at a
moderate distance, which the test has to find. The Huber function is quadratic for the usual displacements, so the group
counts, and linear beyond, so the far points don't hide it. All tests share the permutations and the projections.
A last part uses a convex cost written by hand, for which moves under a tolerance are free.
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
import torch

import sliced_transport as st

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FAR, RADIUS = 0.004, 20.0
GROUP, CENTER, SPREAD = 0.02, (6.0, 0.0), 0.3
COSTS = {"SW_1": 1, "SW_1.25": 1.25, "SW_1.5": 1.5, "SW_2": 2, "SW_4": 4,
         "Huber, delta = 1": st.Orlicz(st.costs.HuberN(1), power=2, n_iter=25),
         "Huber, delta = 2": st.Orlicz(st.costs.HuberN(2), power=2, n_iter=25)}
STYLES = {"SW_1": ("#0072B2", "o-"), "SW_1.25": ("#56B4E9", "v-"), "SW_1.5": ("#CC79A7", "s-"), "SW_2": ("#E69F00", "^-"),
          "SW_4": ("0.45", "x-"), "Huber, delta = 1": ("#D55E00", "D-"), "Huber, delta = 2": ("#009E73", "P-")}
LABELS = {name: rf"$\mathrm{{SW}}_{{{name[3:]}}}$" if name.startswith("SW") else
          rf"Orlicz, Huber $\delta = {name[-1]}$" for name in COSTS}


def sample(n, group, rng):
    """N(0, I_2) with a share ``FAR`` of the points far away, and a share ``group`` in the small group."""
    X = rng.standard_normal((n, 2))
    far = rng.random(n) < FAR
    angle = rng.uniform(0, 2 * np.pi, far.sum())
    X[far] = (rng.uniform(RADIUS, 1.25 * RADIUS, far.sum()) * np.array([np.cos(angle), np.sin(angle)])).T
    moved = rng.random(n) < group
    X[moved] = CENTER + SPREAD * rng.standard_normal((moved.sum(), 2))
    return X


def p_values(X, Y, perms, L, rng):
    """Permutation p-values of all statistics; the permutations and the projections are shared."""
    n = len(X)
    Z = torch.as_tensor(np.r_[X, Y], dtype=torch.float32, device=DEVICE)
    theta = st.SphereIID().sample(L, Z.shape[1], rng=int(rng.integers(2**31)), like=Z)
    U = st.Linear()(Z, theta)
    order = np.stack([np.arange(2 * n)] + [rng.permutation(2 * n) for _ in range(perms)])
    U = U[:, torch.as_tensor(order, device=DEVICE)]
    U, V = U[..., :n].sort(-1).values, U[..., n:].sort(-1).values
    out = {}
    for name, cost in COSTS.items():
        T = st.solve_line(U, V, cost=cost).cost.mean(0)
        out[name] = float((T >= T[0]).float().mean())
    return out


def rejections(n, group, perms, L, reps, seed):
    """For each distance, an array with 1 for each repetition where the test rejects at level 0.05."""
    rng = np.random.default_rng(seed)
    P = [p_values(sample(n, 0.0, rng), sample(n, group, rng), perms, L, rng) for _ in range(reps)]
    return {name: np.array([float(p[name] <= 0.05) for p in P]) for name in COSTS}


def own_cost(m, d, rng, seed, tolerance=1.0):
    """A hand-written cost against SW_2 squared, for a small move of all the points and a large move of a few."""
    tolerant = st.Sliced(st.Linear(), st.Mean(), cost=lambda z: (abs(z) > tolerance) * (abs(z) - tolerance) ** 2,
                         n_projections=200)
    squared = st.Sliced(st.Linear(), st.Mean(), cost=2, n_projections=200)
    X, Y = rng.standard_normal((2, m, d))
    small, few = Y.copy(), Y.copy()
    small[:, 0] += 0.8
    few[:int(0.01 * m), 0] += 8.0
    pairs = {"no change": Y, "all points moved by 0.8": small, "1% of the points moved by 8": few}
    return {name: {"SW_2 squared": float(squared(X, Z, rng=seed)), "own cost": float(tolerant(X, Z, rng=seed))}
            for name, Z in pairs.items()}


def run(quick, seed, out):
    """The tests, the hand-written cost and the figure; returns the numbers."""
    sizes, L, perms, reps = ((100, 200), 16, 19, 6) if quick else ((250, 500, 1000, 1500), 64, 99, 500)
    hits = {n: rejections(n, GROUP, perms, L, reps, [seed, n]) for n in sizes}
    rates = {str(n): {name: float(h.mean()) for name, h in by_name.items()} for n, by_name in hits.items()}
    gain = {str(n): {name: [float((h["Huber, delta = 1"] - h[name]).mean()),
                            float((h["Huber, delta = 1"] - h[name]).std(ddof=1) / reps ** 0.5)] for name in COSTS}
            for n, h in hits.items()}
    level = {name: float(h.mean()) for name, h in rejections(sizes[1], 0.0, perms, L, reps, [seed, 0]).items()}
    plot([sample(1000, g, np.random.default_rng([seed, k])) for k, g in enumerate((0.0, GROUP))], sizes, rates, reps,
         out / "orlicz_tails.png")
    return {"test": {"sizes": sizes, "projections": L, "permutations": perms, "repetitions": reps,
                     "rejection_rate": rates, "gain_of_huber": gain, f"without_the_group_n{sizes[1]}": level},
            "own_cost": own_cost(1000, 5, np.random.default_rng([seed, 1]), seed)}


def plot(samples, sizes, rates, reps, path):
    """Left: one pair of samples. Right: power of the tests."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.6), width_ratios=(1, 1.25))
    for X, color, name in zip(samples, ("#0072B2", "#D55E00"), ("first sample", "second sample")):
        left.scatter(*X.T, s=16, color=color, alpha=0.7, lw=0, label=name)
    left.annotate("small group", CENTER, (9.5, 9), arrowprops=dict(arrowstyle="->", lw=1.5), fontsize=11)
    left.text(0, -25, "in both samples, a few points are far away", ha="center", fontsize=10)
    left.set(xlim=(-27, 27), ylim=(-27, 27), aspect="equal", title="one pair of samples")
    left.legend(fontsize=10, loc="upper right", markerscale=1.5)
    for name in sorted(COSTS, key=lambda name: not name.startswith("Huber")):
        color, style = STYLES[name]
        y = np.array([rates[str(n)][name] for n in sizes])
        right.errorbar(sizes, y, 2 * (y * (1 - y) / reps) ** 0.5, fmt=style, color=color, label=LABELS[name], capsize=3,
                       lw=3 if name.startswith("Huber") else 1.8, ms=7)
    right.set(xlabel="points per sample", ylabel="rejection rate at level 0.05", title="power of the test", ylim=(0, 1))
    right.legend(fontsize=10, loc="upper left")
    right.grid(alpha=0.3)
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
