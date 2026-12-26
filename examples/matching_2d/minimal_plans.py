# SPDX-License-Identifier: MIT
"""Three transport plans between the same points: the average of the projections, the best projection, and the exact plan.

Every projection sorts the projected points and matches them in order. This matching is a transport plan for the original
points. The projections can be averaged, or the cheapest one can be kept (Min-SWGG).

Usage: python minimal_plans.py [--quick]
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import ot

import sliced_transport as st


def points(n, rng):
    """Source: two blobs. Target: a noisy ring."""
    X = 0.25 * rng.standard_normal((n, 2)) + np.where(rng.random((n, 1)) < 0.5, [-0.7, 0.0], [0.7, 0.0])
    angle = 2 * np.pi * rng.random(n)
    return X, 1.6 * np.stack([np.cos(angle), np.sin(angle)], 1) + 0.06 * rng.standard_normal((n, 2))


def three_plans(X, Y, n_projections):
    """Name -> dense plan (n, m)."""
    average = st.sliced_plan(X, Y, n_projections=n_projections, rng=0)
    _, best = st.min_swgg(X, Y, n_projections=n_projections, rng=0, return_plan=True)
    exact = ot.emd([], [], ot.dist(X, Y))
    return {"average of the projections": average.to_dense(), "cheapest projection (Min-SWGG)": best.to_dense(),
            "exact plan": exact}


def draw(ax, X, Y, P):
    """One line per matched pair; a strong line carries more mass."""
    for i, j in zip(*np.nonzero(P)):
        ax.plot(*np.stack([X[i], Y[j]]).T, color="0.4", lw=1, alpha=min(1.0, len(X) * P[i, j]), zorder=1)
    ax.scatter(*X.T, s=22, color="#0072B2", zorder=2)
    ax.scatter(*Y.T, s=22, color="#D55E00", marker="s", zorder=2)
    ax.set(xticks=[], yticks=[], aspect="equal")


def main(quick=False, out=HERE / "outputs"):
    """Compute the plans, print their costs and draw them."""
    X, Y = points(20 if quick else 50, np.random.default_rng(0))
    plans = three_plans(X, Y, n_projections=20 if quick else 100)
    cost = {name: float(np.sum(P * ot.dist(X, Y))) for name, P in plans.items()}
    print("transport cost:", {name: round(c, 3) for name, c in cost.items()})

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8))
    for ax, (name, P) in zip(axes, plans.items()):
        draw(ax, X, Y, P)
        ax.set_title(f"{name}\ncost {cost[name]:.2f}", fontsize=13)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "minimal.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return cost


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="small smoke test, written to outputs/quick")
    args = parser.parse_args()
    main(args.quick, HERE / "outputs" / ("quick" if args.quick else ""))
