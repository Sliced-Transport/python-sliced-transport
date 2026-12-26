# SPDX-License-Identifier: MIT
"""A gradient flow in a few lines: a sphere of points becomes a torus.

The points follow the gradient of the sliced Wasserstein distance to the target, with new random projections at each step.
No mesh and no renderer are needed.

Usage: python minimal_flow.py [--quick]
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.append(str(HERE.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import ot
import render3d
import torch

import sliced_transport as st


def sphere(n, rng):
    """Uniform points on the unit sphere."""
    X = rng.standard_normal((n, 3))
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def torus(n, rng, R=1.0, r=0.35):
    """Points on a torus."""
    u, v = 2 * np.pi * rng.random((2, n))
    return np.stack([(R + r * np.cos(v)) * np.cos(u), (R + r * np.cos(v)) * np.sin(u), r * np.sin(v)], 1)


def flow(X, Y, steps, step_size=1.0):
    """Gradient descent on the squared distance; returns the points at every step."""
    X, Y = torch.as_tensor(X), torch.as_tensor(Y)
    generator = torch.Generator().manual_seed(0)
    path = [X.numpy()]
    for _ in range(steps):
        X = X.detach().requires_grad_(True)
        loss = st.sliced_cost(X, Y, n_projections=50, rng=generator)
        gradient, = torch.autograd.grad(loss, X)
        X = X.detach() - step_size * len(X) / 2 * gradient
        path.append(X.numpy())
    return path


def exact_w2(X, Y):
    """Exact Wasserstein distance, solved with POT, to check the result."""
    return float(ot.emd2([], [], ot.dist(X, Y), numItermax=1_000_000)) ** 0.5


def main(quick=False, out=HERE / "outputs"):
    """Run the flow, print the exact distance to the target and draw a few steps."""
    rng = np.random.default_rng(0)
    n, shown = (300, (0, 3, 10, 30)) if quick else (1500, (0, 3, 10, 100))
    X, Y = sphere(n, rng), torus(n, rng)
    path = flow(X, Y, shown[-1])
    distance = {k: exact_w2(path[k], Y) for k in shown}
    print("exact distance to the target:", {k: round(v, 3) for k, v in distance.items()})
    print("between two samples of the target:", round(exact_w2(torus(n, rng), Y), 3))

    fig = plt.figure(figsize=(15, 2.9))
    place = render3d.place([*(path[k] for k in shown), Y])
    color = plt.get_cmap("viridis")((X[:, 2] + 1) / 2)
    panels = [(path[k], color, f"step {k}: distance {distance[k]:.2f}") for k in shown] + [(Y, "0.6", "target")]
    for i, (Z, c, title) in enumerate(panels):
        ax = fig.add_subplot(1, len(panels), i + 1)
        render3d.draw(ax, place(Z), c, radius=0.024, window=(0.1, 0.96, 0.04, 0.76), plain=quick)
        ax.set_title(title, fontsize=13)
    fig.subplots_adjust(0, 0, 1, 0.9, 0, 0)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "minimal.png", dpi=130)
    plt.close(fig)
    return distance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="small smoke test, written to outputs/quick")
    args = parser.parse_args()
    main(args.quick, HERE / "outputs" / ("quick" if args.quick else ""))
