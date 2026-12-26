# SPDX-License-Identifier: MIT
"""From a sphere to the Stanford bunny, with normals: hierarchical hybrid projections.

A row is [position (3), unit normal (3)]. ``HierarchicalHybrid`` projects positions linearly and normals with the circular
projection, then merges the two coordinates. The setting follows the gradient flow of Nguyen and Ho (NeurIPS 2024), with
1,000 points. The curves show the exact Wasserstein cost to the bunny with a mixed ground cost, over three random samples.

The mesh is downloaded at the first run (Stanford 3D Scanning Repository, not for commercial use).

Usage: python normals.py [--quick] [--meshes FOLDER]      (needs torch, pot, plyfile, matplotlib)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "gradient_flow"), str(HERE.parents[1] / "src")]
sys.path.append(str(HERE.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ot
import render3d
import torch
from bunny_armadillo import CACHE, load_mesh

import sliced_transport as st

P, C = st.projections, st.lifted
HYBRID = P.HierarchicalHybrid([(P.Linear(), 3), (P.Circular(1.0), 3)])
MIXED = C.HybridDistance([(C.Euclidean(2), 3), (C.SphereGeodesic(2), 3)])

METHODS = {"hybrid projections": (HYBRID, 6, "#D55E00", "s"), "linear projections (SW)": (P.Linear(), 6, "#0072B2", "o"),
           "SW of the positions only": (P.Linear(), 3, "#009E73", "^")}
STEPS = (0, 40, 80, 120, 160, 200, 240, 280, 320, 400, 500, 600)
SHOWN = (0, 140, 160, 180, 200, 240, 320, 440)
LEARNING_RATE = 0.02


def sphere(n, rng):
    """Uniform points on the unit sphere with outward normals."""
    N = rng.standard_normal((n, 3))
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    return np.c_[N, N]


def sample_with_normals(V, F, n, rng):
    """n uniform points of the surface, each with its normal, interpolated between the corners of its triangle."""
    face_normal = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area, N = np.linalg.norm(face_normal, axis=1), np.zeros_like(V)
    for corner in F.T:
        np.add.at(N, corner, face_normal)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    F = F[rng.choice(len(F), n, p=area / area.sum())]
    s, t = np.sqrt(rng.random((n, 1))), rng.random((n, 1))
    points, normals = ((1 - s) * A[F[:, 0]] + s * (1 - t) * A[F[:, 1]] + s * t * A[F[:, 2]] for A in (V, N))
    return np.c_[points, normals / np.linalg.norm(normals, axis=1, keepdims=True)]


def mixed_cost(X, Y):
    """Exact transport cost with the ground cost |x - y|^2 + angle(normals)^2, solved with POT."""
    M = np.stack([MIXED(np.broadcast_to(x, Y.shape), Y) for x in X])
    return float(ot.emd2([], [], M, numItermax=1_000_000))


def flow(X, Y, projection, columns, steps, lr, n_projections, seed):
    """Clouds at the given steps: X <- X - lr * n * gradient of the distance, then normals of length 1."""
    X, Y = (torch.as_tensor(Z, dtype=torch.float32) for Z in (X, Y))
    generator, path = torch.Generator().manual_seed(seed), {}
    for k in range(max(steps) + 1):
        if k in steps:
            path[k] = X.double().numpy()
        X = X.detach().requires_grad_(True)
        loss = st.sliced_wasserstein(X[:, :columns], Y[:, :columns], projection=projection,
                                     n_projections=n_projections, rng=generator)
        X = X.detach() - lr * len(X) * torch.autograd.grad(loss, X)[0]
        X[:, 3:] /= X[:, 3:].norm(dim=1, keepdim=True)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="small smoke test")
    ap.add_argument("--meshes", type=Path, default=CACHE, help="folder of the downloaded mesh")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: outputs, or outputs/quick)")
    cfg = ap.parse_args(argv)
    out = cfg.out or HERE / "outputs" / ("quick" if cfg.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    n, seeds, n_picture = (100, 1, 200) if cfg.quick else (1000, 3, 6000)
    steps = (0, 25, 50, 100) if cfg.quick else STEPS
    lr = 0.1 if cfg.quick else LEARNING_RATE
    mesh, results = load_mesh("bunny", cfg.meshes), {}
    for L in (10, 100):
        for name, (projection, columns, _, _) in METHODS.items():
            costs = []
            for seed in range(seeds):
                rng = np.random.default_rng(seed)
                X, Y = sphere(n, rng), sample_with_normals(*mesh, n, rng)
                path = flow(X, Y, projection, columns, steps, lr, L, seed)
                costs.append([mixed_cost(Z, Y) for Z in path.values()])
            results[f"L = {L}, {name}"] = np.mean(costs, 0).tolist()
            print(f"L = {L:3d}  {name:25s}", *(f"{c:8.4f}" for c in np.mean(costs, 0)), flush=True)
    plot_costs(results, steps, out / "costs.png")
    settings = {"n": n, "steps": steps, "learning_rate": lr, "samples": seeds}
    (out / "results.json").write_text(json.dumps({"settings": settings, "cost": results}, indent=1), encoding="utf-8")

    rng = np.random.default_rng(0)
    X, Y = sphere(n_picture, rng), sample_with_normals(*mesh, n_picture, rng)
    shown = steps if cfg.quick else SHOWN
    plot_clouds({name: flow(X, Y, METHODS[name][0], 6, shown, lr, 100, 0) for name in list(METHODS)[:2]},
                out / "sphere_to_bunny.png", cfg.quick)
    return results


def plot_clouds(clouds, path, plain=False):
    """One row per method. The color of a point is the direction of its normal."""
    columns = len(next(iter(clouds.values())))
    fig, axes = plt.subplots(2, columns, figsize=(2.3 * columns, 5.1))
    for row, (method, frames) in zip(axes, clouds.items(), strict=True):
        for ax, (step, Z) in zip(row, frames.items(), strict=True):
            points = Z[:, [0, 2, 1]] * [1, -1, 1]
            low, high = np.quantile(points, [0.002, 0.998], axis=0)
            inside = np.all((points >= low) & (points <= high), 1)
            cloud = render3d.place([points[inside]], turn=0.3)(points[inside])
            render3d.draw(ax, cloud, 0.1 + 0.4 * (Z[inside, 3:] + 1), radius=0.016, size=360, spp=192, plain=plain)
            ax.set_title(f"step {step}", fontsize=16)
        row[0].text(-0.06, 0.5, method, rotation=90, va="center", ha="center", fontsize=13, transform=row[0].transAxes)
    fig.subplots_adjust(0.025, 0, 1, 0.94, 0, 0.1)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_costs(results, steps, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, layout="constrained")
    for ax, L in zip(axes, (10, 100), strict=True):
        for name, (_, _, color, marker) in METHODS.items():
            ax.semilogy(steps, results[f"L = {L}, {name}"], color=color, marker=marker, lw=2.8, ms=8, label=name)
        ax.set_title(f"{L} projections per step", fontsize=15)
        ax.set_xlabel("step", fontsize=14)
        ax.tick_params(labelsize=12)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("exact Wasserstein, mixed cost", fontsize=14)
    axes[1].legend(fontsize=13, loc="upper right")
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
