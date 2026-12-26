# SPDX-License-Identifier: MIT
"""Pictures of sliced transport plans: projections one by one, the sphere, and SROT against Sinkhorn.

A projection projects the points on a line and matches them in order. The matching is also a plan between the original points.
"""

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import ot
import plot_plans as pp
from mpl_toolkits.mplot3d.art3d import Line3DCollection

import sliced_transport as st


def few_points(seed, n=9, m=12):
    """Nine points with different weights, and twelve points on a circle."""
    rng = np.random.default_rng(seed)
    X = rng.normal([-0.8, 0.0], [0.45, 0.6], (n, 2))
    t = np.linspace(0, 2 * np.pi, m, endpoint=False) + rng.uniform(0, 0.3)
    a = rng.uniform(0.5, 1.5, n)
    return X, np.stack([0.9 + 0.7 * np.cos(t), 0.7 * np.sin(t)], 1), a / a.sum(), np.full(m, 1 / m)


def blobs_and_ring(seed, n=60, m=80):
    """Two blobs with 65% and 35% of the mass, and a noisy ring."""
    rng = np.random.default_rng(seed)
    half = n // 2
    X = np.concatenate([rng.normal([-1.0, 0.3], 0.25, (half, 2)), rng.normal([1.0, -0.3], 0.25, (n - half, 2))])
    a = rng.uniform(0.5, 1.5, n)
    a[:half] *= 0.65 / a[:half].sum()
    a[half:] *= 0.35 / a[half:].sum()
    t = rng.uniform(0, 2 * np.pi, m)
    return X, 1.8 * np.stack([np.cos(t), np.sin(t)], 1) + rng.normal(0, 0.06, (m, 2)), a, np.full(m, 1 / m)


def sphere_points(seed, n=40, m=50):
    """Points of a cap, and points along a tilted great circle."""
    rng = np.random.default_rng(seed)
    X = np.array([0.3, 0.3, 0.9]) / np.linalg.norm([0.3, 0.3, 0.9]) + 0.25 * rng.normal(size=(n, 3))
    t = rng.uniform(0, 2 * np.pi, m)[:, None]
    Y = np.cos(t) * [1, 0, 0] + np.sin(t) * [0, np.cos(1.1), np.sin(1.1)] + 0.08 * rng.normal(size=(m, 3))
    return X / np.linalg.norm(X, axis=1, keepdims=True), Y / np.linalg.norm(Y, axis=1, keepdims=True)


def anatomy(seed, path):
    """Three projections with their lines, the average of the three plans, and the exact plan."""
    X, Y, a, b = few_points(seed)
    C = ot.dist(X, Y)
    angles = [10, 70, 130]
    theta = np.stack([np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles))], 1)
    plans = st.solve_line(theta @ X.T, theta @ Y.T, a, b, return_plan=True).plan
    dense = np.asarray(plans.to_dense())
    costs = np.sum(dense * C, axis=(1, 2))
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.4), sharex=True, sharey=True)
    for k, ax in enumerate(axes[:3]):
        pp.draw_projection(ax, X, Y, theta[k], pp.select_slice(plans, k), a, b, point_size=36)
        name = "cheapest projection" if k == np.argmin(costs) else "projection"
        ax.set_title(f"{name}, {angles[k]} degrees\ncost {costs[k]:.2f}", fontsize=10.5)
    others = {"average of the three projections": dense.mean(0), "exact plan": ot.emd(a, b, C)}
    for ax, (name, P) in zip(axes[3:], others.items()):
        pp.draw_plan(ax, X, Y, P, a, b, lw=0.6, lw_max=2.5, alpha_min=0.15, min_mass=0, point_size=36)
        ax.set_title(f"{name}\ncost {np.sum(P * C):.2f}", fontsize=10.5)
    for ax in axes:
        ax.set(xticks=[], yticks=[])
    save(fig, path)
    return {"slices": costs.tolist(), **{name: float(np.sum(P * C)) for name, P in others.items()}}


def srot_and_sinkhorn(quick, seed, path):
    """Average of more and more projections, then SROT and Sinkhorn for the same regularization."""
    X, Y, a, b = blobs_and_ring(seed)
    C = ot.dist(X, Y)
    exact = ot.emd(a, b, C)
    theta = st.SphereIID().sample(500, 2, rng=seed, like=X)
    average = {str(L): pp.plan_stats(st.sliced_plan(X, Y, a, b, theta=theta[:L]), C, exact) for L in (1, 5, 50, 500)}

    def srot(eps):
        return st.sliced_regularized_ot(X, Y, a, b, eps=eps, theta=theta[:50], n_iter=30_000, tol=1e-9,
                                        return_plan=True)[1]

    def sinkhorn(eps):
        return ot.sinkhorn(a, b, C, eps, method="sinkhorn_log", numItermax=50_000, stopThr=1e-9, warn=False)

    grid = np.geomspace(0.002, 0.5, 5 if quick else 12)
    curves = {name: [float((f(r * C.mean()) * C).sum()) for r in grid]
              for name, f in (("Sinkhorn", sinkhorn), ("SROT", srot))}
    shown = {"Sinkhorn": sinkhorn(0.05 * C.mean()), "SROT": srot(0.05 * C.mean()), "exact plan": exact}
    stats = {name: pp.plan_stats(P, C, exact) for name, P in shown.items()}

    fig, axes = plt.subplots(1, 4, figsize=(15, 4.1))
    for ax, (name, P) in zip(axes, shown.items()):
        pp.draw_plan(ax, X, Y, P, a, b, wmax=exact.max(), lw=1.0, min_mass=1e-2)
        ax.set(xticks=[], yticks=[])
        ax.set_title(f"{name}\ncost {stats[name]['cost']:.2f}, {stats[name]['support99']} pairs")
    for (name, curve), color in zip(curves.items(), ("#0072B2", "#D55E00")):
        axes[3].plot(grid, curve, "o-", ms=5, lw=2, color=color, label=name)
    axes[3].axhline(float((exact * C).sum()), color="0.2", ls="--", lw=1.5, label="exact plan")
    axes[3].set(xscale="log", xlabel=r"$\varepsilon$ / mean cost", title="transport cost of the plan")
    axes[3].legend()
    save(fig, path)
    return {"average_of_L_slices": average, "eps_0.05": stats, "eps_over_mean_cost": grid.tolist(),
            "transport_cost": curves}


def arcs(p, q, k=24):
    """Points along the great circles from the rows of p to those of q, shape (len(p), k, 3)."""
    angle = np.arccos(np.clip(np.sum(p * q, 1), -1, 1))[:, None, None]
    t = np.linspace(0, 1, k)[None, :, None]
    return (np.sin((1 - t) * angle) * p[:, None] + np.sin(t * angle) * q[:, None]) / np.sin(np.maximum(angle, 1e-9))


def sphere(seed, path, L=200):
    """One projection, the average of the projections and the exact plan on the sphere."""
    X, Y = sphere_points(seed)
    C = np.arccos(np.clip(X @ Y.T, -1, 1)) ** 2
    circles = st.StiefelIID(2).sample(L, 3, rng=seed + 5, like=X)
    options = {"projection": st.SphereToCircle(), "output": "dense"}
    plans = {"one projection": np.asarray(st.sliced_plan(X, Y, theta=circles[:1], **options)),
             f"average of {L} projections": np.asarray(st.sliced_plan(X, Y, theta=circles, **options)),
             "exact plan": ot.emd([], [], C)}
    fig = plt.figure(figsize=(13, 4.9))
    u, v = np.mgrid[0:2 * np.pi:30j, 0:np.pi:15j]
    t = np.linspace(0, 2 * np.pi, 200)[:, None]
    for k, (name, P) in enumerate(plans.items()):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        ax.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color="0.87", lw=0.4)
        if k == 0:
            ax.plot(*(np.cos(t) * circles[0][:, 0] + np.sin(t) * circles[0][:, 1]).T, color=pp.AXIS_COLOR, lw=1.8)
        i, j = np.nonzero(P > 0.01 * plans["exact plan"].max())
        shade = np.minimum(P[i, j] / plans["exact plan"].max(), 1)
        ax.add_collection3d(Line3DCollection(arcs(X[i], Y[j]), linewidths=1,
                                             colors=[(0.13, 0.13, 0.13, 0.9 * s) for s in shade]))
        ax.scatter(*X.T, color=pp.SOURCE_COLOR, s=14, depthshade=False)
        ax.scatter(*Y.T, color=pp.TARGET_COLOR, s=14, marker="s", depthshade=False)
        ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1))
        ax.set_box_aspect((1, 1, 1), zoom=1.35)
        ax.view_init(elev=25, azim=35)
        ax.set_axis_off()
        ax.set_title(f"{name}\ncost {np.sum(P * C):.2f}", fontsize=12)
    save(fig, path)
    return {name: float(np.sum(P * C)) for name, P in plans.items()}


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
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
    results = {"anatomy": anatomy(cfg.seed, out / "anatomy.png"),
               "blobs_and_ring": srot_and_sinkhorn(cfg.quick, cfg.seed, out / "srot_sinkhorn.png"),
               "sphere": sphere(cfg.seed, out / "sphere.png")}
    results["seconds"] = round(time.perf_counter() - start, 1)
    (out / "plans.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(results, indent=1))
    return results


if __name__ == "__main__":
    main()
