# SPDX-License-Identifier: MIT
"""Sliced Wasserstein barycenters and displacement-like interpolation (sliced_transport example).

Five experiments, all with p = 2. The barycenters come from ``st.sliced_wasserstein_barycenter``.

1. ``shapes``  2D shape barycenters on a grid of bilinear weights between four corner shapes
               (ring, square, heart, star). The points Z (n, 2) minimize sum_k w_k SW_2^2(Z, X_k).
               The same minimization written as a torch loop (``barycenter_flow``) records the loss curve.
2. ``interp``  Displacement interpolation between two shapes, two ways:
               McCann interpolant of the exact OT map (``ot.emd``, the reference),
               and the SW barycenter with weights (1 - t, t) (started at the source).
               Reported: exact W_2 to the McCann interpolant.
3. ``clouds``  3D point clouds: barycenters along a path sphere -> torus -> cube surface.
4. ``1d``      Exact 1D Wasserstein barycenters from quantile functions,
               Q_bar(t) = sum_k w_k Q_k(t)  (``sliced_transport.quantile``), checked against the
               closed form for Gaussians and against the sliced barycenter (SW = W in 1D).
5. ``fair``    Equal weights against ``fair=True``: distances from the barycenter to each shape.

Run ``python barycenters.py --help``; ``--quick`` is a short smoke test.
Outputs go to ``outputs/`` (``outputs/quick/`` with ``--quick``) or ``--out``.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.append(str(HERE.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ot
import render3d
import torch
from matplotlib.colors import to_rgba_array
from matplotlib.path import Path as MplPath

import sliced_transport as st

SOURCE_COLOR = "#0072B2"
TARGET_COLOR = "#D55E00"
ACCENT_COLOR = "#009E73"
OTHER_COLOR = "#CC79A7"
YELLOW = "#E69F00"
BARY_COLOR = "#2F4358"


def sample_directions(L, d, gen, like):
    """L uniform directions (L, d) on the device of ``like`` (library sampler, torch Generator)."""
    return st.SphereIID().sample(L, d, rng=gen, like=like)


def sw2_squared(Z, X, theta):
    """SW_2^2(Z, X) on the given directions (differentiable in Z)."""
    return st.sliced_cost(Z, X, theta=theta)


def sw_barycenter(Xs, weights=None, *, fair=False, init=None, steps=300, L=128, seed=0):
    """Sliced Wasserstein barycenter of the clouds Xs (library function)."""
    return st.sliced_wasserstein_barycenter(Xs, weights=weights, fair=fair, init=init, n_iter=steps,
                                            n_projections=L, rng=seed)


def _rejection(inside, n, rng, box=1.0):
    out = []
    while sum(len(o) for o in out) < n:
        P = rng.uniform(-box, box, (4 * n, 2))
        out.append(P[inside(P)])
    return np.concatenate(out)[:n]


def ring(n, rng):
    return _rejection(lambda P: (np.hypot(*P.T) <= 1.0) & (np.hypot(*P.T) >= 0.55), n, rng)


def square(n, rng):
    return rng.uniform(-0.8, 0.8, (n, 2))


def heart(n, rng):
    def inside(P):
        x, y = 1.25 * P[:, 0], 1.25 * P[:, 1] + 0.1
        return (x ** 2 + y ** 2 - 1) ** 3 - x ** 2 * y ** 3 <= 0
    return _rejection(inside, n, rng)


def star(n, rng, k=5, inner=0.42):
    ang = np.pi / 2 + np.arange(2 * k) * np.pi / k
    rad = np.where(np.arange(2 * k) % 2 == 0, 1.0, inner)
    path = MplPath(np.stack([rad * np.cos(ang), rad * np.sin(ang)], 1))
    return _rejection(path.contains_points, n, rng)


SHAPES_2D = {"ring": ring, "square": square, "heart": heart, "star": star}


def sphere_surface(n, rng):
    g = rng.standard_normal((n, 3))
    return g / np.linalg.norm(g, axis=1, keepdims=True)


def torus_surface(n, rng, R=0.8, r=0.3):
    u = rng.uniform(0, 2 * np.pi, 3 * n)
    v = rng.uniform(0, 2 * np.pi, 3 * n)
    keep = rng.uniform(0, R + r, 3 * n) < R + r * np.cos(v)
    u, v = u[keep][:n], v[keep][:n]
    return np.stack([(R + r * np.cos(v)) * np.cos(u), (R + r * np.cos(v)) * np.sin(u), r * np.sin(v)], 1)


def cube_surface(n, rng, h=0.7):
    P = rng.uniform(-h, h, (n, 3))
    axis = rng.integers(0, 3, n)
    P[np.arange(n), axis] = h * rng.choice([-1.0, 1.0], n)
    return P


SHAPES_3D = {"sphere": sphere_surface, "torus": torus_surface, "cube": cube_surface}


def make_shape(name, n, seed):
    gen = {**SHAPES_2D, **SHAPES_3D}[name]
    salt = sorted({**SHAPES_2D, **SHAPES_3D}).index(name)
    return gen(n, np.random.default_rng([seed, salt])).astype(np.float32)


def lr_schedule(it, steps, lr):
    """Constant lr for the first half, then cosine decay to lr / 10 (damps the projection noise)."""
    if it < steps // 2:
        return lr
    s = (it - steps // 2) / max(1, steps - steps // 2)
    return lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * s)))


def barycenter_flow(Xs, weights, Z0, steps, L, seed, lr=1.0, record=None):
    """Gradient flow of sum_k w_k SW_2^2(Z, X_k) from Z0; shared directions across k at every step.

    ``sw_barycenter`` solves the same problem. This loop also gives the loss.
    ``record`` (optional list) receives the loss of each step.
    """
    Z = Z0.clone().requires_grad_(True)
    n = Z.shape[0]
    gen = torch.Generator(device=Z.device).manual_seed(seed)
    wk = [(float(w), X) for w, X in zip(weights, Xs) if w > 0]
    for it in range(steps):
        theta = sample_directions(L, Z.shape[1], gen, Z)
        loss = sum(w * sw2_squared(Z, X, theta) for w, X in wk)
        (g,) = torch.autograd.grad(loss, Z)
        with torch.no_grad():
            Z -= lr_schedule(it, steps, lr) * (n / 2) * g
        if record is not None:
            record.append(float(loss))
    return Z.detach()


def w2_exact(A, B):
    """Exact W_2 between two uniform point clouds (ot.emd2 on the squared Euclidean cost)."""
    A, B = np.asarray(A, np.float64), np.asarray(B, np.float64)
    return float(np.sqrt(max(ot.emd2([], [], ot.dist(A, B), numItermax=2_000_000), 0.0)))


def bilinear_weights(gx, gy):
    """Weights of the four corners (top-left, top-right, bottom-left, bottom-right) at grid (gx, gy) in [0, 1]^2."""
    return np.array([(1 - gx) * (1 - gy), gx * (1 - gy), (1 - gx) * gy, gx * gy])


def exp_shapes(args, dev):
    corners = ["ring", "square", "heart", "star"]
    Xs = [torch.tensor(make_shape(c, args.n, args.seed), device=dev) for c in corners]
    theta = sample_directions(1000, 2, torch.Generator(device=dev).manual_seed(0), Xs[0])
    G = args.grid
    cells, res = {}, []
    for r in range(G):
        for c in range(G):
            w = bilinear_weights(c / (G - 1), r / (G - 1))
            corner = np.flatnonzero(np.isclose(w, 1.0))
            if corner.size:
                Z = Xs[corner[0]]
            else:
                Z = sw_barycenter(Xs, w, steps=args.steps, L=args.L, seed=args.seed + 7 * r + c)
            cells[(r, c)] = Z.cpu().numpy()
            loss = float(sum(wk * sw2_squared(Z, X, theta) for wk, X in zip(w, Xs)))
            res.append({"row": r, "col": c, "weights": w.round(4).tolist(), "objective": loss})
    return cells, corners, res


def exp_interp(args, dev):
    """McCann interpolant and SW barycenter between heart and star."""
    X = make_shape("heart", args.n, args.seed)
    Y = make_shape("star", args.n, args.seed)
    plan = ot.emd([], [], ot.dist(X.astype(np.float64), Y.astype(np.float64)), numItermax=2_000_000)
    TY = args.n * plan @ Y
    Xt, Yt = torch.tensor(X, device=dev), torch.tensor(Y, device=dev)
    rows, frames = [], {"mccann": [], "sw-bary": []}
    for k, t in enumerate(args.ts):
        mc = (1 - t) * X + t * TY
        if t == 0:
            sb = X
        elif t == 1:
            sb = Y
        else:
            sb = sw_barycenter([Xt, Yt], [1 - t, t], init=Xt, steps=args.steps, L=args.L,
                               seed=args.seed + 1000 + k).cpu().numpy()
        for name, Z in (("mccann", mc), ("sw-bary", sb)):
            frames[name].append(Z)
        rows.append({"t": t, "W2(sw-bary, mccann)": w2_exact(sb, mc), "W2(mccann, source)": w2_exact(mc, X)})
    return frames, rows


def exp_clouds(args, dev):
    names = ["sphere", "torus", "cube"]
    Xs = [torch.tensor(make_shape(c, args.n3d, args.seed), device=dev) for c in names]
    ts = np.linspace(0, 2, args.n_path)
    frames, rows = [], []
    for k, s in enumerate(ts):
        w = np.array([max(0.0, 1 - s), 1 - abs(1 - s), max(0.0, s - 1)])
        corner = np.flatnonzero(np.isclose(w, 1.0))
        if corner.size:
            Z = Xs[corner[0]]
        else:
            Z0 = Xs[0] if s <= 1 else Xs[1]
            Z = sw_barycenter(Xs, w, init=Z0, steps=args.steps, L=args.L, seed=args.seed + 2000 + k)
        frames.append((w, Z.cpu().numpy()))
        rows.append({"weights": w.round(3).tolist(),
                     **{f"W2 to {nm}": w2_exact(Z.cpu().numpy()[:1000], X.cpu().numpy()[:1000])
                        for nm, X in zip(names, Xs)}})
    return frames, names, rows


def exp_fair(args, dev):
    """Distances from the barycenter of the four shapes to each of them, with equal weights and with fair=True."""
    names = ["ring", "square", "heart", "star"]
    Xs = [torch.tensor(make_shape(c, args.n, args.seed), device=dev) for c in names]
    theta = sample_directions(1000, 2, torch.Generator(device=dev).manual_seed(0), Xs[0])
    clouds, rows = {}, []
    for label, fair in (("equal weights", False), ("fair=True", True)):
        Z = sw_barycenter(Xs, fair=fair, steps=args.steps, L=args.L, seed=args.seed + 3000)
        clouds[label] = Z.cpu().numpy()
        rows.append({"method": label, **{c: float(sw2_squared(Z, X, theta)) ** 0.5 for c, X in zip(names, Xs)}})
    return clouds, names, rows


def one_d_distributions(n, seed):
    rng = np.random.default_rng([seed, 1234])
    return {
        "N(-3, 0.5^2)": rng.normal(-3.0, 0.5, n),
        "bimodal": np.where(rng.uniform(size=n) < 0.5, rng.normal(-1.0, 0.3, n), rng.normal(2.0, 0.3, n)),
        "U(2, 5)": rng.uniform(2.0, 5.0, n),
        "1 + Exp(1)": 1.0 + rng.exponential(1.0, n),
    }


def exp_1d(args, dev):
    dists = one_d_distributions(args.n1d, args.seed)
    T = args.n1d
    t = torch.tensor((np.arange(T) + 0.5) / T, dtype=torch.float64, device=dev)
    Q = {k: st.quantile(torch.tensor(v, device=dev), t) for k, v in dists.items()}
    rng = np.random.default_rng([args.seed, 5])
    g1, g2 = rng.normal(-2.0, 0.5, args.n1d), rng.normal(3.0, 1.5, args.n1d)
    q1, q2 = (st.quantile(torch.tensor(g, device=dev), t) for g in (g1, g2))
    checks = []
    for w in (0.25, 0.5, 0.75):
        qb = ((1 - w) * q1 + w * q2).cpu().numpy()
        checks.append({"w": w, "mean": float(qb.mean()), "mean (closed form)": (1 - w) * -2.0 + w * 3.0,
                       "std": float(qb.std()), "std (closed form)": (1 - w) * 0.5 + w * 1.5})
    names = list(dists)
    w4 = np.full(4, 0.25)
    qbar = sum(wk * Q[k] for wk, k in zip(w4, names))
    Xs = [torch.tensor(dists[k][:args.n_flow1d, None], device=dev) for k in names]
    Z0 = torch.zeros(args.n_flow1d, 1, dtype=torch.float64, device=dev) + torch.linspace(
        -0.1, 0.1, args.n_flow1d, dtype=torch.float64, device=dev)[:, None]
    Z = sw_barycenter(Xs, w4, init=Z0, steps=args.steps_1d, L=1, seed=args.seed)
    flow = Z.cpu().numpy()[:, 0]
    qb_np = qbar.cpu().numpy()
    ts = torch.tensor((np.arange(args.n_flow1d) + 0.5) / args.n_flow1d, dtype=torch.float64, device=dev)
    q_small = sum(wk * st.quantile(X[:, 0], ts) for wk, X in zip(w4, Xs)).cpu().numpy()
    flow_vs_quantile = w2_1d(flow, q_small)
    interp = {s: ((1 - s) * Q["bimodal"] + s * Q["U(2, 5)"]).cpu().numpy() for s in args.ts}
    return {"dists": dists, "qbar": qb_np, "flow": flow, "interp": interp, "checks": checks,
            "flow_vs_quantile_W2": flow_vs_quantile}


def w2_1d(x, y):
    """W_2 between two 1D empirical measures (POT's closed-form 1D solver)."""
    return float(np.sqrt(ot.wasserstein_1d(np.asarray(x, np.float64), np.asarray(y, np.float64), p=2)))


def _style2d(ax, lim=1.15):
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def plot_shape_grid(cells, corners, G, path):
    fig, axes = plt.subplots(G, G, figsize=(1.9 * G, 1.9 * G))
    corner_pos = {(0, 0): 0, (0, G - 1): 1, (G - 1, 0): 2, (G - 1, G - 1): 3}
    for (r, c), Z in cells.items():
        ax = axes[r, c]
        k = corner_pos.get((r, c))
        color = BARY_COLOR if k is None else TARGET_COLOR
        ax.scatter(Z[:, 0], Z[:, 1], s=1.2, c=color, lw=0)
        if k is not None:
            ax.set_title(corners[k], fontsize=11, color=color)
        _style2d(ax)
    fig.suptitle(r"$\mathrm{SW}_2$ barycenters with bilinear weights of the four corner shapes", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_interp(frames, ts, rows, path):
    names = [("mccann", "exact OT map"), ("sw-bary", "sliced barycenter")]
    fig, axes = plt.subplots(len(names), len(ts), figsize=(1.9 * len(ts), 2.1 * len(names)))
    for i, (key, title) in enumerate(names):
        for j, t in enumerate(ts):
            ax = axes[i, j]
            Z = frames[key][j]
            col = SOURCE_COLOR if t == 0 else TARGET_COLOR if t == 1 else BARY_COLOR
            ax.scatter(Z[:, 0], Z[:, 1], s=1.2, c=col, lw=0)
            _style2d(ax)
            if i == 0:
                ax.set_title(f"$t = {t:g}$", fontsize=11)
            if 0 < t < 1 and key != "mccann":
                w = rows[j][f"W2({key}, mccann)"]
                ax.text(0.03, 0.03, f"$W_2$ to McCann {w:.3f}", transform=ax.transAxes, fontsize=9)
        axes[i, 0].set_ylabel(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_clouds(frames, names, path, plain=False):
    fig = plt.figure(figsize=(2 * len(frames), 2.7))
    place = render3d.place([Z for _, Z in frames])
    for k, (w, Z) in enumerate(frames):
        ax = fig.add_subplot(1, len(frames), k + 1)
        color = np.asarray(w) @ to_rgba_array([TARGET_COLOR, "#0072B2", "#009E73"])
        render3d.draw(ax, place(Z), color, radius=0.018, window=(0.1, 0.96, 0.04, 0.86), plain=plain)
        ax.set_title("$w = ($" + ", ".join(f"{x:.2f}" for x in w) + "$)$", fontsize=9)
    fig.suptitle(r" $\to$ ".join(names) + r": 3D $\mathrm{SW}_2$ barycenters along a path of weights", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_fair(clouds, names, rows, path):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1, 1, 1.5]})
    colors = [BARY_COLOR, ACCENT_COLOR]
    for ax, (label, Z), col in zip(axes, clouds.items(), colors):
        ax.scatter(Z[:, 0], Z[:, 1], s=1.5, c=col, lw=0)
        ax.set_title(label, fontsize=12)
        _style2d(ax)
    x = np.arange(len(names))
    for k, (row, col) in enumerate(zip(rows, colors)):
        axes[2].bar(x + 0.4 * k - 0.2, [row[c] for c in names], 0.36, color=col, label=row["method"])
    axes[2].set_xticks(x, names)
    axes[2].set_ylabel("SW to the barycenter")
    axes[2].set_ylim(0, 1.3 * max(row[c] for row in rows for c in names))
    axes[2].legend(fontsize=10, ncols=2, frameon=False, loc="upper center")
    axes[2].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _histogram(x, low, high, bins=80):
    """Centers of the bins and density of the values x."""
    hist, edges = np.histogram(x, bins=bins, range=(low, high), density=True)
    return 0.5 * (edges[1:] + edges[:-1]), hist


def plot_1d(res, ts, path):
    """Left: the four distributions, and their two averages. Right: one row per t of the interpolation."""
    with plt.rc_context({"font.size": 13, "axes.titlesize": 14, "legend.fontsize": 12}):
        fig = plt.figure(figsize=(10, 7.6))
        grid = fig.add_gridspec(2, 2, width_ratios=(1.25, 1))
        inputs, averages, ridge = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[:, 1])
        colors = [SOURCE_COLOR, TARGET_COLOR, ACCENT_COLOR, OTHER_COLOR]
        for (name, x), col in zip(res["dists"].items(), colors):
            mid, hist = _histogram(x, -5, 6)
            inputs.fill_between(mid, hist, color=col, alpha=0.2, lw=0)
            inputs.plot(mid, hist, color=col, lw=2.6, label=name.replace("0.5^2", "$0.5^2$"))
        inputs.set(title="four distributions", ylabel="density", ylim=(0, 1.35))
        mixture = np.concatenate(list(res["dists"].values()))
        averages.fill_between(*_histogram(mixture, -5, 6), color="0.8", lw=0, label="mixture (average of the densities)")
        averages.plot(*_histogram(res["qbar"], -5, 6), color=SOURCE_COLOR, lw=7, label="$W_2$ barycenter")
        averages.plot(*_histogram(res["flow"], -5, 6), color=YELLOW, lw=2.4, ls="--", label="sliced barycenter")
        averages.set(title="their averages", ylabel="density", ylim=(0, 1.0))
        inputs.legend(ncols=2, loc="upper center", frameon=False)
        averages.legend(loc="upper center", frameon=False)
        for k, t in enumerate(ts):
            col = SOURCE_COLOR if t == 0 else TARGET_COLOR if t == 1 else BARY_COLOR
            mid, hist = _histogram(res["interp"][t], -2.5, 5.5)
            off = -0.9 * k
            ridge.fill_between(mid, off, off + hist, color=col, alpha=0.25, lw=0)
            ridge.plot(mid, off + hist, color=col, lw=2.6)
            ridge.text(-4.5, off + 0.1, f"$t = {t:g}$", fontsize=13)
        ridge.set(yticks=[], xlim=(-4.7, 5.8), title="from bimodal to uniform:\n$(1-t) Q_0 + t Q_1$")
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)


def plot_loss(curves, path):
    with plt.rc_context({"font.size": 13, "legend.fontsize": 13}):
        fig, ax = plt.subplots(figsize=(9, 4.8))
        for (label, (c, col)), lw in zip(curves.items(), (2.2, 3)):
            ax.semilogy(c, color=col, label=label, lw=lw)
        ax.set_yticks([0.01, 0.02, 0.04], ["0.01", "0.02", "0.04"])
        ax.minorticks_off()
        ax.set_xlabel("flow step")
        ax.set_ylabel(r"$\sum_k w_k \mathrm{SW}_2^2$ (new projections)")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--quick", action="store_true", help="smoke test")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--n", type=int, default=1500, help="points per 2D shape / barycenter")
    p.add_argument("--n3d", type=int, default=3000, help="points per 3D cloud")
    p.add_argument("--grid", type=int, default=5, help="G x G grid of 2D barycenters")
    p.add_argument("--n-path", type=int, default=7, help="3D barycenters along the path")
    p.add_argument("--steps", type=int, default=300, help="flow steps per barycenter")
    p.add_argument("--L", type=int, default=128, help="directions per flow step")
    p.add_argument("--lr", type=float, default=1.0, help="step of the loop behind the loss curve")
    p.add_argument("--ts", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    p.add_argument("--n1d", type=int, default=20000, help="samples per 1D distribution")
    p.add_argument("--n-flow1d", type=int, default=2000)
    p.add_argument("--steps-1d", type=int, default=3)
    p.add_argument("--experiments", nargs="+", default=["shapes", "interp", "clouds", "1d", "fair"],
                   choices=["shapes", "interp", "clouds", "1d", "fair"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)
    if args.quick:
        args.n, args.n3d, args.grid, args.n_path, args.steps, args.L = 500, 800, 3, 3, 80, 64
        args.n1d, args.n_flow1d = 4000, 500
    if args.out is None:
        args.out = HERE / "outputs" / ("quick" if args.quick else "")
    return args


def write_table(results, path):
    lines = []
    if "interp" in results:
        lines += ["### Interpolation heart -> star: exact W_2 to the McCann interpolant", "",
                  "| t | W2(McCann_t, source) | SW barycenter |", "|---|---|---|"]
        for r in results["interp"]:
            lines.append(f"| {r['t']:g} | {r['W2(mccann, source)']:.3f} | {r['W2(sw-bary, mccann)']:.3f} |")
        lines += ["", f"Subsample floor (W2 between two independent {results['floor_n']}-point samples of the "
                  f"star): {results['floor']:.3f}", ""]
    if "clouds" in results:
        lines += ["### 3D path sphere -> torus -> cube (exact W_2 on 1000-point subsamples)", "",
                  "| weights | W2 to sphere | W2 to torus | W2 to cube |", "|---|---|---|---|"]
        for r in results["clouds"]:
            lines.append(f"| {r['weights']} | {r['W2 to sphere']:.3f} | {r['W2 to torus']:.3f} | "
                         f"{r['W2 to cube']:.3f} |")
        lines.append("")
    if "1d" in results:
        lines += ["### 1D: quantile barycenter of N(-2, 0.5^2) and N(3, 1.5^2) vs closed form", "",
                  "| w | mean | closed form | std | closed form |", "|---|---|---|---|---|"]
        for r in results["1d"]["checks"]:
            lines.append(f"| {r['w']:g} | {r['mean']:.4f} | {r['mean (closed form)']:.4f} | {r['std']:.4f} | "
                         f"{r['std (closed form)']:.4f} |")
        lines += ["", f"1D sliced barycenter vs quantile barycenter (4 distributions): W_2 = "
                  f"{results['1d']['flow_vs_quantile_W2']:.2e}", ""]
    if "fair" in results:
        names = list(results["fair"][0])[1:]
        lines += ["### SW from the barycenter to each shape", "",
                  "| barycenter | " + " | ".join(names) + " | mean | largest |", "|---" * (len(names) + 3) + "|"]
        for r in results["fair"]:
            d = [r[c] for c in names]
            lines.append(f"| {r['method']} | " + " | ".join(f"{x:.3f}" for x in [*d, np.mean(d), max(d)]) + " |")
        lines.append("")
    text = "\n".join(lines)
    path.write_text(text, encoding="utf-8")
    return text


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    t0 = time.perf_counter()
    results, timings = {}, {}
    if "shapes" in args.experiments:
        t1 = time.perf_counter()
        cells, corners, res = exp_shapes(args, dev)
        plot_shape_grid(cells, corners, args.grid, args.out / "shape_barycenters.png")
        results["shapes"] = res
        timings["shapes"] = time.perf_counter() - t1
        print(f"shapes: {args.grid}x{args.grid} grid in {timings['shapes']:.1f} s", flush=True)
        Xs = [torch.tensor(make_shape(c, args.n, args.seed), device=dev) for c in corners]
        Z0 = torch.tensor(np.random.default_rng([args.seed, 99]).normal(0, 0.3, (args.n, 2)).astype(np.float32),
                          device=dev)
        curves = {}
        for L, col in ((16, SOURCE_COLOR), (args.L, TARGET_COLOR)):
            rec = []
            barycenter_flow(Xs, np.full(4, 0.25), Z0, args.steps, L, args.seed, args.lr, record=rec)
            curves[f"L = {L}"] = (rec, col)
        plot_loss(curves, args.out / "flow_loss.png")
    if "interp" in args.experiments:
        t1 = time.perf_counter()
        frames, rows = exp_interp(args, dev)
        plot_interp(frames, args.ts, rows, args.out / "interpolation_heart_star.png")
        results["interp"] = rows
        star2 = star(args.n, np.random.default_rng([args.seed, 4242])).astype(np.float32)
        results["floor"], results["floor_n"] = w2_exact(make_shape("star", args.n, args.seed), star2), args.n
        timings["interp"] = time.perf_counter() - t1
        print(f"interp: {timings['interp']:.1f} s", flush=True)
    if "clouds" in args.experiments:
        t1 = time.perf_counter()
        frames, names, rows = exp_clouds(args, dev)
        plot_clouds(frames, names, args.out / "clouds_3d.png", args.quick)
        results["clouds"] = rows
        timings["clouds"] = time.perf_counter() - t1
        print(f"clouds: {timings['clouds']:.1f} s", flush=True)
    if "1d" in args.experiments:
        t1 = time.perf_counter()
        r1 = exp_1d(args, dev)
        plot_1d(r1, args.ts, args.out / "barycenters_1d.png")
        results["1d"] = {"checks": r1["checks"], "flow_vs_quantile_W2": r1["flow_vs_quantile_W2"]}
        timings["1d"] = time.perf_counter() - t1
    if "fair" in args.experiments:
        t1 = time.perf_counter()
        clouds, names, rows = exp_fair(args, dev)
        plot_fair(clouds, names, rows, args.out / "fair_barycenter.png")
        results["fair"] = rows
        timings["fair"] = time.perf_counter() - t1
    table = write_table(results, args.out / "results.md")
    runtime = time.perf_counter() - t0
    config = {k: v for k, v in vars(args).items() if k != "out"}
    with open(args.out / "results.json", "w", encoding="utf-8") as f:
        json.dump({"config": config, "runtime_s": runtime, "timings_s": timings, "results": results,
                   "versions": {"sliced_transport": st.__version__, "ot": ot.__version__, "torch": torch.__version__}},
                  f, indent=1)
    print(table)
    print(f"total {runtime:.1f} s -> {args.out}")
    return results


if __name__ == "__main__":
    main()
