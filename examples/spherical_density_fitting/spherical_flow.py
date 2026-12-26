# SPDX-License-Identifier: MIT
"""Spherical sliced Wasserstein gradient flow on S^2 (sliced_transport example).

Particles Z (n, 3) on the unit sphere are fitted to a synthetic "earth-like"
directional dataset Y (a mixture of von Mises-Fisher "continents" of various
concentrations plus a "mountain ridge" along a great-circle arc) by Riemannian
gradient descent on the spherical sliced Wasserstein cost (Bonet et al. 2023)

    SSW_2^2(Z, Y) = mean_l W_2^2(P^{U_l} # Z, P^{U_l} # Y)   on the circle,

with ``projection=SphereToCircle()`` (great circles spanned by frames U_l in V_{3,2})
and the exact circle solver. Each step draws fresh frames, takes the Euclidean
gradient g, projects it to the tangent space (g - <g, z> z) and moves along the
geodesic (exponential map), with the step angle capped at ``--max-angle``.

Direction samplers compared (all L frames per step):
  iid            StiefelIID(2)
  spiral-rot     StiefelQMC(randomize="rotation")                       (spiral normals, random rotation)
  coulomb-rot    StiefelQMC(normals=FixedQMC("coulomb"), randomize="rotation")   (shipped Coulomb set)
  coulomb-fixed  StiefelQMC(normals=FixedQMC("coulomb"))                (deterministic: same circles every step)

Progress: exact geodesic W_2 (``ot.emd2`` with cost arccos(<z, y>)^2) between
ALL particles and the target sample they are fitted to (n == m, so 0 is
reachable and the residual measures the projection noise of each sampler), the same
W_2 against an independent held-out target sample (generalization, bounded below
by sampling noise), and SSW_2 estimated with many (L = 1024) randomized Coulomb
great circles.

Run ``python spherical_flow.py --help``; ``--quick`` is a < 30 s smoke test.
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

import sliced_transport as st

SOURCE_COLOR = "#0072B2"
TARGET_COLOR = "#D55E00"
ACCENT_COLOR = "#009E73"
YELLOW = "#E69F00"
SAMPLER_LINES = {"iid": dict(color=SOURCE_COLOR, marker="o", lw=9, ms=13),
                 "spiral-rot": dict(color=YELLOW, marker="s", lw=4.5, ms=8),
                 "coulomb-rot": dict(color=ACCENT_COLOR, marker="^", lw=2.2, ms=5, ls="--"),
                 "coulomb-fixed": dict(color=TARGET_COLOR, marker="D", lw=2.8, ms=7)}


def make_sampler(name):
    """Frame samplers (theta of shape (L, 3, 2)) for the spherical projection."""
    return {
        "iid": lambda: st.StiefelIID(2),
        "spiral-rot": lambda: st.StiefelQMC(randomize="rotation"),
        "coulomb-rot": lambda: st.StiefelQMC(normals=st.FixedQMC("coulomb"), randomize="rotation"),
        "coulomb-fixed": lambda: st.StiefelQMC(normals=st.FixedQMC("coulomb")),
    }[name]()


def ssw2_squared(Z, Y, sampler, L, gen):
    """Spherical sliced W_2^2 (circle coordinates in [0, 1), period 1), fresh frames from ``sampler``."""
    return st.sliced_cost(Z, Y, projection=st.SphereToCircle(), sampler=sampler, n_projections=L, rng=gen)


SAMPLERS = ["iid", "spiral-rot", "coulomb-rot", "coulomb-fixed"]
LABELS = {"iid": "random circles", "spiral-rot": "spiral circles, rotated",
          "coulomb-rot": "Coulomb circles, rotated", "coulomb-fixed": "Coulomb circles, fixed"}


def sample_vmf(mu, kappa, n, rng):
    """n samples of the von Mises-Fisher distribution on S^2 (Wood 1994, exact in 3D)."""
    mu = np.asarray(mu, float) / np.linalg.norm(mu)
    u = rng.uniform(size=n)
    w = 1.0 + np.log(u + (1.0 - u) * np.exp(-2.0 * kappa)) / kappa
    v = rng.standard_normal((n, 3))
    v -= (v @ mu)[:, None] * mu
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return w[:, None] * mu + np.sqrt(np.clip(1.0 - w ** 2, 0.0, None))[:, None] * v


def lonlat_to_xyz(lon_deg, lat_deg):
    lon, lat = np.deg2rad(lon_deg), np.deg2rad(lat_deg)
    return np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def xyz_to_lonlat(X):
    """(n, 3) -> longitude, latitude in radians (Mollweide axes)."""
    return np.arctan2(X[:, 1], X[:, 0]), np.arcsin(np.clip(X[:, 2], -1.0, 1.0))


CONTINENTS = [(-100, 45, 12, 0.20), (-60, -15, 18, 0.13), (20, 5, 9, 0.22), (90, 50, 10, 0.17),
              (135, -25, 30, 0.08), (0, -80, 60, 0.05)]
RIDGE = dict(start=(-30, 60), end=(60, 10), width=0.04, weight=0.15)


def ridge(n, rng, start, end, width):
    """Points along the great-circle arc start -> end (lon/lat degrees), Gaussian jitter of ``width`` rad."""
    a, b = lonlat_to_xyz(*start), lonlat_to_xyz(*end)
    omega = np.arccos(np.clip(a @ b, -1, 1))
    t = rng.uniform(0, 1, n)[:, None]
    P = (np.sin((1 - t) * omega) * a + np.sin(t * omega) * b) / np.sin(omega)
    P = P + width * rng.standard_normal((n, 3))
    return P / np.linalg.norm(P, axis=1, keepdims=True)


def earth_like(n, rng):
    """Mixture of vMF continents + a ridge; exactly n points, shuffled."""
    weights = np.array([c[3] for c in CONTINENTS] + [RIDGE["weight"]])
    counts = rng.multinomial(n, weights / weights.sum())
    parts = [sample_vmf(lonlat_to_xyz(lon, lat), kappa, k, rng)
             for (lon, lat, kappa, _), k in zip(CONTINENTS, counts[:-1])]
    parts.append(ridge(counts[-1], rng, RIDGE["start"], RIDGE["end"], RIDGE["width"]))
    X = np.concatenate(parts)
    return X[rng.permutation(n)]


def uniform_sphere(n, rng):
    g = rng.standard_normal((n, 3))
    return g / np.linalg.norm(g, axis=1, keepdims=True)


def exp_map(Z, V):
    """Geodesic step from z along tangent v: cos|v| z + sin|v| v / |v|."""
    nv = V.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return torch.cos(nv) * Z + torch.sin(nv) * V / nv


def riemannian_step(Z, g, lr, max_angle):
    """Tangent projection of the Euclidean gradient, capped step angle, exponential map, renormalization."""
    rg = g - (g * Z).sum(1, keepdim=True) * Z
    V = -lr * rg
    nv = V.norm(dim=1, keepdim=True)
    V = V * torch.clamp(max_angle / nv.clamp_min(1e-12), max=1.0)
    Z = exp_map(Z, V)
    return Z / Z.norm(dim=1, keepdim=True)


def lr_schedule(it, steps, lr):
    """Constant lr for the first half, then cosine decay to lr / 10 (damps the projection noise)."""
    if it < steps // 2:
        return lr
    s = (it - steps // 2) / max(1, steps - steps // 2)
    return lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * s)))


def geodesic_w2(A, B):
    """Exact W_2 on S^2 with the geodesic cost (ot.emd2), uniform weights."""
    A, B = np.asarray(A, np.float64), np.asarray(B, np.float64)
    M = np.arccos(np.clip(A @ B.T, -1.0, 1.0)) ** 2
    return float(np.sqrt(max(ot.emd2([], [], M, numItermax=2_000_000), 0.0)))


class Evaluator:
    """Geodesic W_2 of all particles to the target and to a held-out sample, and a many-projection SSW_2 to the
    target."""

    def __init__(self, Y_fit, Y_eval, L_eval, seed, device):
        self.Y_fit, self.Y_eval = Y_fit.astype(np.float64), Y_eval.astype(np.float64)
        self.Y_t = torch.tensor(Y_fit, device=device)
        self.L_eval = L_eval
        self.sampler = make_sampler("coulomb-rot")
        self.seed = seed

    def __call__(self, Z):
        Zn = Z.detach().cpu().numpy().astype(np.float64)
        gen = torch.Generator(device=Z.device).manual_seed(self.seed + 5)
        ssw = float(ssw2_squared(Z.detach().to(self.Y_t.dtype), self.Y_t, self.sampler, self.L_eval, gen)) ** 0.5
        return {"W2_fit": geodesic_w2(Zn, self.Y_fit), "W2_heldout": geodesic_w2(Zn, self.Y_eval), "SSW2": ssw}


def run_flow(name, Z0, Y, args, evaluator, eval_at):
    """Flow with one sampler; returns final particles, history rows and seconds spent in steps."""
    dev = Y.device
    Z = Z0.clone()
    sampler = make_sampler(name)
    gen = torch.Generator(device=dev).manual_seed(args.seed + 11)
    hist, t_steps = [], 0.0
    hist.append({"step": 0, **evaluator(Z)})
    scale = args.n * (2 * np.pi) ** 2 / 2
    for it in range(1, args.steps + 1):
        _sync(dev)
        t0 = time.perf_counter()
        Zg = Z.clone().requires_grad_(True)
        loss = ssw2_squared(Zg, Y, sampler, args.L, gen)
        (g,) = torch.autograd.grad(loss, Zg)
        Z = riemannian_step(Z, scale * g, lr_schedule(it - 1, args.steps, args.lr), args.max_angle)
        _sync(dev)
        t_steps += time.perf_counter() - t0
        if it in eval_at:
            hist.append({"step": it, **evaluator(Z)})
    return Z, hist, t_steps


def _sync(dev):
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()


def estimator_spread(Z0, Y, L, reps, seed):
    """Std / mean of SSW_2^2 estimates over ``reps`` independent draws, per sampler (variance study)."""
    out = {}
    for name in SAMPLERS:
        gen = torch.Generator(device=Y.device).manual_seed(seed + 3)
        vals = np.array([float(ssw2_squared(Z0, Y, make_sampler(name), L, gen)) for _ in range(reps)])
        out[name] = {"mean": float(vals.mean()), "rel_std": float(vals.std() / vals.mean())}
    return out


def plot_spheres(Y, Z0, finals, path, plain=False):
    panels = [("target", Y, TARGET_COLOR), ("start", Z0, SOURCE_COLOR)]
    panels += [(LABELS[k], v, SOURCE_COLOR) for k, v in finals.items()]
    fig = plt.figure(figsize=(3.0 * len(panels), 3.3))
    place = render3d.place([np.eye(3), -np.eye(3)], size=1.25, turn=np.radians(-43))
    globe = place(np.zeros((1, 3)))[0], 1.25 / 2
    for k, (title, X, col) in enumerate(panels):
        ax = fig.add_subplot(1, len(panels), k + 1)
        render3d.draw(ax, place(X), col, radius=0.016, globe=globe, window=(0.16, 0.9, 0.08, 0.82), plain=plain)
        ax.set_title(title, fontsize=15)
    fig.subplots_adjust(0, 0, 1, 0.9, 0, 0)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _target_density(Y, lon, lat, kappa=250.0):
    """Kernel density (von Mises-Fisher kernel) of the points Y on a grid of longitudes and latitudes."""
    grid = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    return np.exp(kappa * (grid @ Y.T - 1)).mean(-1)


def plot_mollweide(Y, start, end, path):
    """The particles (blue) before and after the flow, on the regions where the data is dense (vermillion)."""
    lon, lat = np.meshgrid(np.linspace(-np.pi, np.pi, 241), np.linspace(-np.pi / 2, np.pi / 2, 121))
    density = _target_density(Y, lon, lat)
    levels = density.max() * np.array([0.04, 0.12, 0.3, 1.01])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), subplot_kw=dict(projection="mollweide"))
    for ax, X, title in zip(axes, (start, end), ("start: spread evenly", "end: they follow the data")):
        ax.contourf(lon, lat, density, levels=levels, colors=["#FBE3D1", "#F4B48A", "#E98B4E"])
        ax.scatter(*xyz_to_lonlat(X), s=5, c=SOURCE_COLOR, lw=0)
        ax.set_title(title, fontsize=17, pad=10)
        ax.set(xticks=[], yticks=[])
        ax.spines["geo"].set_edgecolor("0.6")
    fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", ms=6, color=SOURCE_COLOR, label="particles"),
                        plt.Rectangle((0, 0), 1, 1, color="#E98B4E", label="data (density)")],
               loc="lower center", ncols=2, fontsize=14, frameon=False)
    fig.subplots_adjust(0.01, 0.12, 0.99, 0.88, 0.04)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_curves(histories, floor, path):
    """Three distances against the flow step; the fourth panel holds the legend."""
    keys = (("W2_fit", "exact $W_2$ to the target"), ("W2_heldout", "exact $W_2$ to new data"),
            ("SSW2", r"$\mathrm{SSW}_2$ to the target"))
    with plt.rc_context({"font.size": 13, "axes.titlesize": 14, "legend.fontsize": 13}):
        fig, axes = plt.subplots(2, 2, figsize=(9, 7.8))
        for ax, (key, title) in zip(axes.flat, keys):
            for name, hist in histories.items():
                ax.plot([h["step"] for h in hist], [h[key] for h in hist], label=LABELS[name], **SAMPLER_LINES[name])
            ax.set(title=title, xlabel="flow step", yscale="log")
            ax.set_xscale("symlog", linthresh=1)
            ax.set_xlim(-0.12, 1.4 * hist[-1]["step"])
            ax.set_xticks([0, 1, 10, 100], [0, 1, 10, 100])
            low, high = ax.get_ylim()
            ticks = [t for t in (0.001, 0.003, 0.01, 0.03, 0.1, 0.2, 0.3, 0.5) if low <= t <= high]
            ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
            ax.minorticks_off()
            ax.grid(alpha=0.3)
        axes[0, 1].axhline(floor, color="0.3", ls=":", lw=2.4, label="target against new data")
        axes[1, 1].axis("off")
        fig.tight_layout()
        axes[1, 1].legend(*axes[0, 1].get_legend_handles_labels(), loc="center", frameon=False, handlelength=3,
                          labelspacing=1.1)
        fig.savefig(path, dpi=160)
        plt.close(fig)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--quick", action="store_true", help="smoke test (< 30 s)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--n", type=int, default=1500, help="particles = target points (n == m: fast circle solver path)")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--L", type=int, default=32, help="great circles per step (a size of the shipped Coulomb sets)")
    p.add_argument("--lr", type=float, default=0.5)
    p.add_argument("--max-angle", type=float, default=0.2, help="cap of the per-step geodesic move (rad)")
    p.add_argument("--samplers", nargs="+", default=SAMPLERS, choices=SAMPLERS)
    p.add_argument("--n-evals", type=int, default=12)
    p.add_argument("--L-eval", type=int, default=1024)
    p.add_argument("--spread-reps", type=int, default=50, help="draws in the estimator-variance study")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)
    if args.quick:
        args.n, args.steps, args.n_evals, args.spread_reps = 500, 120, 5, 15
    if args.out is None:
        args.out = HERE / "outputs" / ("quick" if args.quick else "")
    return args


def eval_schedule(steps, n_evals):
    return sorted(set(np.unique(np.geomspace(1, steps, n_evals).round().astype(int)).tolist()) | {steps})


def write_table(histories, timing, spread, floor, args, path):
    lines = [f"### Flow on $S^2$: n = {args.n}, L = {args.L}, lr = {args.lr:g}, {args.steps} steps", "",
             f"W_2(fitted target, held-out sample) = {floor:.4f} (sampling floor of the held-out column)", "",
             "| sampler | W2 to target, start | W2 to target, final | W2 held-out, final | SSW_2 final | ms / step |",
             "|---|---|---|---|---|---|"]
    for name, hist in histories.items():
        lines.append(f"| {LABELS[name]} | {hist[0]['W2_fit']:.4f} | {hist[-1]['W2_fit']:.4f} | {hist[-1]['W2_heldout']:.4f} | "
                     f"{hist[-1]['SSW2']:.5f} | {timing[name] / args.steps * 1e3:.2f} |")
    lines += ["", f"### Estimator spread at initialization: SSW_2^2 over {args.spread_reps} draws, L = {args.L}", "",
              "| sampler | mean | rel. std |", "|---|---|---|"]
    for name, r in spread.items():
        lines.append(f"| {LABELS[name]} | {r['mean']:.5f} | {r['rel_std']:.2e} |")
    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")
    return text


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    t0 = time.perf_counter()
    Y_np = earth_like(args.n, np.random.default_rng([args.seed, 1]))
    Y_eval = earth_like(args.n, np.random.default_rng([args.seed, 2]))
    Z0_np = uniform_sphere(args.n, np.random.default_rng([args.seed, 3]))
    Y = torch.tensor(Y_np, dtype=torch.float32, device=dev)
    Z0 = torch.tensor(Z0_np, dtype=torch.float32, device=dev)
    ssw2_squared(Z0, Y, make_sampler("iid"), 4, torch.Generator(device=dev).manual_seed(0))
    evaluator = Evaluator(Y_np.astype(np.float32), Y_eval, args.L_eval, args.seed, dev)
    floor = geodesic_w2(Y_np, Y_eval)
    spread = estimator_spread(Z0, Y, args.L, args.spread_reps, args.seed)
    eval_at = set(eval_schedule(args.steps, args.n_evals))
    histories, finals, timing = {}, {}, {}
    for name in args.samplers:
        Z, hist, secs = run_flow(name, Z0, Y, args, evaluator, eval_at)
        histories[name], finals[name], timing[name] = hist, Z.cpu().numpy(), secs
        print(f"{name:14s} W2 to target {hist[0]['W2_fit']:.4f} -> {hist[-1]['W2_fit']:.4f}  ({secs:.1f} s)", flush=True)
    show = {k: finals[k] for k in finals if k in ("iid", "coulomb-rot", "coulomb-fixed")}
    plot_spheres(Y_np, Z0_np, show, args.out / "sphere_3d.png", args.quick)
    plot_mollweide(Y_np, Z0_np, finals[args.samplers[0]], args.out / "mollweide.png")
    plot_curves(histories, floor, args.out / "curves.png")
    table = write_table(histories, timing, spread, floor, args, args.out / "results.md")
    runtime = time.perf_counter() - t0
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "out"}
    with open(args.out / "results.json", "w", encoding="utf-8") as f:
        json.dump({"config": config, "runtime_s": runtime, "floor": floor, "histories": histories,
                   "step_seconds": timing, "spread": spread,
                   "versions": {"sliced_transport": st.__version__, "ot": ot.__version__, "torch": torch.__version__}},
                  f, indent=1)
    print(table)
    print(f"total {runtime:.1f} s -> {args.out}")
    return {"histories": histories, "spread": spread, "floor": floor}


if __name__ == "__main__":
    main()
