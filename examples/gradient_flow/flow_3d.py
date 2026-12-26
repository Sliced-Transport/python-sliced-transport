# SPDX-License-Identifier: MIT
"""Gradient flows of 3D point clouds driven by sliced Wasserstein (PST example).

A source cloud X (n, 3) is moved to a target cloud Y by explicit gradient
descent on a sliced cost F(X) = SOT(X, Y), with fresh random projections at
every step:

    X <- X - lr * (n / 2) * grad_X F(X).

The factor n / 2 cancels the 2 / n of d/dx_i (1/n) sum_i |x_i - y_s(i)|^2, so
lr = 1 moves each point onto its matched target point along the projections (for
the mean reducer the expected move is a 1/d fraction of the residual).

Variants (all with p = 2, i.e. per-projection cost W_2^2):
  st-mean      sliced_transport.sliced_cost(reduce="mean")                (SW_2^2)
  st-mean-step3  st-mean with a step d = 3 times larger, so that its expected move is the whole residual
  st-max       sliced_transport.sliced_cost(reduce="max")                 (max over the L projections)
  st-energy    sliced_transport.sliced_cost(reduce=Softmax(0.01))         (EBSW weights; 0.01 is the size of the costs)
  st-lifted    sliced_transport.sliced_cost(ground_cost="euclidean")           (cost of each projection plan in R^3)
  st-lifted-min  lifted cost with reduce="min"                    (cheapest projection, SWGG-like)
  pot           ot.sliced_wasserstein_distance(...) ** 2      (POT, torch backend)
  jax-st       sliced_transport.sliced_cost under jax.jit(jax.grad) on CPU (optional)

Progress is measured by the exact W_2 (ot.emd2) between fixed subsamples of the
current cloud and of the target; the "floor" is W_2 between two disjoint
subsamples of the target (the best a subsample estimate can show).

``minimal_flow.py`` is a short version that shows the idea.

Run ``python flow_3d.py --help``; ``--quick`` is a < 30 s smoke test.
Outputs go to ``outputs/`` next to this file (or ``--out``).
"""

import argparse
import csv
import json
import math
import os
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

import sliced_transport

TORCH_METHODS = ["st-mean", "st-mean-step3", "st-max", "st-energy", "st-lifted", "st-lifted-min", "pot"]
ALL_METHODS = TORCH_METHODS + ["jax-st"]
LABELS = {"st-mean": "average of the projections", "st-mean-step3": "average, step 3", "st-max": "largest projection",
          "st-energy": "energy weights, temperature 0.01", "st-lifted": "lifted cost, average",
          "st-lifted-min": "lifted cost, cheapest projection", "pot": "POT",
          "jax-st": "average, PST on JAX"}
TITLES = {"sphere2torus": "sphere to torus", "helix2trefoil": "helix to trefoil"}


def noisy_sphere(n, rng, radius=1.0, noise=0.05):
    """Uniform points on a sphere, radially jittered."""
    g = rng.standard_normal((n, 3))
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    return g * (radius + noise * rng.standard_normal((n, 1)))


def torus(n, rng, R=1.0, r=0.35, noise=0.02):
    """Area-uniform points on a torus (rejection on the tube angle), lightly jittered."""
    out = []
    while sum(len(o) for o in out) < n:
        u = rng.uniform(0, 2 * np.pi, 2 * n)
        v = rng.uniform(0, 2 * np.pi, 2 * n)
        keep = rng.uniform(0, R + r, 2 * n) < R + r * np.cos(v)
        u, v = u[keep], v[keep]
        out.append(np.stack([(R + r * np.cos(v)) * np.cos(u), (R + r * np.cos(v)) * np.sin(u), r * np.sin(v)], 1))
    return np.concatenate(out)[:n] + noise * rng.standard_normal((n, 3))


def _tube(curve, n, rng, radius):
    t = rng.uniform(0, 1, n)
    return curve(t) + radius * rng.standard_normal((n, 3))


def helix(n, rng, turns=3.0, radius=0.06):
    """Points around a vertical helix of radius 0.7 and height 2."""
    def curve(t):
        a = 2 * np.pi * turns * t
        return np.stack([0.7 * np.cos(a), 0.7 * np.sin(a), 2 * t - 1], 1)
    return _tube(curve, n, rng, radius)


def trefoil(n, rng, radius=0.06):
    """Points around a trefoil knot scaled to roughly [-1, 1]^3."""
    def curve(t):
        a = 2 * np.pi * t
        return np.stack([np.sin(a) + 2 * np.sin(2 * a), np.cos(a) - 2 * np.cos(2 * a), -np.sin(3 * a)], 1) / 3.0
    return _tube(curve, n, rng, radius)


SCENARIOS = {
    "sphere2torus": (noisy_sphere, torus),
    "helix2trefoil": (helix, trefoil),
}


def make_clouds(name, n, seed):
    """Source and target clouds (float32) of a scenario, from independent seeded streams."""
    src, tgt = SCENARIOS[name]
    X0 = src(n, np.random.default_rng([seed, 0]))
    Y = tgt(n, np.random.default_rng([seed, 1]))
    return X0.astype(np.float32), Y.astype(np.float32)


def _st_loss(reduce="mean", ground_cost=None):
    def loss(X, Y, L, gen):
        return sliced_transport.sliced_cost(X, Y, n_projections=L, rng=gen, reduce=reduce, ground_cost=ground_cost,
                                            split_mean=False)
    return loss


def _pot_loss(X, Y, L, gen):
    return ot.sliced_wasserstein_distance(X, Y, n_projections=L, p=2, seed=gen) ** 2


LOSSES = {
    "st-mean": _st_loss("mean"),
    "st-mean-step3": _st_loss("mean"),
    "st-max": _st_loss("max"),
    "st-energy": _st_loss(sliced_transport.Softmax(0.01)),
    "st-lifted": _st_loss("mean", ground_cost="euclidean"),
    "st-lifted-min": _st_loss("min", ground_cost="euclidean"),
    "pot": _pot_loss,
}


STEP_FACTORS = {"st-mean-step3": 3.0}


class W2Tracker:
    """Exact W_2 (ot.emd2) between a fixed subsample of the moving cloud and of the target."""

    def __init__(self, Y, n_sub, seed):
        rng = np.random.default_rng([seed, 2])
        n_sub = min(n_sub, len(Y) // 2)
        perm = rng.permutation(len(Y))
        self.idx_x = rng.choice(len(Y), n_sub, replace=False)
        self.Ys = Y[perm[:n_sub]].astype(np.float64)
        self.floor = self._w2(Y[perm[n_sub:2 * n_sub]].astype(np.float64))

    def _w2(self, A):
        M = ot.dist(A, self.Ys)
        return math.sqrt(max(ot.emd2([], [], M, numItermax=10_000_000), 0.0))

    def __call__(self, X):
        return self._w2(np.asarray(X)[self.idx_x].astype(np.float64))


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def torch_step(loss_fn, X, Y, L, gen, lr):
    """One explicit gradient step in place; returns the loss."""
    loss = loss_fn(X, Y, L, gen)
    (g,) = torch.autograd.grad(loss, X)
    with torch.no_grad():
        X -= lr * (X.shape[0] / 2.0) * g
    return loss


def run_flow_torch(method, X0, Y, L, args, tracker, snap_iters):
    """Flow X0 -> Y with a torch loss; returns history and snapshots."""
    device = torch.device(args.device)
    lr = args.lr * STEP_FACTORS.get(method, 1.0)
    Yt = torch.tensor(Y, device=device)
    warm = torch.tensor(X0, device=device, requires_grad=True)
    torch_step(LOSSES[method], warm, Yt, L, torch.Generator(device=device).manual_seed(0), lr)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    X = torch.tensor(X0, device=device, requires_grad=True)
    return _flow_loop(lambda: torch_step(LOSSES[method], X, Yt, L, gen, lr),
                      lambda: X.detach().cpu().numpy(), device, args, tracker, snap_iters)


def run_flow_jax(X0, Y, L, args, tracker, snap_iters):
    """Same flow (PST mean reducer) with jax.jit(jax.grad) on CPU."""
    import jax
    import jax.numpy as jnp

    Yj = jnp.asarray(Y)
    scale = args.lr * X0.shape[0] / 2.0

    @jax.jit
    def step(X, key):
        g = jax.grad(lambda x: sliced_transport.sliced_cost(x, Yj, n_projections=L, rng=key,
                                                               split_mean=False))(X)
        return X - scale * g

    step(jnp.asarray(X0), jax.random.key(0)).block_until_ready()
    state = {"X": jnp.asarray(X0), "key": jax.random.key(args.seed)}

    def do_step():
        state["key"], sub = jax.random.split(state["key"])
        state["X"] = step(state["X"], sub)
        state["X"].block_until_ready()

    return _flow_loop(do_step, lambda: np.asarray(state["X"]), "cpu", args, tracker, snap_iters)


def eval_schedule(iters, n_evals):
    """About n_evals log-spaced iterations in [1, iters] (always including iters)."""
    pts = np.unique(np.round(np.geomspace(1, iters, max(n_evals, 2))).astype(int))
    return set(pts.tolist()) | {iters}


def _flow_loop(do_step, get_X, device, args, tracker, snap_iters):
    """Run args.iters steps, timing each (W_2 evaluation excluded from the clock)."""
    hist = {"iter": [0], "time": [0.0], "w2": [tracker(get_X())]}
    snaps = {0: get_X()} if 0 in snap_iters else {}
    evals = eval_schedule(args.iters, args.n_evals)
    step_times, elapsed = [], 0.0
    for k in range(1, args.iters + 1):
        _sync(device)
        t0 = time.perf_counter()
        do_step()
        _sync(device)
        dt = time.perf_counter() - t0
        step_times.append(dt)
        elapsed += dt
        if k in evals:
            Xk = get_X()
            if not np.all(np.isfinite(Xk)):
                raise FloatingPointError(f"non-finite points at iteration {k}")
            hist["iter"].append(k)
            hist["time"].append(elapsed)
            hist["w2"].append(tracker(Xk))
        if k in snap_iters:
            snaps[k] = get_X()
    hist["ms_per_step"] = 1e3 * float(np.median(step_times))
    hist["total_s"] = elapsed
    return hist, snaps


def _torch_stepper(method, device, X0, Y, L, seed):
    dev = torch.device(device)
    Yt = torch.tensor(Y, device=dev)
    X = torch.tensor(X0, device=dev, requires_grad=True)
    gen = torch.Generator(device=dev).manual_seed(seed)

    def step():
        torch_step(LOSSES[method], X, Yt, L, gen, 0.0)
        _sync(dev)
    return step


def _jax_stepper(X0, Y, L, seed):
    import jax
    import jax.numpy as jnp

    Yj = jnp.asarray(Y)
    f = jax.jit(lambda X, key: X - jax.grad(lambda x: sliced_transport.sliced_cost(x, Yj, n_projections=L, rng=key,
                                                               split_mean=False))(X))
    state = {"X": jnp.asarray(X0), "key": jax.random.key(seed)}

    def step():
        state["key"], sub = jax.random.split(state["key"])
        f(state["X"], sub).block_until_ready()
    return step


def run_bench(device, methods, n, L, steps, budget_s, seed):
    """Median ms per flow step (forward + backward + update) of each method.

    Methods are interleaved within each round, so load from other processes
    affects all of them alike. One warm-up round (compilation, allocator);
    stops after ``steps`` rounds or once ``budget_s`` seconds are spent (>= 2 rounds).
    """
    X0, Y = make_clouds("sphere2torus", n, seed)
    steppers = {m: (_jax_stepper(X0, Y, L, seed) if m == "jax-st" else _torch_stepper(m, device, X0, Y, L, seed))
                for m in methods}
    for st in steppers.values():
        st()
    times = {m: [] for m in methods}
    t_start = time.perf_counter()
    for r in range(steps):
        for m, st in steppers.items():
            t0 = time.perf_counter()
            st()
            times[m].append(time.perf_counter() - t0)
        if r >= 1 and time.perf_counter() - t_start > budget_s:
            break
    return {m: (1e3 * float(np.median(t)), len(t)) for m, t in times.items()}


STYLES = {"st-mean": ("#56B4E9", "-", "o", 6.0), "st-mean-step3": ("#0072B2", "-", "s", 2.4),
          "st-max": ("#E69F00", "-", "^", 2.4), "st-energy": ("#009E73", "-", "D", 2.4),
          "st-lifted": ("#D55E00", "-", "v", 2.4), "st-lifted-min": ("#CC79A7", "-", "P", 2.4),
          "pot": ("black", "--", None, 1.8), "jax-st": ("#7A3E00", ":", None, 2.6)}


SHOWN = ("st-mean", "st-mean-step3", "st-max", "st-energy", "st-lifted-min")


def plot_curves(curves, L, xkey, out):
    """Distance to the target against the step or the time: ``curves`` maps a problem to (results, floor)."""
    fig, axes = plt.subplots(1, len(curves), figsize=(5.4 * len(curves), 5.6), squeeze=False, layout="constrained")
    handles = {}
    for ax, (scenario, (results, floor)) in zip(axes[0], curves.items()):
        for (m, l), h in results.items():
            if l != L or m not in SHOWN:
                continue
            color, ls, marker, lw = STYLES[m]
            x = h["iter"] if xkey == "iter" else 1e3 * np.asarray(h["model_time"] or h["time"])
            line, = ax.loglog(x[1:], h["w2"][1:], color=color, ls=ls, marker=marker, lw=lw, ms=6)
            handles.setdefault(LABELS[m], line)
        line = ax.axhline(floor, color="0.45", lw=1.6, ls=(0, (6, 4)))
        handles.setdefault("two samples of the target", line)
        ax.set_title(TITLES[scenario], fontsize=14)
        ax.set_xlabel("step" if xkey == "iter" else "time (ms)", fontsize=13)
        ax.set_yticks([0.1, 0.2, 0.3, 0.5], ["0.1", "0.2", "0.3", "0.5"])
        ax.minorticks_off()
        ax.tick_params(labelsize=12)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("exact $W_2$ to the target", fontsize=13)
    fig.legend(handles.values(), handles.keys(), fontsize=11.5, loc="outside lower center",
               ncols=2 if len(curves) == 1 else 3, frameon=False)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_snapshots(snaps_by_method, Y, snap_iters, scenario, L, out, max_pts=2500, plain=False):
    methods = list(snaps_by_method)
    cols = sorted(snap_iters) + ["target"]
    fig = plt.figure(figsize=(2.3 * len(cols), 2.3 * len(methods)))
    rng = np.random.default_rng(0)
    idx = rng.choice(len(Y), min(max_pts, len(Y)), replace=False)
    place = render3d.place([Y, *(P for snaps in snaps_by_method.values() for P in snaps.values())])
    low, high = Y[:, 2].min(), Y[:, 2].max()
    for r, m in enumerate(methods):
        for c, it in enumerate(cols):
            ax = fig.add_subplot(len(methods), len(cols), r * len(cols) + c + 1)
            ax.set_axis_off()
            P = Y if it == "target" else snaps_by_method[m].get(it)
            if P is not None:
                P = P[idx]
                color = plt.get_cmap("viridis")((P[:, 2] - low) / (high - low))
                render3d.draw(ax, place(P), color, radius=0.018, size=400, spp=128,
                              window=(0.1, 0.96, 0.04, 0.76), plain=plain)
            if r == 0:
                ax.set_title(f"step {it}" if it != "target" else "target", fontsize=13)
            if c == 0:
                ax.text(-0.1, 0.5, LABELS[m].replace(", ", ",\n"), transform=ax.transAxes, rotation=90,
                          va="center", ha="center", fontsize=12)
    fig.suptitle(f"{TITLES[scenario]}, L = {L} projections per step", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out, dpi=100)
    plt.close(fig)


def write_table(rows, path_csv, path_md, cols):
    with open(path_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    fmt = lambda v: f"{v:.4g}" if isinstance(v, float) else LABELS.get(v, str(v))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r[c]) for c in cols) + " |" for r in rows]
    Path(path_md).write_text("\n".join(lines) + "\n")


def _iters_to(h, level):
    """First evaluated iteration with W_2 <= level, or '-'."""
    for k, w in zip(h["iter"], h["w2"]):
        if w <= level:
            return k
    return "-"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                   help="torch device of the flows (default: cuda if available)")
    p.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    p.add_argument("--methods", nargs="+", default=ALL_METHODS, choices=ALL_METHODS)
    p.add_argument("--L", nargs="+", type=int, default=[10, 100, 1000], help="numbers of projections")
    p.add_argument("--n", type=int, default=5000, help="points per cloud")
    p.add_argument("--iters", type=int, default=150)
    p.add_argument("--lr", type=float, default=1.0, help="step: X -= lr * (n/2) * grad")
    p.add_argument("--n-evals", type=int, default=12, help="number of log-spaced exact W_2 evaluations")
    p.add_argument("--w2-sub", type=int, default=1000, help="subsample size for exact W_2")
    p.add_argument("--snap-L", type=int, default=100, help="L of the figures")
    p.add_argument("--snap-iters", nargs="+", type=int, default=[0, 5, 20, 50, 150])
    p.add_argument("--jax-L", nargs="+", type=int, default=[100], help="L values of the (CPU) JAX flow")
    p.add_argument("--jax-scenarios", nargs="*", default=["sphere2torus"], help="scenarios of the JAX flow")
    p.add_argument("--bench-devices", nargs="*", default=None, help="devices of the timing benchmark "
                   "(default: cuda and cpu); empty to skip")
    p.add_argument("--bench-steps", type=int, default=10, help="max timed rounds per (device, L)")
    p.add_argument("--bench-budget", type=float, default=6.0, help="seconds per (device, L) before stopping")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--deterministic", action="store_true",
                   help="torch.use_deterministic_algorithms (warn_only): makes the st-* variants bitwise "
                        "reproducible on GPU (the lifted backward scatter-adds with atomics otherwise); POT stays "
                        "nondeterministic on CUDA (cumsum has no deterministic kernel)")
    p.add_argument("--out", default=str(HERE / "outputs"))
    p.add_argument("--quick", action="store_true", help="smoke test (< 30 s)")
    args = p.parse_args(argv)
    if args.bench_devices is None:
        args.bench_devices = ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
    if args.quick:
        args.scenarios, args.L, args.n, args.iters = ["sphere2torus"], [10, 100], 1500, 40
        args.w2_sub, args.snap_iters, args.jax_L, args.bench_steps = 400, [0, 5, 20, 40], [100], 3
        args.n_evals, args.bench_budget = 8, 1.0
        args.out = str(Path(args.out) / "quick")
    args.snap_iters = sorted(k for k in set(args.snap_iters) if k <= args.iters)
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({k: v for k, v in vars(args).items() if k != "out"}, indent=2))
    print("config:", json.dumps(vars(args)))
    use_jax = "jax-st" in args.methods
    torch_methods = [m for m in args.methods if m != "jax-st"]

    bench = []
    for dev in args.bench_devices:
        for L in args.L:
            ms = torch_methods + (["jax-st"] if use_jax and dev == "cpu" else [])
            res = run_bench(dev, ms, args.n, L, args.bench_steps, args.bench_budget, args.seed)
            for m, (t, k) in res.items():
                bench.append({"device": dev, "method": m, "L": L, "n": args.n, "ms_per_step": t, "rounds": k})
                print(f"  bench {dev:5s} {m:14s} L={L:5d} {t:9.2f} ms/step ({k} rounds)")
    if bench:
        write_table(bench, out / "timing.csv", out / "timing.md", ["device", "method", "L", "n", "ms_per_step", "rounds"])
    bench_ms = {(r["device"], r["method"], r["L"]): r["ms_per_step"] for r in bench}

    rows, curves = [], {}
    for scen in args.scenarios:
        X0, Y = make_clouds(scen, args.n, args.seed)
        tracker = W2Tracker(Y, args.w2_sub, args.seed)
        print(f"\n[{scen}] n={args.n}  W2(source, target)={tracker(X0):.4f}  floor={tracker.floor:.4f}")
        results, snaps = {}, {}
        for L in args.L:
            todo = [(m, args.device) for m in torch_methods]
            if use_jax and L in args.jax_L and scen in args.jax_scenarios:
                todo.append(("jax-st", "cpu"))
            for m, dev in todo:
                want = set(args.snap_iters) if L == args.snap_L else set()
                if m == "jax-st":
                    h, s = run_flow_jax(X0, Y, L, args, tracker, want)
                else:
                    h, s = run_flow_torch(m, X0, Y, L, args, tracker, want)
                b = bench_ms.get((dev, m, L))
                h["bench_ms"] = b
                h["model_time"] = None if b is None else [1e-3 * b * k for k in h["iter"]]
                results[(m, L)] = h
                if s:
                    snaps[m] = s
                rows.append({"scenario": scen, "method": m, "L": L, "device": dev,
                             "W2_start": h["w2"][0], "W2_final": h["w2"][-1], "W2_min": min(h["w2"]),
                             "iters_to_2x_floor": _iters_to(h, 2 * tracker.floor),
                             "ms_per_step": h["ms_per_step"], "bench_ms_per_step": "-" if b is None else b,
                             "total_step_s": h["total_s"],
                             "floor": tracker.floor})
                print(f"  {m:14s} L={L:5d} {dev:5s} W2 {h['w2'][0]:.4f} -> {h['w2'][-1]:.4f}  "
                      f"{h['ms_per_step']:8.2f} ms/step")
        curves[scen] = (results, tracker.floor)
        if snaps:
            plot_snapshots(snaps, Y, args.snap_iters, scen, args.snap_L, out / f"{scen}_snapshots.png",
                           plain=args.quick)
        with open(out / f"{scen}_history.json", "w") as f:
            json.dump({f"{m}|L={L}": h for (m, L), h in results.items()}, f)

    L = args.snap_L if args.snap_L in args.L else args.L[-1]
    for xkey in ("iter", "time"):
        plot_curves(curves, L, xkey, out / f"w2_vs_{xkey}.png")
    cols = ["scenario", "method", "L", "device", "W2_start", "W2_final", "W2_min", "iters_to_2x_floor",
            "ms_per_step", "bench_ms_per_step", "total_step_s", "floor"]
    write_table(rows, out / "results.csv", out / "results.md", cols)
    print(f"\noutputs in {out}")
    return rows, bench


if __name__ == "__main__":
    main()
