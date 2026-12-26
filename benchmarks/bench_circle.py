# SPDX-License-Identifier: MIT
"""Benchmark sliced_transport.solve_circle against POT's circle solvers and PST's own line solve.

Times the forward cost of L batched circle problems (points on the last axis)
for three paths of ``solve_circle``:

- ``dss``:   weighted, n != m, p = 2 (fixed-iteration DSS bisection)
- ``shift``: uniform weights, n == m, p = 2 (exact integer-shift bisection)
- ``levmed``: weighted, n != m, p = 1 (level median)

and compares with ``ot.wasserstein_circle`` (POT; numpy and torch inputs, points
on axis 0, stopping at eps = 1e-6) and ``sliced_transport.solve_line`` on the same data
(the ``circle / line`` column; target for ``shift``: <= log2(2n) + 2).
Reported: best-of-reps wall time in ms (a repetition taking > 2 s is not
repeated), after one warm-up call (jax: compile).

Usage::

    python benchmarks/bench_circle.py                          # all backends, default grid
    python benchmarks/bench_circle.py --backends numpy torch-cuda --L 100 --n 1000
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sliced_transport as st

try:
    import ot
except ImportError:
    ot = None

PATHS = [
    ("dss", True, 0.8, 2.0),
    ("shift", False, 1.0, 2.0),
    ("levmed", True, 0.8, 1.0),
]


def make_data(L, n, m, weighted, seed):
    rng = np.random.default_rng(seed)
    U, V = rng.random((L, n)), rng.random((L, m))
    a = b = None
    if weighted:
        a, b = rng.random(n) + 0.1, rng.random(m) + 0.1
        a, b = a / a.sum(), b / b.sum()
    return U, V, a, b


class Runner:
    """Converts inputs and wraps calls for one backend ("numpy", "torch-cpu", "torch-cuda", "jax")."""

    def __init__(self, name, dtype):
        self.name = name
        self.dtype = dtype
        if name.startswith("torch"):
            import torch

            self.torch = torch
            self.device = torch.device(name.split("-")[1])
        if name == "jax":
            import jax

            jax.config.update("jax_enable_x64", dtype == "float64")
            self.jax = jax

    def available(self):
        if self.name == "torch-cuda":
            return self.torch.cuda.is_available()
        return True

    def convert(self, x):
        if x is None:
            return None
        x = np.asarray(x, dtype=self.dtype)
        if self.name.startswith("torch"):
            return self.torch.as_tensor(x, device=self.device)
        if self.name == "jax":
            return self.jax.numpy.asarray(x)
        return x

    def sync(self, out):
        if self.name == "torch-cuda":
            self.torch.cuda.synchronize(self.device)
        elif self.name == "jax":
            self.jax.block_until_ready(out)
        return out

    def wrap(self, fn):
        if self.name == "jax":
            return self.jax.jit(fn)
        return fn


def best_ms(runner, fn, args, reps):
    runner.sync(fn(*args))
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        runner.sync(fn(*args))
        times.append((time.perf_counter() - t0) * 1e3)
        if times[-1] > 2000:
            break
    return min(times)


def to_np(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backends", nargs="+", default=["numpy", "torch-cpu", "torch-cuda", "jax"])
    ap.add_argument("--L", nargs="+", type=int, default=[100, 1000])
    ap.add_argument("--n", nargs="+", type=int, default=[1000, 10_000])
    ap.add_argument("--paths", nargs="+", default=[p[0] for p in PATHS])
    ap.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--no-pot", action="store_true", help="skip POT timings")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    print(f"numpy {np.__version__}, POT {getattr(ot, '__version__', 'n/a')}, dtype={args.dtype}, "
          f"seed={args.seed}, best of {args.reps} (forward cost), ms")
    print()
    print("| backend | path | L | n | m | st (ms) | line (ms) | circle / line | POT (ms) | POT / st | max |st - POT| |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    fmt = lambda t: "-" if t is None else (f"{t:.1f}" if t < 1e4 else f"{t:.0f}")
    for bname in args.backends:
        runner = Runner(bname, args.dtype)
        if not runner.available():
            print(f"| {bname} | unavailable | | | | | | | | | |")
            continue
        for L in args.L:
            for n in args.n:
                for label, weighted, ratio, p in PATHS:
                    if label not in args.paths:
                        continue
                    m = int(round(n * ratio))
                    U, V, a, b = (runner.convert(x) for x in make_data(L, n, m, weighted, args.seed))
                    circle = runner.wrap(lambda u, v, a, b, p=p: st.solve_circle(u, v, a, b, cost=p).cost)
                    line = runner.wrap(lambda u, v, a, b, p=p: st.solve_line(u, v, a, b, cost=p).cost)
                    t_c = best_ms(runner, circle, (U, V, a, b), args.reps)
                    t_l = best_ms(runner, line, (U, V, a, b), args.reps)
                    t_pot = err = None
                    if ot is not None and not args.no_pot and bname != "jax":
                        pot = lambda u, v, a, b, p=p: ot.wasserstein_circle(u.T, v.T, a, b, p=p)
                        t_pot = best_ms(runner, pot, (U, V, a, b), max(1, args.reps // 2))
                        err = float(np.max(np.abs(to_np(circle(U, V, a, b)) - to_np(pot(U, V, a, b)))))
                    row = (f"| {bname} | {label} | {L} | {n} | {m} | {fmt(t_c)} | {fmt(t_l)} | {t_c / t_l:.1f} | "
                           f"{fmt(t_pot)} | {'-' if t_pot is None else f'{t_pot / t_c:.1f}'} | "
                           f"{'-' if err is None else f'{err:.1e}'} |")
                    print(row, flush=True)
                    del U, V, a, b
                    if bname == "torch-cuda":
                        runner.torch.cuda.empty_cache()
    print()
    print("shift target: circle / line <= log2(2n) + 2 = "
          + ", ".join(f"{math.log2(2 * n) + 2:.1f} (n={n})" for n in args.n))


if __name__ == "__main__":
    main()
