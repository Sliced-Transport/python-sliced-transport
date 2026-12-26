# SPDX-License-Identifier: MIT
"""Benchmark the NumPy path of sliced_transport.solve_line against POT's NumPy 1D solvers.

Usage: python benchmarks/bench_numpy.py [--repeat 5] [--seed 0]

Cases are batched (L slices, points on the last axis). POT's ``ot.wasserstein_1d``
takes points on axis 0 and shared weights; ``ot.emd2_1d`` is unbatched, so it is
called in a Python loop over slices (as a user would).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import ot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sliced_transport import solve_line

CASES = [
    (100, 10_000, 10_000, False),
    (100, 10_000, 10_000, True),
    (100, 10_000, 7_000, True),
    (1, 1_000_000, 1_000_000, False),
    (1, 1_000_000, 700_000, True),
    (1000, 500, 300, True),
]


def best_of(f, repeat):
    f()
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        f()
        times.append(time.perf_counter() - t0)
    return min(times)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--p", type=float, default=2.0)
    args = ap.parse_args()
    print(f"numpy {np.__version__}, POT {ot.__version__}, p={args.p}, repeat={args.repeat}, seed={args.seed}")
    print(f"{'L':>5} {'n':>8} {'m':>8} {'w':>2} | {'st':>9} {'st+plan':>9} {'POT w1d':>9} {'POT emd2_1d':>11} | "
          f"{'max rel err':>11}")
    rng = np.random.default_rng(args.seed)
    for L, n, m, weighted in CASES:
        U, V = rng.normal(size=(L, n)), rng.normal(size=(L, m)) + 0.3
        a = b = None
        if weighted:
            a, b = rng.random(n) + 0.1, rng.random(m) + 0.1
            a, b = a / a.sum(), b / b.sum()
        p = args.p
        t_st = best_of(lambda: solve_line(U, V, a, b, cost=p), args.repeat)
        t_plan = best_of(lambda: solve_line(U, V, a, b, cost=p, return_plan=True), args.repeat)
        t_w1d = best_of(lambda: ot.wasserstein_1d(U.T, V.T, a, b, p=p), args.repeat)
        emd_loop = lambda: [ot.emd2_1d(U[l], V[l], a, b, metric="minkowski", p=p) for l in range(L)]
        t_emd = best_of(emd_loop, max(1, args.repeat // 2))
        ours = solve_line(U, V, a, b, cost=p).cost
        err = max(np.max(np.abs(ours - ot.wasserstein_1d(U.T, V.T, a, b, p=p)) / ours),
                  np.max(np.abs(ours - np.array(emd_loop())) / ours))
        ms = lambda t: f"{t * 1e3:8.1f}ms"
        print(f"{L:>5} {n:>8} {m:>8} {'y' if weighted else 'n':>2} | {ms(t_st)} {ms(t_plan)} {ms(t_w1d)} "
              f"{ms(t_emd):>11} | {err:11.1e}")


if __name__ == "__main__":
    main()
