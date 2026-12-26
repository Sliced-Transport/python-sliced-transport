# SPDX-License-Identifier: MIT
"""Benchmark sliced_transport.solve_line (torch backend) against POT.

Times forward + backward (grad w.r.t. u and v) of the summed 1D transport
cost over L projections, for

- ``sliced_transport``:  ``sliced_transport.solve_line(U, V, a, b, cost=p).cost.sum()``
- ``pot``:  ``ot.wasserstein_1d(U.T, V.T, a, b, p=p).sum()`` (POT, torch backend)

Usage::

    python benchmarks/bench_torch.py                       # cuda + cpu, default sizes
    python benchmarks/bench_torch.py --devices cuda --reps 20 --p 2
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sliced_transport as st

try:
    import ot
except ImportError:
    ot = None


CASES = [
    ("uniform n=m", 1000, 10_000, 10_000, False),
    ("uniform n=m", 500, 50_000, 50_000, False),
    ("weighted n!=m", 1000, 10_000, 8_000, True),
    ("weighted n!=m", 500, 50_000, 40_000, True),
]


def ours(U, V, a, b, p):
    return st.solve_line(U, V, a, b, cost=p).cost


def pot(U, V, a, b, p):
    return ot.wasserstein_1d(U.T, V.T, a, b, p=p)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def time_fwd_bwd(fn, U, V, a, b, p, reps, warmup):
    """Median wall time (ms) of forward + backward over ``reps`` runs."""
    device = U.device
    times = []
    for r in range(warmup + reps):
        U.grad = V.grad = None
        sync(device)
        t0 = time.perf_counter()
        fn(U, V, a, b, p).sum().backward()
        sync(device)
        if r >= warmup:
            times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


def make_inputs(L, n, m, weighted, device, dtype, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    U = torch.randn(L, n, generator=g, dtype=dtype).to(device).requires_grad_()
    V = (torch.randn(L, m, generator=g, dtype=dtype) + 0.5).to(device).requires_grad_()
    a = b = None
    if weighted:
        a = torch.rand(n, generator=g, dtype=dtype) + 0.1
        b = torch.rand(m, generator=g, dtype=dtype) + 0.1
        a, b = (a / a.sum()).to(device), (b / b.sum()).to(device)
    return U, V, a, b


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--devices", nargs="+", default=["cuda", "cpu"])
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--p", type=float, default=2.0)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--cpu-reps", type=int, default=3, help="reps on CPU (slow)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    dtype = getattr(torch, args.dtype)
    print(f"torch {torch.__version__}, POT {getattr(ot, '__version__', 'n/a')}, "
          f"dtype={args.dtype}, p={args.p:g}, seed={args.seed}, fwd+bwd median ms")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"CPU threads: {torch.get_num_threads()}")
    print()
    print("| device | case | L | n | m | PST (ms) | POT (ms) | POT / PST |")
    print("|---|---|---|---|---|---|---|---|")
    for dev in args.devices:
        if dev == "cuda" and not torch.cuda.is_available():
            continue
        device = torch.device(dev)
        reps = args.reps if dev == "cuda" else args.cpu_reps
        warmup = args.warmup if dev == "cuda" else 1
        for label, L, n, m, weighted in CASES:
            U, V, a, b = make_inputs(L, n, m, weighted, device, dtype, args.seed)
            t_st = time_fwd_bwd(ours, U, V, a, b, args.p, reps, warmup)
            t_pot = time_fwd_bwd(pot, U, V, a, b, args.p, reps, warmup) if ot else float("nan")
            print(f"| {dev} | {label} | {L} | {n} | {m} | {t_st:.1f} | {t_pot:.1f} | {t_pot / t_st:.1f} |", flush=True)
            del U, V, a, b
            if dev == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
