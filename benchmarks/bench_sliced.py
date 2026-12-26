# SPDX-License-Identifier: MIT
"""Benchmark sliced_transport.sliced_wasserstein (torch backend) against POT.

Times forward + backward (gradient w.r.t. X) with explicit directions theta (sampling excluded), n == m and linear
projections, for ``st.sliced_wasserstein(X, Y, a, b, p=2, theta=theta)`` and ``ot.sliced_wasserstein_distance`` with the
same directions. The last column is PST with ``reduce="softmax"`` (EBSW).

The runs of the methods alternate and the median is reported, so other programs on the computer affect all of them similarly.

Usage::

    python benchmarks/bench_sliced.py                          # cuda + cpu, all sizes
    python benchmarks/bench_sliced.py --devices cuda --reps 30 --dtype float64
"""

from __future__ import annotations

import argparse
import itertools
import statistics
import sys
import time
from pathlib import Path

import ot
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sliced_transport as st


def pot_sw(X, Y, a, b, theta, p=2):
    return ot.sliced_wasserstein_distance(X, Y, a, b, p=p, projections=theta.T)


def st_sw(X, Y, a, b, theta, p=2):
    return st.sliced_wasserstein(X, Y, a, b, p=p, theta=theta)


def st_ebsw(X, Y, a, b, theta, p=2):
    return st.sliced_wasserstein(X, Y, a, b, p=p, theta=theta, reduce="softmax")


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def _run(fn, X, Y, a, b, theta):
    Xg = X.detach().requires_grad_()
    fn(Xg, Y, a, b, theta).backward()


def time_methods(fns, args, device, reps, warmup=3):
    """Median forward+backward time (ms) of each fn, interleaved rep by rep."""
    for fn in fns:
        for _ in range(warmup):
            _run(fn, *args)
    times = [[] for _ in fns]
    for _ in range(reps):
        for k, fn in enumerate(fns):
            _sync(device)
            t0 = time.perf_counter()
            _run(fn, *args)
            _sync(device)
            times[k].append(time.perf_counter() - t0)
    return [1e3 * statistics.median(t) for t in times]


def make_problem(L, n, d, weighted, device, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g, dtype=dtype).to(device)
    Y = (torch.randn(n, d, generator=g, dtype=dtype) + 1.0).to(device)
    theta = st.SphereIID().sample(L, d, rng=seed, like=X)
    a = b = None
    if weighted:
        a = torch.rand(n, generator=g, dtype=dtype).to(device) + 0.1
        b = torch.rand(n, generator=g, dtype=dtype).to(device) + 0.1
        a, b = a / a.sum(), b / b.sum()
    return X, Y, a, b, theta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--devices", nargs="+", default=["cuda", "cpu"])
    ap.add_argument("--L", nargs="+", type=int, default=[100, 1000])
    ap.add_argument("--n", nargs="+", type=int, default=[1000, 10_000])
    ap.add_argument("--d", nargs="+", type=int, default=[3, 64])
    ap.add_argument("--weights", nargs="+", default=["uniform", "weighted"], choices=["uniform", "weighted"])
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--reps", type=int, default=None, help="default: 30 on cuda, 7 on cpu")
    args = ap.parse_args(argv)
    dtype = getattr(torch, args.dtype)
    torch.manual_seed(0)

    print(f"torch {torch.__version__}, PST {st.__version__}, dtype {args.dtype}; forward+backward, median ms")
    head = (f"{'device':6} {'weights':8} {'L':>5} {'n':>6} {'d':>3} | {'PST':>8} {'POT':>8} {'POT / PST':>9} | "
            f"{'PST softmax':>11}")
    print(head)
    print("-" * len(head))
    for device in args.devices:
        if device == "cuda" and not torch.cuda.is_available():
            print("cuda not available, skipped")
            continue
        reps = args.reps or (30 if device == "cuda" else 7)
        for w, L, n, d in itertools.product(args.weights, args.L, args.n, args.d):
            weighted = w == "weighted"
            prob = make_problem(L, n, d, weighted, device, dtype)
            t_sw, t_pot, t_eb = time_methods([st_sw, pot_sw, st_ebsw], prob, device, reps)
            print(f"{device:6} {w:8} {L:5d} {n:6d} {d:3d} | {t_sw:8.2f} {t_pot:8.2f} {t_pot / t_sw:9.1f} | {t_eb:11.2f}",
                  flush=True)


if __name__ == "__main__":
    main()
