# SPDX-License-Identifier: MIT
"""Two tables of measurements: the number of projections and the speed of the line solver.

- ``projections``: number of projections chosen for a 1% relative error on SW_2,
  with and without the exact mean term (NumPy; the same numbers on every machine
  up to rounding, about a minute);
- ``speed``: time and memory of the line solver against POT (PyTorch
  with an NVIDIA GPU, about a minute). Close other programs that use the GPU.

Prints the rows as LaTeX, after the versions and the device.

Usage::

    python benchmarks/summary_tables.py                 # both tables
    python benchmarks/summary_tables.py projections     # one of them
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sliced_transport as st

SHIFTS = (0.0, 0.25, 0.5, 1.0)


def latex_row(label, cells):
    return " & ".join([label, *cells]) + r" \\"


def two_samples(shift, n=500, d=10):
    """Two Gaussian samples with different covariances, whose means differ by ``shift`` in every coordinate."""
    X = np.random.default_rng(0).normal(size=(n, d))
    Y = np.random.default_rng(1).normal(size=(n, d)) * np.linspace(0.5, 1.5, d) + shift
    return X, Y


def chosen_projections(X, Y, split_mean, runs=20):
    """Average number of projections for a 1% relative error on SW_2 at 95% confidence."""
    target = st.AutoProjections(rtol=0.01, confidence=0.95, power=0.5, n_max=100_000)
    return np.mean([len(st.sliced_cost_details(X, Y, n_projections=target, rng=run, split_mean=split_mean).costs)
                    for run in range(runs)])


def slice_variance(X, Y, split_mean, n_projections=50_000):
    return st.sliced_cost_details(X, Y, n_projections=n_projections, rng=1, split_mean=split_mean).costs.var()


def projections_table():
    plain, split, ratio = [], [], []
    for shift in SHIFTS:
        X, Y = two_samples(shift)
        plain.append(f"{chosen_projections(X, Y, False):.0f}")
        split.append(f"{chosen_projections(X, Y, 'auto'):.0f}")
        r = slice_variance(X, Y, False) / slice_variance(X, Y, "auto")
        ratio.append(f"{r:.{max(0, 2 - int(np.log10(r)))}f}")
    print(f"numpy {np.__version__}")
    print(latex_row("", [f"$s={shift:g}$" for shift in SHIFTS]))
    print(latex_row("Plain average of the projections", plain))
    print(latex_row("Weighted average with the exact mean term (default)", split))
    print(latex_row("Ratio of the variances", ratio))


def peak_memory(method, U, V, a, b, p=2.0):
    """Peak GPU memory (MB) that a forward and backward pass needs on top of its inputs."""
    import torch
    U.grad = V.grad = None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    method(U, V, a, b, p).sum().backward()
    return (torch.cuda.max_memory_allocated() - before) / 1e6


def speed_table(reps=20, warmup=3):
    import ot
    import torch
    from bench_torch import CASES, make_inputs, ours, pot, time_fwd_bwd

    if not torch.cuda.is_available():
        raise SystemExit("the speed table needs an NVIDIA GPU")
    device = torch.device("cuda")
    print(f"torch {torch.__version__}, POT {ot.__version__}, {torch.cuda.get_device_name()}, median of {reps} runs, peak memory")
    print(latex_row("Weights", ["$L$", "$n$", "$m$", "Ours", "POT"]))
    for _, L, n, m, weighted in CASES:
        inputs = make_inputs(L, n, m, weighted, device, torch.float32, seed=0)
        times = [f"{time_fwd_bwd(method, *inputs, 2.0, reps, warmup):.1f} ms ({peak_memory(method, *inputs):.0f} MB)"
                 for method in (ours, pot)]
        cells = [str(L), str(n), str(m), *times]
        print(latex_row("General" if weighted else "Uniform", cells))


TABLES = {"projections": projections_table, "speed": speed_table}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tables", nargs="*", help="projections, speed (default: both)")
    names = ap.parse_args(argv).tables or list(TABLES)
    for name in names:
        if name not in TABLES:
            ap.error(f"unknown table {name!r}; choose from {', '.join(TABLES)}")
        print(f"\n{name}")
        TABLES[name]()


if __name__ == "__main__":
    main()
