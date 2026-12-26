# SPDX-License-Identifier: MIT
"""Peak GPU memory and time with and without ``chunk_size`` (PyTorch, CUDA). Prints the table of docs/benchmarks.md."""

import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sliced_transport as st


def measure(f, repeats=5):
    """Median seconds and peak GB beyond the inputs of ``f()``, after one call to warm up."""
    f()
    seconds = []
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.memory_allocated()
    for _ in range(repeats):
        torch.cuda.synchronize()
        t = time.perf_counter()
        f()
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - t)
    return statistics.median(seconds), (torch.cuda.max_memory_allocated() - start) / 1e9


def main(n=20_000, d=50, n_projections=2000, chunk_size=100):
    gen = torch.Generator("cuda").manual_seed(0)
    X, Y = (torch.randn(n, d, device="cuda", generator=gen) + s for s in (0.0, 0.1))
    many = [torch.randn(2000, d, device="cuda", generator=gen) for _ in range(20)]
    kw = dict(n_projections=n_projections, rng=0)

    def gradient(chunk):
        x = X.clone().requires_grad_(True)
        st.sliced_cost(x, Y, chunk_size=chunk, **kw).backward()

    calls = {
        "SW": lambda c: st.sliced_wasserstein(X, Y, chunk_size=c, **kw),
        "SW and its gradient": gradient,
        "Min-SWGG with its plan": lambda c: st.min_swgg(X, Y, return_plan=True, chunk_size=c, **kw),
        "Distances between 20 clouds": lambda c: st.pairwise_sliced_wasserstein(many, chunk_size=c, **kw),
    }
    print(torch.cuda.get_device_name(), "PyTorch", torch.__version__)
    print(f"| | all at once | `chunk_size={chunk_size}` |\n|---|---|---|")
    for name, f in calls.items():
        cells = ["{:.2f} GB, {:.2f} s".format(*measure(lambda: f(chunk))[::-1]) for chunk in (None, chunk_size)]
        print("| " + " | ".join([name, *cells]) + " |", flush=True)


if __name__ == "__main__":
    main()
