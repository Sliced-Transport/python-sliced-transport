# SPDX-License-Identifier: MIT
"""Benchmark the JAX backend of ``solve_line`` on CPU.

Compares, per (L, n, m) configuration:
  sliced_transport.jit     jax.jit(solve_line(...).cost)
  pot         ot.wasserstein_1d on jax arrays (eager; POT dispatches op by op)
  pot.jit     jax.jit(ot.wasserstein_1d)

Times are medians over ``--repeats`` runs after one warm-up call (compile time
reported separately for sliced_transport.jit). Usage:

    python benchmarks/bench_jax.py [--p 2] [--repeats 20] [--seed 0] [--float32]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import types

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

CONFIGS = [
    (1, 1_000, 1_000, False),
    (1, 100_000, 100_000, False),
    (128, 1_000, 1_000, False),
    (128, 10_000, 10_000, False),
    (1, 1_000, 750, True),
    (1, 100_000, 75_000, True),
    (128, 1_000, 750, True),
    (128, 10_000, 7_500, True),
]


def enable_pot_jax(jax, jnp):
    """Make POT 0.9.6 accept jax arrays with jax >= 0.8 (see tests/test_backend_jax.py)."""
    import jax.scipy.special as jspecial
    import ot.backend as ob

    if ob.jax:
        return
    from jax.extend.backend import get_backend

    ob.jax, ob.jnp, ob.jspecial = jax, jnp, jspecial
    ob.xla_bridge = types.SimpleNamespace(get_backend=get_backend)
    ob.jax_new_version = True
    ob.JaxBackend.__type__ = jax.Array
    ob.JaxBackend._change_device = lambda self, a, type_as: a
    ob._BACKEND_IMPLEMENTATIONS.append(ob.JaxBackend)


def timeit(fn, args, repeats):
    import jax

    t0 = time.perf_counter()
    jax.block_until_ready(fn(*args))
    first = time.perf_counter() - t0
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args))
        times.append(time.perf_counter() - t0)
    return float(np.median(times)), first


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--p", type=float, default=2.0)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--float32", action="store_true", help="disable jax_enable_x64")
    args = parser.parse_args(argv)

    import jax

    jax.config.update("jax_enable_x64", not args.float32)
    import jax.numpy as jnp
    import ot

    from sliced_transport import solve_line

    enable_pot_jax(jax, jnp)
    p = args.p
    dtype = jnp.float32 if args.float32 else jnp.float64
    print(f"jax {jax.__version__} ({jax.default_backend()}), POT {ot.__version__}, p={p}, "
          f"dtype={jnp.dtype(dtype).name}, repeats={args.repeats}, seed={args.seed}")

    st_jit = jax.jit(lambda u, v, a, b: solve_line(u, v, a, b, cost=p).cost)
    pot_eager = lambda u, v, a, b: ot.wasserstein_1d(u.T, v.T, a, b, p=p)
    pot_jit = jax.jit(pot_eager)

    rng = np.random.default_rng(args.seed)
    header = f"{'L':>4} {'n':>7} {'m':>7} {'weights':>8} | {'st.jit':>9} {'(compile)':>9} | " \
             f"{'pot':>9} {'pot.jit':>9} | {'max|rel diff| vs pot':>20}"
    print(header)
    print("-" * len(header))
    for L, n, m, weighted in CONFIGS:
        U = jnp.asarray(rng.normal(size=(L, n)), dtype)
        V = jnp.asarray(rng.normal(size=(L, m)) + 0.3, dtype)
        if weighted:
            a, b = rng.random(n) + 0.1, rng.random(m) + 0.1
            a, b = jnp.asarray(a / a.sum(), dtype), jnp.asarray(b / b.sum(), dtype)
        else:
            a = b = None
        t_st, first = timeit(st_jit, (U, V, a, b), args.repeats)
        t_pot, _ = timeit(pot_eager, (U, V, a, b), max(3, args.repeats // 4))
        t_potj, _ = timeit(pot_jit, (U, V, a, b), args.repeats)
        ref = np.asarray(pot_jit(U, V, a, b), dtype=np.float64)
        diff = np.max(np.abs(np.asarray(st_jit(U, V, a, b), dtype=np.float64) - ref) / np.abs(ref))
        ms = lambda t: f"{1e3 * t:.3f}"
        print(f"{L:>4} {n:>7} {m:>7} {'yes' if weighted else 'uniform':>8} | {ms(t_st):>9} {ms(first):>9} | "
              f"{ms(t_pot):>9} {ms(t_potj):>9} | {diff:>20.2e}")
    print("times in ms (median); '(compile)' is the first sliced_transport.jit call including tracing + compilation")


if __name__ == "__main__":
    main()
