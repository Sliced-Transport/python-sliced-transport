# SPDX-License-Identifier: MIT
"""Benchmark the Sinkhorn iterations of sliced-regularized OT (SROT) against standard Sinkhorn.

For point clouds X ~ N(0, I_d), Y ~ N(1, I_d / 4) (n points each, uniform
weights, squared Euclidean cost) and eps = eps_rel * mean(C), compares

- ``SR``:   the solver of ``sliced_transport.sliced_regularized_ot`` with the sliced reference plan
  (``sliced_transport.sliced_reference_plan``, L projections, delta = 1e-8);
- ``EOT``:  the same solver with the independent reference a b^T
  (standard entropic OT, same code path);
- ``POT``:  ``ot.sinkhorn`` (``ot.bregman.sinkhorn_log`` when the Gibbs
  kernel underflows), on the same arrays (numpy on CPU, torch on CUDA).

Reported per method: iterations to reach a marginal error of ``--tol``
(ours: max-norm of both marginal violations, checked every ``--check-every``
iterations; POT: its own criterion, the 2-norm of the column-marginal
violation, checked every 10 iterations), wall time (median of ``--reps``;
SR includes building the reference plan, also shown separately), the
transport cost <P, C> relative to the exact OT cost and, for n <=
``--l1-max-n``, the L1 distance of the plan to the exact OT plan
(``ot.emd``). ``--log-domain auto`` uses plain scaling iterations when the
kernel exp(-C / eps) does not underflow and the log-domain iterations
otherwise; CPU cases that need the log domain are skipped above
``--cpu-max-n-log`` (numpy log-sum-exp over n^2 entries is slow). CPU runs
use numpy arrays, CUDA runs torch float64 tensors.

Usage::

    python benchmarks/bench_regularized.py                      # cpu + cuda, n in {500, 2000, 5000}, d = 2
    python benchmarks/bench_regularized.py --devices cuda --sizes 500 2000 --eps-rel 0.1 0.01
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sliced_transport as st
from sliced_transport import regularized as reg

try:
    import ot
except ImportError:
    ot = None


def solve(a, b, C, pi_ref, eps, **kw):
    """(plan, log) of the internal Sinkhorn solver for a given cost matrix and reference."""
    nx, a, b, C, pi_ref = reg._prepare_sinkhorn(a, b, C, pi_ref, eps, kw["n_iter"], kw["check_every"])
    return reg._sinkhorn(nx, a, b, C, pi_ref, eps, **kw)[:2]


def make_data(n, d, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    Y = 0.5 * rng.normal(size=(n, d)) + 1.0
    return X, Y


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def timed(fn, device, reps):
    times, out = [], None
    for _ in range(reps):
        sync(device)
        t0 = time.perf_counter()
        out = fn()
        sync(device)
        times.append(time.perf_counter() - t0)
    return statistics.median(times), out


def to_np(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def run_case(n, d, eps_rel, device, args, exact_cache):
    X, Y = make_data(n, d, args.seed)
    a = np.full(n, 1.0 / n)
    C_np = st.sqeuclidean_cost(X, Y)
    eps = float(eps_rel * C_np.mean())
    underflow = bool((np.exp(-C_np / eps) == 0).any())
    log_domain = {"auto": underflow, "on": True, "off": False}[args.log_domain]
    if device == "cpu" and log_domain and n > args.cpu_max_n_log:
        return []
    if device == "cuda":
        conv = lambda z: torch.as_tensor(z, device="cuda")
    else:
        conv = lambda z: z
    Xb, Yb, ab, Cb = conv(X), conv(Y), conv(a), conv(C_np)
    theta = conv(st.SphereIID().sample(args.n_projections, d, rng=args.seed, like=X))
    indep = ab[:, None] * ab[None, :]
    kw = dict(n_iter=args.max_iter, tol=args.tol, check_every=args.check_every, log_domain=log_domain,
              return_log=True, warn=False)

    rows = []
    t_ref, pi_ref = timed(lambda: st.sliced_reference_plan(Xb, Yb, theta=theta, delta=1e-8), device, args.reps)
    t_sr, (P_sr, log_sr) = timed(lambda: solve(ab, ab, Cb, pi_ref, eps, **kw), device, args.reps)
    rows.append(("SR", t_ref + t_sr, log_sr["n_iter"], float(log_sr["err"]), P_sr, pi_ref))
    t_e, (P_e, log_e) = timed(lambda: solve(ab, ab, Cb, indep, eps, **kw), device, args.reps)
    rows.append(("EOT", t_e, log_e["n_iter"], float(log_e["err"]), P_e, None))
    if ot is not None:
        method = "sinkhorn_log" if log_domain else "sinkhorn"

        def pot():
            return ot.sinkhorn(ab, ab, Cb, eps, method=method, numItermax=args.max_iter, stopThr=args.tol,
                               log=True)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t_p, (P_p, log_p) = timed(pot, device, args.reps)
        P_p_np = to_np(P_p)
        err_p = max(np.abs(P_p_np.sum(1) - a).max(), np.abs(P_p_np.sum(0) - a).max())
        rows.append(("POT", t_p, int(log_p.get("niter", -1)), err_p, P_p, None))

    G, exact = None, None
    if ot is not None and n <= args.l1_max_n:
        if (n, d) not in exact_cache:
            G = ot.emd(a, a, C_np, numItermax=10_000_000)
            exact_cache[(n, d)] = (G, float((G * C_np).sum()))
        G, exact = exact_cache[(n, d)]
    out = []
    for name, t, it, err, P, ref in rows:
        P = to_np(P)
        rec = dict(device=device, n=n, d=d, eps_rel=eps_rel, eps=eps, method=name, log_domain=log_domain,
                   time_s=t, iters=it, err=err, cost=float((P * C_np).sum()))
        if name == "SR":
            rec["ref_time_s"] = t_ref
        if exact is not None:
            rec["cost_rel_gap"] = (rec["cost"] - exact) / exact
        if G is not None:
            rec["l1_to_exact"] = float(np.abs(P - G).sum())
            if ref is not None:
                rec["l1_ref_to_exact"] = float(np.abs(to_np(ref) - G).sum())
        out.append(rec)
    return out


def fmt(rec):
    l1 = rec.get("l1_to_exact")
    gap = rec.get("cost_rel_gap")
    extra = f"  (pi_ref L1 {rec['l1_ref_to_exact']:.3f}, ref {rec['ref_time_s'] * 1e3:.0f} ms)" \
        if "l1_ref_to_exact" in rec else ""
    return (f"{rec['device']:>4} n={rec['n']:>5} d={rec['d']:>2} eps_rel={rec['eps_rel']:<6g} "
            f"{rec['method']:<4}{'(log)' if rec['log_domain'] else '     '} "
            f"iters={rec['iters']:>6} err={rec['err']:.1e} time={rec['time_s'] * 1e3:9.1f} ms "
            f"gap={'   n/a  ' if gap is None else f'{gap:8.2e}'} "
            f"L1={'  n/a' if l1 is None else f'{l1:.3f}'}{extra}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", type=int, nargs="+", default=[500, 2000, 5000])
    p.add_argument("--dims", type=int, nargs="+", default=[2])
    p.add_argument("--eps-rel", type=float, nargs="+", default=[0.1, 0.01, 0.001])
    p.add_argument("--devices", nargs="+", default=["cpu", "cuda"])
    p.add_argument("--n-projections", type=int, default=50)
    p.add_argument("--tol", type=float, default=1e-6)
    p.add_argument("--max-iter", type=int, default=5000)
    p.add_argument("--check-every", type=int, default=10)
    p.add_argument("--log-domain", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--l1-max-n", type=int, default=2000, help="largest n for the exact plan (ot.emd)")
    p.add_argument("--cpu-max-n", type=int, default=5000, help="largest n run on the CPU")
    p.add_argument("--cpu-max-n-log", type=int, default=500,
                   help="largest n run on the CPU when the log-domain iterations are needed (slow in numpy)")
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", type=str, default=None, help="write all records to this file")
    args = p.parse_args(argv)
    devices = [dv for dv in args.devices if dv != "cuda" or torch.cuda.is_available()]
    print(f"torch {torch.__version__}, POT {getattr(ot, '__version__', 'n/a')}, devices {devices}, "
          f"tol {args.tol}, max_iter {args.max_iter}, L {args.n_projections}, seed {args.seed}")
    records, exact_cache = [], {}
    if "cuda" in devices:
        run_case(64, 2, 0.1, "cuda", args, {})
    for n in args.sizes:
        for d in args.dims:
            for eps_rel in args.eps_rel:
                for device in devices:
                    if device == "cpu" and n > args.cpu_max_n:
                        continue
                    for rec in run_case(n, d, eps_rel, device, args, exact_cache):
                        print(fmt(rec), flush=True)
                        records.append(rec)
    if args.json:
        Path(args.json).write_text(json.dumps(records, indent=1))


if __name__ == "__main__":
    main()
