# SPDX-License-Identifier: MIT
"""Nonparametric two-sample permutation tests with sliced Wasserstein statistics.

H0: P = Q versus H1: P != Q, from X ~ P (n, d) and Y ~ Q (n, d).

Statistics (all computed on the pooled sample Z = [X; Y] for the observed
labelling and B random relabellings at once):

- sliced Wasserstein SW_2 from ``sliced_transport`` with the Mean reducer (L = 50 and
  L = 500), Max reducer (max-sliced over the L = 500 random projections) and Softmax
  reducer (energy-based SW). The SAME directions theta are used for the
  observed statistic and every permutation;
- ablation: SW_2 (L = 50) with fresh directions for every permutation;
- baselines: energy distance and Gaussian-kernel MMD^2 (median heuristic),
  implemented directly; exact W_2 (n = 50 only, a CPU Python loop over
  permutations; ``ot.emd2`` or, by default, the equivalent assignment problem).

Batching: the pooled sample is projected once (L, 2n); a permutation is just
a gather of the projected coordinates, so all B + 1 relabellings form a
(B + 1, L, n) batch for ``sliced_transport.solve_line`` (batched over leading axes) and
the PST reducers (which reduce the last axis). The runtime experiment also times
``torch.func.vmap`` / ``jax.vmap`` over ``sliced_transport.sliced_wasserstein`` and a plain
Python loop. ``minimal_two_sample.py`` shows the shortest way: one call on a batch.

Experiments: (1) type I error under H0, (2) power curves for a mean shift, a
scale change and a correlation change, d in {2, 10, 50}, n in {50, 200},
(3) runtime per test. Outputs go to ``outputs/``.

Usage:
    python two_sample.py            # full run (a few minutes on an RTX 3060)
    python two_sample.py --quick    # smoke test (< 30 s)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
import sliced_transport as st

ALTERNATIVES = {
    "mean shift": ([0.0, 0.25, 0.5, 0.75, 1.0], r"$\|\mu_Y - \mu_X\|$"),
    "scale": ([0.0, 0.1, 0.2, 0.35, 0.5], r"$\sigma_Y - 1$"),
    "correlation": ([0.0, 0.1, 0.2, 0.35, 0.5], r"equicorrelation $\rho$ of $Y$"),
}
STAT_ORDER = ["SW2 L=50", "SW2 L=500", "Max-SW2 L=500", "EBSW2 L=500", "SW2 L=50 resampled",
              "Energy dist.", "MMD (median)", "W2 exact"]


def sample_pair(rng: np.random.Generator, alt: str, effect: float, n: int, d: int):
    """X ~ N(0, I_d); Y ~ N(0, I_d) moved by ``effect`` along alternative ``alt``."""
    X = rng.standard_normal((n, d))
    G = rng.standard_normal((n, d))
    if effect == 0.0:
        return X, G
    if alt == "mean shift":
        return X, G + effect / np.sqrt(d)
    if alt == "scale":
        return X, (1.0 + effect) * G
    if alt == "correlation":
        common = rng.standard_normal((n, 1))
        return X, np.sqrt(1.0 - effect) * G + np.sqrt(effect) * common
    raise ValueError(alt)


def permutations(rng: np.random.Generator, B: int, N: int) -> np.ndarray:
    """(B + 1, N) index array; row 0 is the identity (the observed labelling)."""
    idx = np.tile(np.arange(N), (B + 1, 1))
    idx[1:] = rng.permuted(idx[1:], axis=1)
    return idx


def test_seed(seed: int, *key) -> np.random.SeedSequence:
    """Deterministic per-test seed from the master seed and the experiment cell."""
    return np.random.SeedSequence([seed, *[int(k) for k in key]])


def sliced_stats(Z, perm, n, theta, L_small, p=2.0):
    """SW variants for all relabellings at once, with fixed directions ``theta`` (L, d).

    Returns name -> (B + 1,) tensor. One batched 1D solve gives the per-projection
    W_p^p (B + 1, L); the reducers then combine the last axis.
    """
    P = st.Linear()(Z, theta)
    U = P[:, perm[:, :n]].transpose(0, 1)
    V = P[:, perm[:, n:]].transpose(0, 1)
    c = st.solve_line(U, V, cost=p).cost
    q = 1.0 / p
    return {
        "SW2 L=50": st.Mean()(c[:, :L_small]) ** q,
        "SW2 L=500": st.Mean()(c) ** q,
        "Max-SW2 L=500": st.Max()(c) ** q,
        "EBSW2 L=500": st.Softmax()(c) ** q,
    }


def sliced_resampled(Z, perm, n, L, gen, p=2.0):
    """SW_p with fresh directions for each relabelling (ablation of the shared-theta design)."""
    Bp1, d = perm.shape[0], Z.shape[1]
    theta = st.SphereIID().sample(Bp1 * L, d, rng=gen, like=Z).reshape(Bp1, L, d)
    P = theta @ Z.T
    idx = perm[:, None, :].expand(Bp1, L, perm.shape[1])
    Pp = torch.gather(P, 2, idx)
    c = st.solve_line(Pp[..., :n], Pp[..., n:], cost=p).cost
    return st.Mean()(c) ** (1.0 / p)


def kernel_stats(Z, perm, n):
    """Energy distance and biased MMD^2 (Gaussian kernel, median heuristic), batched.

    With label weights w_x = 1{i in X}/n, w_y = 1{i in Y}/m for every
    relabelling, both are quadratic forms of the pooled distance / kernel matrix.
    """
    N = Z.shape[0]
    D = torch.cdist(Z, Z, compute_mode="donot_use_mm_for_euclid_dist")
    inX = torch.zeros(perm.shape, dtype=Z.dtype, device=Z.device)
    inX.scatter_(1, perm[:, :n], 1.0)
    wx, wy = inX / n, (1.0 - inX) / (N - n)

    def quad(M):
        Mx, My = wx @ M, wy @ M
        return (Mx * wx).sum(1), (My * wy).sum(1), (Mx * wy).sum(1)

    xx, yy, xy = quad(D)
    energy = 2 * xy - xx - yy
    h2 = torch.median(D[torch.triu_indices(N, N, 1, device=Z.device).unbind()]) ** 2
    K = torch.exp(-D ** 2 / (2 * h2))
    xx, yy, xy = quad(K)
    return {"Energy dist.": energy, "MMD (median)": xx + yy - 2 * xy}


def emd_stat(Znp, perm_np, n, solver="emd"):
    """Exact W_2 for every relabelling (Python loop, CPU, float64).

    ``solver="emd"`` uses ot.emd2 (network simplex). ``solver="lsa"`` uses
    scipy's linear_sum_assignment, valid only for n == m with uniform weights
    (then an optimal plan is a permutation): same value, ~3x faster.
    """
    C = ((Znp[:, None, :] - Znp[None, :, :]) ** 2).sum(-1)
    m = Znp.shape[0] - n
    if solver == "lsa":
        from scipy.optimize import linear_sum_assignment
        if m != n:
            raise ValueError("solver='lsa' needs n == m")

        def w22(M):
            i, j = linear_sum_assignment(M)
            return M[i, j].mean()
    else:
        import ot
        a, b = np.full(n, 1.0 / n), np.full(m, 1.0 / m)

        def w22(M):
            return ot.emd2(a, b, M)
    return np.sqrt([w22(C[np.ix_(pi[:n], pi[n:])]) for pi in perm_np])


def run_test(X, Y, ss: np.random.SeedSequence, cfg, device):
    """All statistics' permutation p-values for one dataset; returns name -> p."""
    s_perm, s_theta, s_res = ss.spawn(3)
    n = X.shape[0]
    Znp = np.concatenate([X, Y])
    perm_np = permutations(np.random.default_rng(s_perm), cfg.perms, Znp.shape[0])
    Z = torch.as_tensor(Znp, dtype=torch.float32, device=device)
    perm = torch.as_tensor(perm_np, device=device)
    theta_seed = int(s_theta.generate_state(1)[0])
    theta = st.SphereIID().sample(cfg.L_large, Z.shape[1], rng=theta_seed, like=Z)
    stats = sliced_stats(Z, perm, n, theta, cfg.L_small)
    gen = torch.Generator().manual_seed(int(s_res.generate_state(1)[0]))
    stats["SW2 L=50 resampled"] = sliced_resampled(Z, perm, n, cfg.L_small, gen)
    stats.update(kernel_stats(Z, perm, n))
    out = {k: pvalue(v.double().cpu().numpy()) for k, v in stats.items()}
    if n <= cfg.emd_max_n:
        out["W2 exact"] = pvalue(emd_stat(Znp, perm_np, n, cfg.exact_solver))
    return out


def pvalue(T: np.ndarray) -> float:
    """Permutation p-value (1 + #{b : T_b >= T_obs}) / (B + 1); T[0] is observed."""
    return float(np.mean(T >= T[0]))


def rejection_rates(alt, eff_idx, effect, n, d, reps, cfg, device):
    """Fraction of rejections at level alpha over ``reps`` datasets, per statistic."""
    alt_id = list(ALTERNATIVES).index(alt) if effect != 0.0 else 99
    rej = {}
    for r in range(reps):
        ss = test_seed(cfg.seed, alt_id, eff_idx, n, d, r)
        X, Y = sample_pair(np.random.default_rng(ss.spawn(1)[0]), alt, effect, n, d)
        for k, pv in run_test(X, Y, ss, cfg, device).items():
            rej.setdefault(k, []).append(pv <= cfg.alpha)
    return {k: (int(np.sum(v)), len(v)) for k, v in rej.items()}


def binom_ci(k, N, level=0.95):
    from scipy.stats import binomtest
    ci = binomtest(k, N).proportion_ci(confidence_level=level, method="exact")
    return ci.low, ci.high


def experiment_type1(cfg, device):
    rows = {}
    for n in cfg.ns:
        for d in cfg.ds:
            t0 = time.perf_counter()
            rows[(n, d)] = rejection_rates("null", 0, 0.0, n, d, cfg.reps_null, cfg, device)
            print(f"  H0 n={n} d={d}: {cfg.reps_null} reps in {time.perf_counter() - t0:.1f}s", flush=True)
    return rows


def experiment_power(cfg, device, null_rows):
    res = {}
    for alt, (grid, _) in ALTERNATIVES.items():
        for n in cfg.ns:
            for d in cfg.ds:
                t0 = time.perf_counter()
                for e, eff in enumerate(grid):
                    if eff == 0.0:
                        k_n = null_rows[(n, d)]
                        res[(alt, n, d, eff)] = {k: k_ / N for k, (k_, N) in k_n.items()}
                        continue
                    rr = rejection_rates(alt, e, eff, n, d, cfg.reps, cfg, device)
                    res[(alt, n, d, eff)] = {k: k_ / N for k, (k_, N) in rr.items()}
                print(f"  {alt} n={n} d={d}: {time.perf_counter() - t0:.1f}s", flush=True)
    return res


def _timed(fn, device, repeat):
    fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeat):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / repeat


def experiment_runtime(cfg, device):
    """Seconds per full permutation test (B + 1 statistic evaluations), d = 10, L = cfg.L_large."""
    d, L, B = 10, cfg.L_large, cfg.perms
    rows = {}
    for n in cfg.ns:
        rng = np.random.default_rng(test_seed(cfg.seed, 7, n).spawn(1)[0])
        Znp = rng.standard_normal((2 * n, d))
        perm_np = permutations(rng, B, 2 * n)
        Z = torch.as_tensor(Znp, dtype=torch.float32, device=device)
        perm = torch.as_tensor(perm_np, device=device)
        theta = st.SphereIID().sample(L, d, rng=0, like=Z)
        Xs, Ys = Z[perm[:, :n]], Z[perm[:, n:]]
        r = {}

        def loop():
            return torch.stack([st.sliced_wasserstein(Xs[b], Ys[b], theta=theta) for b in range(B + 1)])
        vm = torch.func.vmap(lambda x, y: st.sliced_wasserstein(x, y, theta=theta))
        reps = 3 if cfg.quick else 5
        r[f"SW2 st loop ({device.type})"] = _timed(loop, device, 3)
        r[f"SW2 torch.func.vmap(sliced_transport.sliced_wasserstein) ({device.type})"] = _timed(lambda: vm(Xs, Ys), device, reps)
        r[f"SW2 project once + batched solve_line ({device.type})"] = _timed(
            lambda: sliced_stats(Z, perm, n, theta, cfg.L_small), device, reps)
        if device.type == "cuda":
            cpu = torch.device("cpu")
            Zc, pc, thc = Z.cpu(), perm.cpu(), theta.cpu()
            r["SW2 project once + batched solve_line (cpu)"] = _timed(
                lambda: sliced_stats(Zc, pc, n, thc, cfg.L_small), cpu, reps)
        try:
            r["SW2 jax.jit(jax.vmap(sliced_transport.sliced_wasserstein)) (jax cpu)"] = _time_jax(Znp, perm_np, n, theta, 2)
        except ImportError:
            pass
        r[f"Energy + MMD batched ({device.type})"] = _timed(lambda: kernel_stats(Z, perm, n), device, reps)
        if n <= cfg.emd_max_n:
            for solver, label in [("emd", "ot.emd2"), ("lsa", "linear_sum_assignment")]:
                r[f"W2 exact {label} loop (cpu)"] = _timed(lambda: emd_stat(Znp, perm_np, n, solver),
                                                           torch.device("cpu"), 2)
        rows[n] = r
        print(f"  runtime n={n} done", flush=True)
    return rows


def _time_jax(Znp, perm_np, n, theta, reps):
    import jax
    import jax.numpy as jnp
    Zj, pj, thj = jnp.asarray(Znp, jnp.float32), jnp.asarray(perm_np), jnp.asarray(theta.cpu().numpy())
    f = jax.jit(jax.vmap(lambda pi: st.sliced_wasserstein(Zj[pi[:n]], Zj[pi[n:]], theta=thj)))
    f(pj).block_until_ready()
    t0 = time.perf_counter()
    for _ in range(reps):
        f(pj).block_until_ready()
    return (time.perf_counter() - t0) / reps


def write_type1_table(rows, cfg, out):
    stats = [s for s in STAT_ORDER if any(s in r for r in rows.values())]
    lines = [f"Type I error at alpha={cfg.alpha} ({cfg.reps_null} repetitions, B={cfg.perms}); "
             "rate [95% Clopper-Pearson CI]", "",
             "| statistic | " + " | ".join(f"n={n}, d={d}" for n, d in rows) + " |",
             "|---|" + "---|" * len(rows)]
    for s in stats:
        cells = []
        for key in rows:
            if s not in rows[key]:
                cells.append("-")
                continue
            k, N = rows[key][s]
            lo, hi = binom_ci(k, N)
            cells.append(f"{k / N:.3f} [{lo:.3f}, {hi:.3f}]")
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    (out / "type1_error.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def write_runtime_table(rows, cfg, out):
    ns = list(rows)
    methods = list(dict.fromkeys(m for r in rows.values() for m in r))
    lines = [f"Seconds per permutation test (B={cfg.perms} permutations + observed, d=10, L={cfg.L_large}; "
             f"GPU: {torch.cuda.get_device_name() if torch.cuda.is_available() else 'none'})", "",
             "| method | " + " | ".join(f"n={n}" for n in ns) + " |", "|---|" + "---|" * len(ns)]
    for m in methods:
        lines.append(f"| {m} | " + " | ".join(f"{rows[n][m]:.4f}" if m in rows[n] else "-" for n in ns) + " |")
    (out / "runtime.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


STYLE = {
    "SW2 L=500": dict(color="#0072B2", marker="o", lw=6, ms=10),
    "SW2 L=50": dict(color="#E69F00", marker="s", ls="--"), "Max-SW2 L=500": dict(color="#009E73", marker="^"),
    "Energy dist.": dict(color="#D55E00", marker="D"), "MMD (median)": dict(color="#CC79A7", marker="v", ls="--"),
    "W2 exact": dict(color="0.3", marker="*", ls=":", ms=11),
}


def stat_label(name):
    """Name of a statistic with mathematical symbols, for the figures."""
    for plain, math in (("Max-SW2", r"$\mathrm{Max\text{-}SW}_2$"), ("EBSW2", r"$\mathrm{EBSW}_2$"),
                        ("SW2", r"$\mathrm{SW}_2$"), ("W2", "$W_2$")):
        if plain in name:
            return name.replace(plain, math).replace("L=", "L = ")
    return name


def plot_power(res, cfg, out):
    """Power against the size of the change: one row per change, one column per dimension, one file per sample size."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    paths = []
    for n in cfg.ns:
        with plt.rc_context({"font.size": 13, "axes.titlesize": 14, "legend.fontsize": 13}):
            fig, axes = plt.subplots(len(ALTERNATIVES), len(cfg.ds), figsize=(10, 11), squeeze=False, sharey=True)
            for row, (alt, (grid, xlabel)) in zip(axes, ALTERNATIVES.items()):
                for ax, d in zip(row, cfg.ds):
                    for s, style in STYLE.items():
                        ys = [res[(alt, n, d, e)].get(s) for e in grid]
                        if ys[0] is not None:
                            ax.plot(grid, ys, label=stat_label(s), **{"lw": 2.6, "ms": 7, **style})
                    ax.axhline(cfg.alpha, color="0.5", lw=1.5, ls=":")
                    ax.set(title=f"{alt}, $d = {d}$", xlabel=xlabel, ylim=(-0.03, 1.05))
                row[0].set_ylabel("power")
            fig.suptitle(rf"$n = m = {n}$, level $\alpha = {cfg.alpha}$ (dotted), {cfg.reps} datasets per point", fontsize=14)
            fig.tight_layout(rect=(0, 0.07, 1, 1))
            fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncols=3, frameon=False, handlelength=3)
            path = out / f"power_n{n}.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
        paths.append(path)
    return paths


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="smoke test: tiny grid (< 30 s)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--perms", type=int, default=200, help="B, number of permutations")
    ap.add_argument("--reps", type=int, default=60, help="datasets per power point")
    ap.add_argument("--reps-null", type=int, default=300, help="datasets per type-I-error cell")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--L-small", type=int, default=50)
    ap.add_argument("--L-large", type=int, default=500)
    ap.add_argument("--ns", type=int, nargs="+", default=[50, 200])
    ap.add_argument("--ds", type=int, nargs="+", default=[2, 10, 50])
    ap.add_argument("--emd-max-n", type=int, default=50, help="exact W2 (CPU loop) only for n <= this")
    ap.add_argument("--exact-solver", default="lsa", choices=["lsa", "emd"],
                    help="exact W2 solver: scipy assignment (same value for n == m, faster) or ot.emd2")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--skip", nargs="*", default=[], choices=["type1", "power", "runtime"])
    ap.add_argument("--out", default=str(HERE / "outputs"))
    cfg = ap.parse_args(argv)
    if cfg.quick:
        cfg.perms, cfg.reps, cfg.reps_null = 99, 6, 20
        cfg.ns, cfg.ds = [50], [2, 10]
        cfg.out = str(Path(cfg.out) / "quick")
    return cfg


def main(argv=None):
    cfg = parse_args(argv)
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(cfg).items() if k != "out"}
    (out / "config.json").write_text(json.dumps({**config, "torch": torch.__version__, "st": st.__version__}, indent=2))
    print(f"config: {vars(cfg)}", flush=True)
    t0 = time.perf_counter()
    if "type1" not in cfg.skip or "power" not in cfg.skip:
        null_rows = experiment_type1(cfg, device)
        write_type1_table(null_rows, cfg, out)
        if "power" not in cfg.skip:
            res = experiment_power(cfg, device, null_rows)
            with open(out / "power.json", "w") as f:
                json.dump([{"alternative": a, "n": n, "d": d, "effect": e, "power": p}
                           for (a, n, d, e), p in res.items()], f, indent=1)
            for p in plot_power(res, cfg, out):
                print(f"wrote {p}")
    if "runtime" not in cfg.skip:
        write_runtime_table(experiment_runtime(cfg, device), cfg, out)
    print(f"total {time.perf_counter() - t0:.1f}s; outputs in {out}")


if __name__ == "__main__":
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    main()
