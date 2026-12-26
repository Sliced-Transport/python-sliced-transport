# SPDX-License-Identifier: MIT
"""Accuracy of quasi-Monte Carlo sliced Wasserstein: error vs number of projections L.

Mirrors the approximation-error experiment of Nguyen, Bariletto and Ho,
"Quasi-Monte Carlo for 3D Sliced Wasserstein" (ICLR 2024): the absolute error
of SW_2^2 estimates between two point clouds as a function of L, for i.i.d.
Monte Carlo (SW), orthogonal Monte Carlo, the deterministic QMC sets (GQSW,
EQSW, SQSW, DQSW, CQSW) and their randomized versions (RGQSW / REQSW:
scrambling; RRGQSW, RREQSW, RSQSW, RDQSW, RCQSW: random rotation).

- d = 3: two synthetic 3D point clouds (a noisy torus and a Gaussian blob);
  reference SW_2^2 by a Gauss-Legendre x trapezoid product quadrature on S^2
  with 2 n^2 nodes (n = 200), checked against n = 300.
- general d (default d = 10): Gaussian point clouds; reference = mean of
  32 scrambled Gaussian-Sobol RQMC estimates with 2^15 directions each (its
  standard error is printed).

Deterministic methods report |error|; random ones the RMSE over ``--reps``
seeds. Writes a Markdown table and a PNG (if matplotlib is installed) to
``--out`` (default ``benchmarks/outputs``).

``--few`` compares the randomized samplers with only L = d, 2 d and 4 d
projections, together with the minimal-variance directions of Ni and Huo
(arXiv:2612.35792), and writes ``qmc_few.md``.

Usage::

    python benchmarks/bench_qmc.py                       # d = 3 and d = 10, L = 16 ... 2048
    python benchmarks/bench_qmc.py --reps 20 --Ls 16 64 256 --dims 3
    python benchmarks/bench_qmc.py --few                 # d = 3, 5, 10 and 20
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sliced_transport as st

HERE = Path(__file__).resolve().parent


def clouds_3d(n=500, seed=0):
    rng = np.random.default_rng(seed)
    u, v = rng.uniform(0, 2 * np.pi, (2, n))
    X = np.stack([(2 + 0.6 * np.cos(v)) * np.cos(u), (2 + 0.6 * np.cos(v)) * np.sin(u), 0.6 * np.sin(v)], 1)
    X += 0.05 * rng.normal(size=X.shape)
    Y = rng.normal(size=(n, 3)) @ np.array([[1.2, 0.3, 0.0], [0.0, 0.8, 0.4], [0.0, 0.0, 1.5]]) + [0.5, -0.3, 1.0]
    return X, Y


def clouds_nd(d, n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)) * np.linspace(0.5, 1.5, d)
    Y = rng.normal(size=(n, d)) @ (np.eye(d) + 0.3 * rng.normal(size=(d, d)) / np.sqrt(d)) + 0.5
    return X, Y


def quadrature_s2(n):
    z, w = np.polynomial.legendre.leggauss(n)
    phi = (np.arange(2 * n) + 0.5) * np.pi / n
    Z, PH = np.meshgrid(z, phi, indexing="ij")
    s = np.sqrt(1 - Z ** 2)
    nodes = np.stack([s * np.cos(PH), s * np.sin(PH), Z], -1).reshape(-1, 3)
    return nodes, np.repeat(w / 2, 2 * n) / (2 * n)


def sw2(X, Y, theta):
    """Per-slice W_2^2 (L,) for explicit directions."""
    return st.sliced_cost_details(X, Y, theta=theta).costs


def reference(X, Y, d, seed):
    if d == 3:
        refs = [float(sw2(X, Y, nodes) @ w) for nodes, w in (quadrature_s2(200), quadrature_s2(300))]
        return refs[0], abs(refs[1] - refs[0]), "product quadrature (80k nodes), |diff to 180k nodes|"
    vals = [float(sw2(X, Y, st.GaussianQMC(scramble=True).sample(2 ** 15, d, rng=seed + k, like=X)).mean())
            for k in range(32)]
    return float(np.mean(vals)), float(np.std(vals, ddof=1) / np.sqrt(len(vals))), "RQMC 32 x 2^15, std error"


def methods(d):
    """(label, sampler, random?) in the paper's naming."""
    out = [("SW (iid)", st.SphereIID(), True), ("orthogonal", st.SphereOrthogonal(), True),
           ("GQSW", st.GaussianQMC("sobol"), False), ("GQSW-Halton", st.GaussianQMC("halton"), False)]
    if d == 3:
        out += [("EQSW", st.EqualAreaQMC(), False), ("SQSW", st.SpiralQMC(), False)]
    out += [("DQSW", st.EnergyQMC("distance"), False)] if d == 3 else []
    out += [("CQSW", st.EnergyQMC("coulomb"), False),
            ("RGQSW", st.GaussianQMC(scramble=True), True),
            ("RRGQSW", st.GaussianQMC(randomize="rotation"), True)]
    if d == 3:
        out += [("REQSW", st.EqualAreaQMC(scramble=True), True),
                ("RREQSW", st.EqualAreaQMC(randomize="rotation"), True),
                ("RSQSW", st.SpiralQMC(randomize="rotation"), True),
                ("RDQSW", st.EnergyQMC("distance", randomize="rotation"), True)]
    out += [("RCQSW", st.EnergyQMC("coulomb", randomize="rotation"), True)]
    return out


def run(d, Ls, reps, seed):
    X, Y = clouds_3d(seed=seed) if d == 3 else clouds_nd(d, seed=seed)
    t0 = time.perf_counter()
    ref, ref_err, how = reference(X, Y, d, seed)
    print(f"\nd = {d}: reference SW_2^2 = {ref:.8f} ({how} = {ref_err:.1e}; {time.perf_counter() - t0:.1f} s)")
    rows = []
    for label, sampler, random in methods(d):
        errs = []
        for L in Ls:
            if L > 1024 and d != 3 and isinstance(sampler, st.EnergyQMC):
                errs.append(np.nan)
                continue
            if random:
                rng = np.random.default_rng(seed + 1000)
                v = np.array([float(sw2(X, Y, sampler.sample(L, d, rng=rng, like=X)).mean()) for _ in range(reps)])
                errs.append(float(np.sqrt(np.mean((v - ref) ** 2))))
            else:
                errs.append(abs(float(sw2(X, Y, sampler.sample(L, d, like=X)).mean()) - ref))
        rows.append((label, random, errs))
    return ref, rows


def table(d, Ls, rows, reps):
    head = f"| d = {d} | " + " | ".join(f"L = {L}" for L in Ls) + " | slope |"
    lines = [head, "|" + "---|" * (len(Ls) + 2)]
    for label, random, errs in rows:
        e = np.array(errs)
        ok = np.isfinite(e) & (e > 0)
        slope = np.polyfit(np.log(np.array(Ls)[ok]), np.log(e[ok]), 1)[0] if ok.sum() >= 2 else np.nan
        name = f"{label} (RMSE, {reps} seeds)" if random else label
        lines.append(f"| {name} | " + " | ".join("-" if not np.isfinite(x) else f"{x:.2e}" for x in e)
                     + f" | {slope:.2f} |")
    return "\n".join(lines)


def plot(results, Ls, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: no figure")
        return
    labels = list(dict.fromkeys(label for _, rows in results for label, _, _ in rows))
    colors = {label: plt.cm.tab20(k % 20) for k, label in enumerate(labels)}
    colors["SW (iid)"] = "k"
    fig, axes = plt.subplots(1, len(results), figsize=(7.5 * len(results), 5.2), squeeze=False)
    for ax, (d, rows) in zip(axes[0], results):
        for label, random, errs in rows:
            ax.loglog(Ls, errs, "--" if random else "-", marker="o", ms=3, lw=2.5 if label == "SW (iid)" else 1.3,
                      color=colors[label], label=label + (" (RMSE)" if random else ""))
        ax.loglog(Ls, rows[0][2][0] * (np.array(Ls) / Ls[0]) ** -0.5, ":", color="gray", label="L^-1/2")
        ax.set_xlabel("number of projections L")
        ax.set_ylabel("|error| (solid) or RMSE (dashed) of SW_2^2")
        ax.set_title(f"d = {d}")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7, ncol=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"figure: {path}")


def few_projections(dims, reps, seed):
    """Relative RMSE of SW_2^2 over ``reps`` draws of L = d, 2 d and 4 d directions, as a Markdown table."""
    samplers = {"random": st.SphereIID(), "orthogonal": st.SphereOrthogonal(),
                "Gaussian-Sobol": st.GaussianQMC(randomize="rotation"),
                **{f"`EnergyQMC({e!r})`".replace("'", '"'): st.EnergyQMC(e, randomize="rotation")
                   for e in ("coulomb", "distance", "variance")}}
    lines = ["| $d$ | $L$ | " + " | ".join(samplers) + " |", "|" + "---|" * (len(samplers) + 2)]
    for d in dims:
        X, Y = clouds_3d(seed=seed) if d == 3 else clouds_nd(d, seed=seed)
        like = np.zeros(1)

        def costs(theta, X=X, Y=Y):
            return np.asarray(st.sliced_cost_details(X, Y, theta=theta, split_mean=False).costs)

        many = st.SpiralQMC() if d == 3 else st.SphereOrthogonal()
        ref = costs(many.sample(2 ** 15, d, rng=seed, like=like)).mean()
        for L in (d, 2 * d, 4 * d):
            row = []
            for sampler in samplers.values():
                rng = np.random.default_rng(seed + 1)
                theta = np.concatenate([sampler.sample(L, d, rng=rng, like=like) for _ in range(reps)])
                row.append(np.sqrt(((costs(theta).reshape(reps, L).mean(1) / ref - 1) ** 2).mean()))
            lines.append(f"| {d} | {L} | " + " | ".join(f"{100 * e:.2g}%" for e in row) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dims", type=int, nargs="+", default=None, help="default: 3 10, or 3 5 10 20 with --few")
    ap.add_argument("--few", action="store_true", help="compare the randomized samplers with L = d, 2 d and 4 d")
    ap.add_argument("--Ls", type=int, nargs="+", default=[16, 32, 64, 128, 256, 512, 1024, 2048])
    ap.add_argument("--reps", type=int, default=None, help="seeds per random method (default: 50, or 500 with --few)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=HERE / "outputs")
    args = ap.parse_args(argv)
    args.dims = args.dims or ([3, 5, 10, 20] if args.few else [3, 10])
    args.reps = args.reps or (500 if args.few else 50)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.few:
        head = f"# Few projections: relative RMSE of SW_2^2 over {args.reps} draws (seed = {args.seed})"
        text = few_projections(args.dims, args.reps, args.seed)
        (args.out / "qmc_few.md").write_text(f"{head}\n\n{text}\n", encoding="utf-8", newline="\n")
        print(text)
        return
    results, md = [], [f"# QMC sliced Wasserstein: SW_2^2 error vs L (reps = {args.reps}, seed = {args.seed})", ""]
    for d in args.dims:
        ref, rows = run(d, args.Ls, args.reps, args.seed)
        t = table(d, args.Ls, rows, args.reps)
        print(t)
        md += [f"reference SW_2^2 = {ref:.8f}", "", t, ""]
        results.append((d, rows))
    (args.out / "qmc_error.md").write_text("\n".join(md), encoding="utf-8")
    print(f"table: {args.out / 'qmc_error.md'}")
    plot(results, args.Ls, args.out / "qmc_error.png")


if __name__ == "__main__":
    main()
