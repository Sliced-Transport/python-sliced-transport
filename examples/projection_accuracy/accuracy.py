# SPDX-License-Identifier: MIT
"""How many projections? Automatic choice from a target error, and samplers with a smaller error.

``n_projections="auto"`` or ``AutoProjections(rtol=...)`` adds projections until the confidence interval of
the value is narrow enough. The script checks the error that is really made, then compares samplers.
"""

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sliced_transport as st


def clouds(n, d, shift, seed):
    """Two Gaussian clouds in R^d with different scales along the axes, and a shift."""
    rng = np.random.default_rng(seed)
    scale = np.linspace(0.3, 2.0, d)
    return rng.standard_normal((n, d)) * scale, rng.standard_normal((n, d)) * scale[::-1] + shift


def one_axis_clouds(n, d, seed):
    """Two standard Gaussian clouds, the second one stretched four times along the first axis."""
    X, Y = np.random.default_rng(seed).standard_normal((2, n, d))
    Y[:, 0] *= 4
    return X, Y


def truth(X, Y, L, **options):
    """Reference value from many projections, with the exact mean term."""
    runs = [st.sliced_cost(X, Y, n_projections=L // 10, rng=10_000 + r, **options) for r in range(10)]
    return float(np.mean(runs)) ** 0.5


def check_automatic_choice(X, Y, ref, tolerances, reps, seed):
    """For each target error: the number of projections of a pilot run, and the errors that are really made."""
    rows = []
    for rtol in tolerances:
        rule = st.AutoProjections(rtol=rtol, confidence=0.95, n_max=50_000)
        pilot = st.estimate_n_projections(X, Y, rtol=rtol, p=2, rng=seed, n_max=50_000)
        values = np.array([float(st.sliced_wasserstein(X, Y, n_projections=rule, rng=r)) for r in range(reps)])
        error = np.abs(values - ref) / ref
        rows.append({"d": X.shape[1], "target_relative_error": rtol,
                     "projections_suggested_by_a_pilot": pilot.n_projections,
                     "observed_error_95_percent_quantile": float(np.quantile(error, 0.95)),
                     "share_of_runs_within_target": float(np.mean(error <= rtol))})
    return rows


def compare_directions(X, Y, ref, tolerances, reps):
    """Projections used by the automatic choice and the error really made, for independent and orthogonal directions."""
    rows = []
    for rtol in tolerances:
        rule = st.AutoProjections(rtol=rtol, confidence=0.95, n_max=50_000, power=0.5)
        row = {"d": X.shape[1], "target_relative_error": rtol}
        for name, sampler in (("independent", st.SphereIID()), ("orthogonal", st.SphereOrthogonal())):
            runs = [st.sliced_cost_details(X, Y, n_projections=rule, sampler=sampler, rng=r) for r in range(reps)]
            error = np.abs(np.array([float(r.value) for r in runs]) ** 0.5 - ref) / ref
            row[name] = {"mean_slices_used": float(np.mean([len(r.theta) for r in runs])),
                         "observed_error_95_percent_quantile": float(np.quantile(error, 0.95)),
                         "share_of_runs_within_target": float(np.mean(error <= rtol))}
        rows.append(row)
    return rows


SAMPLERS = {"random, average of the projections": {"split_mean": False},
            "random, weighted mean term (default)": {},
            "orthogonal": {"sampler": st.SphereOrthogonal()},
            "quasi-Monte Carlo (rotated Sobol)": {"sampler": st.GaussianQMC(randomize="rotation")},
            "quasi-Monte Carlo (rotated spiral)": {"sampler": st.SpiralQMC(randomize="rotation")}}


def relative_rmse(X, Y, ref, L, reps, options):
    """Root mean squared relative error of the squared distance over ``reps`` seeds."""
    values = np.array([float(st.sliced_cost(X, Y, n_projections=L, rng=r, **options)) for r in range(reps)])
    return float(np.sqrt(np.mean((values / ref - 1) ** 2)))


def run(quick, seed, out):
    """The three experiments and the figure; returns the numbers."""
    n, reps, L_ref = (100, 5, 5_000) if quick else (300, 100, 200_000)
    tolerances = [0.1, 0.05] if quick else [0.1, 0.05, 0.02, 0.01]
    counts = [8, 32, 128] if quick else [8, 16, 32, 64, 128, 256, 512, 1024]
    automatic = []
    for d in (3, 30):
        X, Y = clouds(n, d, 0.3, seed)
        automatic += check_automatic_choice(X, Y, truth(X, Y, L_ref), tolerances, reps, seed)
    directions = []
    for d in (3, 10) if quick else (3, 10, 30):
        pairs = {"all axes differ": clouds(n, d, 0.3, seed), "one axis differs": one_axis_clouds(n, d, seed)}
        for pair, (X, Y) in pairs.items():
            rows = compare_directions(X, Y, truth(X, Y, L_ref), [0.05] if quick else [0.05, 0.02], reps)
            directions += [{"clouds": pair, **row} for row in rows]

    X, Y = clouds(n, 3, 0.3, seed)
    ref = truth(X, Y, L_ref, sampler=st.GaussianQMC(randomize="rotation")) ** 2
    curves = {name: [relative_rmse(X, Y, ref, L, reps, options) for L in counts] for name, options in SAMPLERS.items()}
    plot(automatic, counts, curves, out / "projection_accuracy.png")
    return {"n": n, "repetitions": reps, "automatic": automatic,
            "independent_or_orthogonal": directions,
            "relative_rmse_of_SW2_squared_d3": {k: dict(zip(map(str, counts), v)) for k, v in curves.items()}}


def plot(automatic, counts, curves, path):
    """Left: observed against target error, with the number of projections. Right: error of the samplers."""
    styles = (dict(color="#56B4E9", marker="o", lw=8, ms=13), dict(color="#0072B2", marker="s", ls="--"),
              dict(color="#E69F00", marker="^"), dict(color="#009E73", marker="D"), dict(color="#CC79A7", marker="v"))
    with plt.rc_context({"font.size": 13, "axes.titlesize": 14, "legend.fontsize": 13}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(10, 6.8))
        targets = [r["target_relative_error"] for r in automatic]
        for d, color, marker, offset, side in ((3, "#0072B2", "o", (-9, 7), "right"), (30, "#D55E00", "s", (9, -15), "left")):
            rows = [r for r in automatic if r["d"] == d]
            x = [r["target_relative_error"] for r in rows]
            y = [r["observed_error_95_percent_quantile"] for r in rows]
            left.plot(x, y, marker=marker, lw=2.8, ms=8, color=color, label=f"d = {d}")
            for r, xi, yi in zip(rows, x, y):
                left.annotate(f"L = {r['projections_suggested_by_a_pilot']}", (xi, yi), xytext=offset, ha=side,
                              textcoords="offset points", fontsize=12, color=color)
        lim = [min(targets) * 0.35, max(targets) * 2.6]
        left.plot(lim, lim, ":", color="0.3", lw=2, label="observed = target")
        left.set(xscale="log", yscale="log", xlim=lim, xlabel="target relative error",
                 ylabel="observed error (95% quantile)", title="automatic number of projections")
        left.legend(frameon=False, loc="upper left")
        for (name, c), style in zip(curves.items(), styles):
            right.plot(counts, c, label=name, **{"lw": 2.6, "ms": 7, **style})
        right.set(xscale="log", yscale="log", xlabel="number of projections",
                  ylabel="relative RMSE of the squared distance", title="samplers in dimension 3")
        fig.tight_layout(rect=(0, 0.17, 1, 1))
        fig.legend(*right.get_legend_handles_labels(), loc="lower center", ncols=2, frameon=False, handlelength=3,
                   title="right panel")
        fig.savefig(path, dpi=150)
        plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="small smoke test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: outputs, or outputs/quick)")
    cfg = ap.parse_args(argv)
    out = cfg.out or HERE / "outputs" / ("quick" if cfg.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    results = run(cfg.quick, cfg.seed, out)
    results["seconds"] = round(time.perf_counter() - start, 1)
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(results, indent=1))
    return results


if __name__ == "__main__":
    main()
