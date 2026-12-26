# SPDX-License-Identifier: MIT
"""Monitor a table that arrives in weekly batches: raise an alarm when it drifts, and name the columns.

A reference table is compared with every new batch. One score is the largest 1D Wasserstein distance over many projections:
the columns themselves, and random mixtures of decorrelated columns. Scaling, decorrelation and alarm threshold are
fitted on the reference only. The drifts are added to the breast cancer table of scikit-learn, so the answer is known.

Usage: python tabular_drift.py [--quick]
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
from scipy.stats import ks_2samp
from sklearn.datasets import load_breast_cancer

import sliced_transport as st

BLUE, RED = "#0072B2", "#D55E00"
COLUMNS = ["radius", "texture", "area", "smoothness", "compactness", "concavity", "symmetry", "fractal dimension"]
DRIFTS = {"none": None, "shift": "texture", "spread": "smoothness", "join, 50%": "concavity", "join, 100%": "concavity"}
OURS, ALONE, ALL_KS = "SW, columns + mixtures", "columns alone", "KS per column"
D, N_REF, N_BATCH, LEVEL = len(COLUMNS), 300, 60, 0.01


def load_table():
    """The eight columns (569, 8) in their original units."""
    data = load_breast_cancer()
    names = [str(n) for n in data.feature_names]
    return data.data[:, [names.index("mean " + c) for c in COLUMNS]]


def add_drift(batch, drift, std, rng):
    """A drifted copy of a batch (n, 8); ``std`` is the spread of the columns in the reference."""
    B = batch.copy()
    if drift == "shift":
        B[:, 1] += 0.6 * std[1]
    elif drift == "spread":
        B[:, 3] = B[:, 3].mean() + 1.6 * (B[:, 3] - B[:, 3].mean())
    elif drift.startswith("join"):
        k = len(B) if "100" in drift else len(B) // 2
        B[:k, 5] = rng.permutation(B[:k, 5])
    return B


def make_slices(n_mixtures=100, seed=0):
    """Projections (8 + n_mixtures, 16) of the columns followed by the decorrelated columns: each column, then mixtures."""
    mix = st.SphereIID().sample(n_mixtures, D, rng=np.random.default_rng(seed), like=np.zeros(1))
    return np.block([[np.eye(D), np.zeros((D, D))], [np.zeros((n_mixtures, D)), mix]])


def fit_scaling(ref):
    """Mean, standard deviation and decorrelation matrix of reference tables (..., n, 8)."""
    mean, std = ref.mean(-2, keepdims=True), ref.std(-2, keepdims=True)
    Z = (ref - mean) / std
    values, vectors = np.linalg.eigh(np.swapaxes(Z, -1, -2) @ Z / Z.shape[-2])
    return mean, std, (vectors / np.sqrt(values)[..., None, :]) @ np.swapaxes(vectors, -1, -2)


def correlation(Z):
    """Correlation matrices (..., 8, 8)."""
    Z = (Z - Z.mean(-2, keepdims=True)) / Z.std(-2, keepdims=True)
    return np.swapaxes(Z, -1, -2) @ Z / Z.shape[-2]


def mahalanobis_sw(batch, ref):
    """SW of raw columns, batches (..., m, 8) against references (..., n, 8), in the metric of each reference."""
    if ref.ndim == 3:
        return np.array([mahalanobis_sw(b, r) for b, r in zip(batch, ref)])
    projection = st.projections.Mahalanobis(np.linalg.inv(np.cov(ref.T)))
    return np.asarray(st.sliced_wasserstein(batch, ref, projection=projection, p=1, rng=0))


def scores(batch, ref, slices):
    """Scores of batches (..., m, 8) against references (..., n, 8), with the scaling of the references."""
    mean, std, W = fit_scaling(ref)
    A, B = (ref - mean) / std, (batch - mean) / std
    AW, BW, mix = A @ W, B @ W, slices[D:, D:]

    def sw(X, Y, theta=mix, **options):
        return np.asarray(st.sliced_wasserstein(X, Y, theta=theta, p=1, **options))

    return {"SW, raw columns": sw(ref, batch), "SW, scaled": sw(A, B), "SW, decorrelated": sw(AW, BW),
            "SW, Mahalanobis": mahalanobis_sw(batch, ref),
            OURS: sw(np.concatenate([A, AW], -1), np.concatenate([B, BW], -1), slices, reduce="max"),
            ALONE: np.asarray(st.solve_line(np.swapaxes(A, -1, -2), np.swapaxes(B, -1, -2), cost=1).cost).max(-1),
            "mean difference": np.abs(B.mean(-2)).max(-1),
            "correlation difference": np.abs(correlation(A) - correlation(B)).max((-1, -2))}


def calibrate(ref, slices, n_splits, rng):
    """Alarm thresholds: the 99% quantile of the scores between two disjoint parts of the reference."""
    order = np.stack([rng.permutation(len(ref)) for _ in range(n_splits)])
    null = scores(ref[order[:, :N_BATCH]], ref[order[:, N_BATCH:]], slices)
    return {name: float(np.quantile(v, 1 - LEVEL)) for name, v in null.items()}


def ks_p_value(batch, ref):
    """Smallest Kolmogorov-Smirnov p-value over the columns, with the Bonferroni correction."""
    return min(1.0, D * float(ks_2samp(batch, ref).pvalue.min()))


def name_column(batch, ref, limit):
    """The column behind an alarm, and whether only a mixture shows it. ``limit`` is the threshold of the columns alone.

    If a column drifts on its own, it is named directly. Otherwise ``optimize_slices`` searches the mixture that differs
    the most, and the column with the largest weight is named.
    """
    mean, std, W = fit_scaling(ref)
    A, B = (ref - mean) / std, (batch - mean) / std
    per_column = np.asarray(st.solve_line(A.T, B.T, cost=1).cost)
    if per_column.max() > limit:
        return COLUMNS[per_column.argmax()], False
    best = st.optimize_slices(A @ W, B @ W, constraint="sphere", p=1).theta[0]
    return COLUMNS[np.abs(W @ best).argmax()], True


def detection(table, slices, repeats, n_splits, seed):
    """Share of batches with an alarm for every drift and method, and how often the right column is named."""
    alarms, named = {d: [] for d in DRIFTS}, {d: [] for d in DRIFTS}
    for r in range(repeats):
        rng = np.random.default_rng([seed, r])
        order = rng.permutation(len(table))
        ref, new = table[order[:N_REF]], table[order[N_REF:]]
        limits = calibrate(ref, slices, n_splits, rng)
        batches = [new[i:i + N_BATCH] for i in range(0, len(new) - N_BATCH + 1, N_BATCH)]
        for drift, column in DRIFTS.items():
            B = np.stack([add_drift(b, drift, ref.std(0), rng) for b in batches])
            hit = {m: v > limits[m] for m, v in scores(B, ref, slices).items()}
            hit[ALL_KS] = np.array([ks_p_value(b, ref) < LEVEL for b in B])
            alarms[drift].append({m: float(v.mean()) for m, v in hit.items()})
            if column and hit[OURS][0]:
                named[drift].append(name_column(B[0], ref, limits[ALONE])[0] == column)
    rates = {d: {m: {"rate": float(np.mean([a[m] for a in rows])),
                     "se": float(np.std([a[m] for a in rows], ddof=1) / np.sqrt(repeats))} for m in rows[0]}
             for d, rows in alarms.items()}
    return {"batches_per_drift": repeats * len(batches), "alarm_rates": rates,
            "right_column": {d: {"share": float(np.mean(v)) if v else None, "alarms": len(v)}
                             for d, v in named.items() if DRIFTS[d]}}


def monitor(table, slices, n_splits, seed):
    """One reference and 24 weekly batches: texture is shifted in weeks 7-10, the join is broken in weeks 16-19."""
    rng = np.random.default_rng([seed, 99])
    order = rng.permutation(len(table))
    ref, new = table[order[:N_REF]], table[order[N_REF:]]
    weeks, limits = [], calibrate(ref, slices, n_splits, rng)
    for week in range(1, 25):
        drift = "shift" if 7 <= week <= 10 else "join, 100%" if 16 <= week <= 19 else "none"
        batch = add_drift(new[rng.choice(len(new), N_BATCH, replace=False)], drift, ref.std(0), rng)
        score = float(scores(batch, ref, slices)[OURS])
        alarm = score > limits[OURS]
        column, mixture = name_column(batch, ref, limits[ALONE]) if alarm else (None, None)
        weeks.append({"week": week, "drift": drift, "score": score, "ks_p_value": ks_p_value(batch, ref),
                      "alarm": alarm, "column": column, "mixture": mixture})
    return {"threshold": limits[OURS], "weeks": weeks}


def plot(stream, rates, path):
    """The weekly scores with the alarms, and the alarm rates of five methods."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), width_ratios=(1.15, 1))
    ax, weeks = axes[0], stream["weeks"]
    week, score = [w["week"] for w in weeks], np.array([w["score"] for w in weeks])
    alarm = np.array([w["alarm"] for w in weeks])
    top = 1.3 * score.max()
    for first, last, text in ((7, 10, "texture\nshifted"), (16, 19, "concavity from\nthe wrong rows")):
        ax.axvspan(first - 0.5, last + 0.5, color="0.9", lw=0)
        ax.text((first + last) / 2, 0.98 * top, text, ha="center", va="top", fontsize=12)
    ax.plot(week, score, "-", color="0.6", lw=1)
    ax.scatter(np.array(week)[~alarm], score[~alarm], s=55, color=BLUE, zorder=3, label="no alarm")
    ax.scatter(np.array(week)[alarm], score[alarm], s=75, color=RED, marker="D", zorder=3, label="alarm")
    ax.axhline(stream["threshold"], color="k", ls="--", lw=1.2, label="threshold")
    ax.set(ylim=(0, top), xticks=range(2, 25, 2))
    ax.set_xlabel("week", fontsize=13)
    ax.set_ylabel("largest $W_1$ over the projections", fontsize=13)
    ax.set_title("One monitored table", fontsize=15)
    ax.legend(fontsize=11, loc="upper left")
    bars = {"SW, scaled": "#8FBFDC", OURS: BLUE, ALL_KS: "0.45", "mean difference": "0.72",
            "correlation difference": "#E6A57E"}
    for j, (method, color) in enumerate(bars.items()):
        x = np.arange(len(rates)) + (j - 2) * 0.16
        axes[1].bar(x, [r[method]["rate"] for r in rates.values()], 0.16, color=color, label=method,
                    yerr=[2 * r[method]["se"] for r in rates.values()], error_kw={"lw": 0.8, "ecolor": "0.2"})
    axes[1].set_xticks(range(len(rates)), ["no drift" if d == "none" else d for d in rates], fontsize=12)
    axes[1].set(ylim=(0, 1.5), yticks=np.linspace(0, 1, 6))
    axes[1].set_title("Share of batches with an alarm", fontsize=15)
    axes[1].legend(fontsize=10.5, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="small smoke test")
    ap.add_argument("--repeats", type=int, default=None, help="reference tables (default: 60, or 5 with --quick)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: outputs, or outputs/quick)")
    args = ap.parse_args(argv)
    out = args.out or HERE / "outputs" / ("quick" if args.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    repeats, n_splits = args.repeats or (5 if args.quick else 60), 100 if args.quick else 300
    start = time.perf_counter()
    table, slices = load_table(), make_slices()
    results = {"settings": {"reference_rows": N_REF, "batch_rows": N_BATCH, "level": LEVEL, "references": repeats,
                            "splits": n_splits, "slices": len(slices), "seed": args.seed},
               "column_std": dict(zip(COLUMNS, table.std(0).tolist())),
               "monitor": monitor(table, slices, n_splits, args.seed),
               "detection": detection(table, slices, repeats, n_splits, args.seed)}
    rates = results["detection"]["alarm_rates"]
    plot(results["monitor"], rates, out / "tabular_drift.png")
    results["seconds"] = round(time.perf_counter() - start, 1)
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")

    print(f"alarm rate (standard error), {results['detection']['batches_per_drift']} batches per drift")
    print("".ljust(26) + "".join(d.ljust(16) for d in rates))
    for m in rates["none"]:
        print(m.ljust(26) + "".join(f"{r[m]['rate']:.3f} ({r[m]['se']:.3f})".ljust(16) for r in rates.values()))
    print("right column named:", results["detection"]["right_column"])
    print(f"threshold {results['monitor']['threshold']:.3f}")
    for w in results["monitor"]["weeks"]:
        print(w)
    print(f"{results['seconds']} s, written to {out}")
    return results


if __name__ == "__main__":
    main()
