# SPDX-License-Identifier: MIT
"""Which directions changed between two datasets? Learn directions on one half, test them on the other half.

Optimal Sliced Wasserstein (OSW) and max-SW search for the directions where two datasets differ the most. The distance
they find is biased upward on the data used for the search, so the evidence comes from held-out data.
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import sliced_transport as st

LEVEL = 0.05
CHANGES = ("none", "shift", "spread", "shape", "one feature")
METHODS = ("OSW, 2 projections", "max-SW", "mean difference", "logistic classifier", "forest classifier", "KS per feature",
           "KS, all data", "SW, all data")
IN_SAMPLE = "max-SW, in-sample (wrong)"
COLORS = ("#0072B2", "#56B4E9", "#D55E00", "#E69F00", "#009E73", "0.3", "0.6", "#CC79A7")


def synthetic(change, n, d, rng):
    """Two datasets (n, d) that differ in a known subspace, and an orthonormal basis (k, d) of this subspace."""
    X, Y = rng.standard_normal((2, n, d))
    if change == "one feature":
        Y[:, 0] += 0.8
        return X, Y, np.eye(d)[:1]
    if change == "shift":
        Y[:, :2] += 0.6
    elif change == "spread":
        Y[:, :2] *= 1.7
    elif change == "shape":
        Y[:, :2] = 0.95 * rng.choice([-1, 1], (n, 2)) + np.sqrt(1 - 0.95 ** 2) * Y[:, :2]
    R = np.linalg.qr(rng.standard_normal((d, d)))[0]
    return X @ R, Y @ R, R[:2]


def breast_cancer(share, n, rng):
    """X: benign samples only. Y: other benign samples, and a share of malignant ones."""
    data = load_breast_cancer()
    benign, malignant = (rng.permutation(data.data[data.target == t]) for t in (1, 0))
    k = round(share * n)
    return benign[:n], np.concatenate([benign[n:2 * n - k], malignant[:k]])


def halves(X, Y, rng):
    """Learning half and test half, with each feature divided by its spread in the learning half."""
    X, Y = rng.permutation(X), rng.permutation(Y)
    n = len(X) // 2
    scale = np.concatenate([X[:n], Y[:n]]).std(0)
    return X[:n] / scale, Y[:n] / scale, X[n:] / scale, Y[n:] / scale, scale


def shuffles(n, n_shuffles, rng):
    """Row 0 keeps the two samples; the other rows shuffle the 2 n points."""
    return np.stack([np.arange(2 * n)] + [rng.permutation(2 * n) for _ in range(n_shuffles)])


def learn(X, Y, n_projections, n_starts=4, **options):
    """Projections with the largest value among several starts of the search: the default one and random ones."""
    runs = [st.optimize_slices(X, Y, n_projections=n_projections, rng=start or None, **options) for start in range(n_starts)]
    return max(runs, key=lambda run: run.value).theta


def slice_costs(X, Y, theta, order):
    """Squared 1D distance along each projection, for each row of ``order``: (n_shuffles + 1, L)."""
    P = st.Linear()(np.concatenate([X, Y]), theta)[:, order]
    return np.asarray(st.solve_line(P[..., :len(X)], P[..., len(X):], cost=2).cost).T


def p_value(statistic):
    """Share of the values at least as large as the observed one, which is in row 0."""
    return float(np.mean(statistic >= statistic[0] - 1e-12))


def slice_p_values(costs):
    """One p-value per projection, corrected for the number of projections (largest standardized cost of each shuffle)."""
    z = (costs - costs.mean(0)) / costs.std(0)
    return np.mean(z.max(1)[:, None] >= z[0] - 1e-12, axis=0)


def mean_gap(score, n, order):
    """Absolute difference of the mean score of the two samples, for each row of ``order``."""
    s = score[order]
    return np.abs(s[:, :n].mean(1) - s[:, n:].mean(1))


def compare(X, Y, n_shuffles, rng):
    """p-values of all methods on one pair of datasets, and the learned directions."""
    Xl, Yl, Xt, Yt, scale = halves(X, Y, rng)
    n, Zl, Zt = len(Xt), np.concatenate([Xl, Yl]), np.concatenate([Xt, Yt])
    labels, order = np.repeat([0, 1], n), shuffles(n, n_shuffles, rng)
    osw, best = learn(Xl, Yl, 2), learn(Xl, Yl, 1, constraint="sphere")
    costs, best_costs = slice_costs(Xt, Yt, osw, order), slice_costs(Xt, Yt, best, order)
    in_sample = slice_costs(Xl, Yl, best, order)
    p = {"OSW, 2 projections": p_value(costs.sum(1)), "max-SW": p_value(best_costs[:, 0]),
         "mean difference": p_value(mean_gap(Zt @ (Yl.mean(0) - Xl.mean(0)), n, order))}
    for name, model in (("logistic classifier", LogisticRegression(max_iter=1000)),
                        ("forest classifier", RandomForestClassifier(50, random_state=0, n_jobs=1))):
        score = model.fit(Zl, labels).predict_proba(Zt)[:, 1]
        p[name] = p_value(mean_gap(score, n, order))
    d = X.shape[1]
    p["KS per feature"] = min(1.0, d * float(ks_2samp(Xt, Yt).pvalue.min()))
    p["KS, all data"] = min(1.0, d * float(ks_2samp(X, Y).pvalue.min()))
    p["SW, all data"] = random_slices_p_value(X, Y, n_shuffles, rng)
    p[IN_SAMPLE] = p_value(in_sample[:, 0])
    return {"p": p, "osw": osw, "slice_p": slice_p_values(costs), "best": best, "scale": scale,
            "in_sample": float(in_sample[0, 0]), "held_out": float(best_costs[0, 0]), "test": (Xt, Yt)}


def random_slices_p_value(X, Y, n_shuffles, rng, n_projections=100):
    """Permutation test with sliced Wasserstein: random projections and all the points, nothing to learn."""
    scale = np.concatenate([X, Y]).std(0)
    theta = st.SphereIID().sample(n_projections, X.shape[1], rng=int(rng.integers(2**31)), like=X)
    return p_value(slice_costs(X / scale, Y / scale, theta, shuffles(len(X), n_shuffles, rng)).mean(1))


def subspace_share(theta, scale, basis):
    """Share of the squared length of each projection, in the units of the data, inside the changed subspace."""
    theta = theta / scale
    return np.sum((theta @ basis.T) ** 2, 1) / np.sum(theta ** 2, 1)


def subspace_found(theta, scale, basis):
    """Share of the changed subspace that the learned projections span: 1 if they contain all of it, 0 for none of it."""
    axes = np.linalg.svd(theta / scale, full_matrices=False)[2]
    return float(np.sum((axes @ basis.T) ** 2) / len(basis))


def rates(tests):
    """Share of the datasets where each method rejects."""
    return {m: float(np.mean([t["p"][m] <= LEVEL for t in tests])) for m in (*METHODS, IN_SAMPLE)}


def run_synthetic(cfg, seed):
    """Rejection rates for every kind of change, and how well the projections find the changed subspace."""
    results, example = {}, None
    for i, change in enumerate(CHANGES):
        tests, shares, found, spans = [], [], [], []
        for r in range(cfg["repeats"]):
            rng = np.random.default_rng([seed, i, r])
            X, Y, basis = synthetic(change, cfg["n"], cfg["d"], rng)
            t = compare(X, Y, cfg["shuffles"], rng)
            shares.append(subspace_share(t["best"], t["scale"], basis)[0])
            found.append(subspace_share(t["osw"], t["scale"], basis)[t["slice_p"] <= LEVEL])
            spans.append([subspace_found(t[m], t["scale"], basis) for m in ("osw", "best")])
            tests.append(t)
            if change == "spread" and r == 0:
                example = t
        found_all = np.concatenate(found)
        results[change] = {"rejection_rate": rates(tests),
                           "significant_osw_projections_per_dataset": len(found_all) / len(tests),
                           "datasets_with_a_significant_osw_projection": float(np.mean([len(f) > 0 for f in found])),
                           "max_sw_squared_in_sample": float(np.mean([t["in_sample"] for t in tests])),
                           "max_sw_squared_held_out": float(np.mean([t["held_out"] for t in tests]))}
        if change != "none":
            results[change]["share_of_the_changed_subspace_found"] = dict(zip(("OSW, 2 projections", "max-SW"),
                                                                              np.mean(spans, 0).tolist(), strict=True))
            results[change]["max_slice_in_changed_subspace"] = float(np.mean(shares))
            results[change]["significant_osw_projections_in_changed_subspace"] = (
                float(found_all.mean()) if len(found_all) else None)
    return results, example


def run_breast_cancer(cfg, seed):
    """Rejection rates against the share of malignant samples, and the features of the learned direction."""
    results, names = {}, load_breast_cancer().feature_names
    for i, share in enumerate(cfg["malignant"]):
        tests = []
        for r in range(cfg["repeats"]):
            rng = np.random.default_rng([seed, 100 + i, r])
            tests.append(compare(*breast_cancer(share, cfg["n_cancer"], rng), cfg["shuffles"], rng))
        weight = np.mean([t["best"][0] ** 2 for t in tests], 0)
        top = np.argsort(-weight)[:5]
        results[str(share)] = {"rejection_rate": rates(tests),
                               "largest_mean_squared_weights": {str(names[j]): float(weight[j]) for j in top}}
    return results


def plot(res, example, path, shown=("OSW, 2 projections", "max-SW", "SW, all data", "mean difference", "forest classifier", "KS, all data")):
    """Held-out data along the learned direction, and the rejection rates on both kinds of data."""
    synthetic = [res["synthetic"][c]["rejection_rate"] for c in CHANGES]
    cancer = [r["rejection_rate"] for r in res["breast_cancer"].values()]
    shares = [f"{100 * float(s):.0f}%" for s in res["breast_cancer"]]
    with plt.rc_context({"font.size": 13, "axes.titlesize": 14, "legend.fontsize": 13}):
        fig = plt.figure(figsize=(9, 11))
        grid = fig.add_gridspec(3, 2, width_ratios=(1.25, 1))
        top, middle, bottom = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, :]), fig.add_subplot(grid[2, :])
        X, Y = (Z @ example["best"][0] for Z in example["test"])
        bins = np.linspace(min(X.min(), Y.min()), max(X.max(), Y.max()), 22)
        for Z, color, name in ((X, "#0072B2", "dataset 1"), (Y, "#D55E00", "dataset 2")):
            top.hist(Z, bins, color=color, alpha=0.3)
            top.hist(Z, bins, color=color, histtype="step", lw=2.4, label=name)
        top.set(title="Held-out points on the learned direction\n(change of spread)", xlabel="projection", yticks=[])
        top.set_ylim(top=1.35 * top.get_ylim()[1])
        top.legend(frameon=False, ncols=2, loc="upper center")
        for ax, groups, names in ((middle, synthetic, CHANGES), (bottom, cancer, shares)):
            for j, method in enumerate(shown):
                ax.bar(np.arange(len(groups)) + (j - 2.5) * 0.14, [g[method] for g in groups], 0.14, label=method,
                       color=COLORS[METHODS.index(method)], edgecolor="white", lw=0.8)
            ax.axhline(LEVEL, color="0.25", lw=2, ls=":")
            ax.set_xticks(range(len(groups)), names)
            ax.set(ylabel="rejection rate", ylim=(0, 1.05))
        middle.set_title("Synthetic data: how often each test rejects")
        bottom.set(title="Breast cancer data: how often each test rejects", xlabel="malignant samples in dataset 2")
        fig.tight_layout()
        handles = [h for h in middle.get_legend_handles_labels()[0] if h.get_label() in shown]
        fig.legend(handles, shown, loc="center", bbox_to_anchor=(0.79, 0.84), frameon=False)
        fig.savefig(path, dpi=160)
        plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="small smoke test")
    ap.add_argument("--repeats", type=int, default=None, help="datasets per setting (default: 100, or 8 with --quick)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: outputs, or outputs/quick)")
    args = ap.parse_args(argv)
    cfg = {"n": 200, "d": 20, "n_cancer": 150, "shuffles": 99 if args.quick else 199,
           "repeats": args.repeats or (8 if args.quick else 100),
           "malignant": [0.0, 0.2] if args.quick else [0.0, 0.05, 0.1, 0.2]}
    out = args.out or HERE / "outputs" / ("quick" if args.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    synth, example = run_synthetic(cfg, args.seed)
    results = {"settings": {**cfg, "seed": args.seed, "level": LEVEL}, "synthetic": synth,
               "breast_cancer": run_breast_cancer(cfg, args.seed)}
    plot(results, example, out / "changed_directions.png")
    results["seconds"] = round(time.perf_counter() - start, 1)
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(results, indent=1))
    return results


if __name__ == "__main__":
    main()
