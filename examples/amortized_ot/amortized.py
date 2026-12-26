# SPDX-License-Identifier: MIT
"""Learn to transport: predict OT plans of new pairs of clouds from the potentials of their projections.

Two families of pairs: images of digits (weights on a fixed grid) and mixtures of blobs with 100 to 200 points each. The
model is fitted on some pairs. Its plans for other pairs are compared with the exact entropic plans.

python amortized.py [--quick] [--out DIR]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import ot
from sklearn.datasets import load_digits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
import sliced_transport as st

BLUE, ORANGE, GRAY = "#0072B2", "#D55E00", "#8A93A0"
EPS = {"digits": 0.02, "blobs": 0.1}


def digit_pairs(count, rng):
    """Images as weights of the pixels, on a grid in [0, 1]^2. Only pixels with ink are kept."""
    images = load_digits().images
    grid = np.stack(np.meshgrid(np.arange(8), np.arange(7, -1, -1)), axis=-1).reshape(-1, 2) / 7

    def cloud(k):
        w = images[k].reshape(-1)
        return grid[w > 0], w[w > 0] / w.sum()

    pairs = []
    for i, j in rng.choice(len(images), (count, 2)):
        (X, a), (Y, b) = cloud(i), cloud(j)
        pairs.append((X, Y, a, b))
    return pairs


def blob_pairs(count, rng):
    """Mixtures of three blobs, with random centers, widths and numbers of points."""
    def cloud():
        n = rng.integers(100, 200)
        centers = 1.2 * rng.normal(size=(3, 2))
        return centers[rng.integers(3, size=n)] + rng.normal(size=(n, 2)) * rng.uniform(0.2, 0.5)

    pairs = [(cloud(), cloud()) for _ in range(count)]
    return [(X, Y, np.full(len(X), 1 / len(X)), np.full(len(Y), 1 / len(Y))) for X, Y in pairs]


def exact(pair, eps):
    """The converged entropic plan (POT), in double precision."""
    X, Y, a, b = pair
    P = ot.sinkhorn(a, b, ot.dist(X, Y), eps, numItermax=100_000, stopThr=1e-7)
    assert np.abs(P.sum(1) - a).sum() + np.abs(P.sum(0) - b).sum() < 1e-5
    return P


def evaluate(method, pairs, plans):
    """Mean L1 error of the plans, mean ratio of the costs, and ms per pair."""
    start = time.perf_counter()
    predicted = [method(*pair) for pair in pairs]
    seconds = time.perf_counter() - start
    costs = [ot.dist(X, Y) for X, Y, _, _ in pairs]
    return {"L1 error": float(np.mean([np.abs(P - Q).sum() for P, Q in zip(predicted, plans)])),
            "cost / exact": float(np.mean([(P * C).sum() / (Q * C).sum() for P, Q, C in zip(predicted, plans, costs)])),
            "ms": 1e3 * seconds / len(pairs)}


def compare(train, test, eps, iterations, sizes):
    """Predictions, Sinkhorn iterations from zero, and sliced plans, on pairs that were not used for the fit."""
    plans = [exact(pair, eps) for pair in test]
    out, fitted = {}, {}
    for method in ("objective", "regression"):
        start = time.perf_counter()
        model = fitted[method] = st.AmortizedOT(eps, rng=0).fit(train, method=method)
        out[f"seconds to fit, {method}"] = time.perf_counter() - start
        for k in iterations:
            out[f"predicted, {method}, {k} iterations"] = evaluate(
                lambda *pair, model=model, k=k: model.plan(*pair, n_iter=k), test, plans)
    zero = st.AmortizedOT(eps, n_projections=1, rng=0)
    zero.coef = np.zeros(1)
    for k in iterations:
        out[f"from zero, {k} iterations"] = evaluate(lambda *pair, k=k: zero.plan(*pair, n_iter=k), test, plans)
    out["average of 100 projections"] = evaluate(
        lambda *pair: st.sliced_plan(*pair, n_projections=100, rng=0, output="dense"), test, plans)
    for size in sizes:
        model = st.AmortizedOT(eps, rng=0).fit(train[:size])
        out[f"fitted on {size} pairs"] = evaluate(model.plan, test, plans)
    return out, fitted["objective"], plans


def draw(ax, pair, P, title):
    X, Y, a, b = pair
    i, j = np.nonzero(P > 0.1 * P.max())
    for s, t in zip(i, j):
        ax.plot(*np.stack([X[s], Y[t]]).T, color=GRAY, lw=1.2 * P[s, t] / P.max(), zorder=0)
    ax.scatter(*X.T, s=3000 * a / len(a) ** 0.3, color=BLUE, lw=0)
    ax.scatter(*Y.T, s=3000 * b / len(b) ** 0.3, color=ORANGE, lw=0, alpha=0.7)
    ax.set(aspect="equal", title=title)
    ax.axis("off")


def figure(families, results, iterations, path):
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), layout="constrained", width_ratios=(1, 1, 1, 1.25))
    for row, (name, (test, model, plans)) in zip(axes, families.items()):
        pair = test[0]
        draw(row[0], pair, plans[0], "exact")
        draw(row[1], pair, model.plan(*pair), "predicted")
        draw(row[2], pair, model.plan(*pair, n_iter=5), "predicted, then 5 iterations")
        for label, key, color in (("from zero", "from zero", GRAY), ("from the prediction", "predicted, objective", BLUE)):
            errors = [results[name][f"{key}, {k} iterations"]["L1 error"] for k in iterations]
            row[3].plot(range(len(iterations)), errors, "o-", color=color, label=label)
        row[3].set_xticks(range(len(iterations)), iterations)
        row[3].set(xlabel="Sinkhorn iterations", ylabel="mean $L_1$ error", ylim=(0, None), title=f"{name}, new pairs")
        row[3].legend(frameon=False)
        row[3].spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    out = args.out or HERE / "outputs" / ("quick" if args.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    n_train, n_test, iterations = (4, 3, (0, 1, 5)) if args.quick else (50, 50, (0, 1, 2, 5, 10, 20, 50))
    results, families = {}, {}
    for name, make in (("digits", digit_pairs), ("blobs", blob_pairs)):
        rng = np.random.default_rng(args.seed)
        train, test = make(n_train, rng), make(n_test, rng)
        results[name], model, plans = compare(train, test, EPS[name], iterations, (2,) if args.quick else (2, 10, 25))
        families[name] = test, model, plans
        if name == "blobs":
            rng = np.random.default_rng(args.seed + 1)
            large = [(np.repeat(X, 4, 0) + 0.02 * rng.normal(size=(4 * len(X), 2)),
                      np.repeat(Y, 4, 0) + 0.02 * rng.normal(size=(4 * len(Y), 2))) for X, Y, _, _ in test[:10]]
            large = [(X, Y, np.full(len(X), 1 / len(X)), np.full(len(Y), 1 / len(Y))) for X, Y in large]
            results[name]["4 times more points"] = evaluate(model.plan, large, [exact(p, EPS[name]) for p in large])
    print(json.dumps(results, indent=1))
    figure(families, results, iterations, out / "amortized.png")
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    return results


if __name__ == "__main__":
    main()
