# SPDX-License-Identifier: MIT
"""Compare two streams whose points are not stored: a distance, and a transport plan.

1. Memory: how many numbers a summary keeps while the stream grows.
2. Accuracy: two streams of points are summarized by a KLL sketch or by a random sample, and the distance between
   the summaries is compared with the distance that uses all the points, on the same projections. A random sample of
   the points themselves, with the same total memory, is a third choice.
3. Plan: two streams that change with time. The plan of the summaries, evaluated at the last batches, is compared with
   the plan of all the points and with the plan of the last batches alone.
4. Monitoring: each new batch is compared with the summary of a long reference stream, to detect changes.

Usage: python streaming.py [--quick]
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

BLUE, RED, GREEN = "#0072B2", "#D55E00", "#009E73"


def batch(n, d, rng, shift=0.0, scale=1.0):
    """Points of a two-component mixture; ``shift`` moves and ``scale`` stretches the first coordinate."""
    X = rng.standard_normal((n, d))
    X[:, 1] += np.where(rng.random(n) < 0.5, -2.0, 2.0)
    X[:, 0] = shift + scale * X[:, 0]
    return X


def summarize(X, Y, estimator, L, seed):
    """Summaries of two streams that arrive in 20 batches; ``twin`` gives the second one the same projections."""
    mu = st.SlicedStream(X.shape[1], estimator, n_projections=L, rng=seed)
    nu = mu.twin()
    for x, y in zip(np.array_split(X, 20), np.array_split(Y, 20)):
        mu.update(x)
        nu.update(y)
    return mu, nu


def accuracy(estimators, n, d, L, reps, rng):
    """Mean relative error of the streaming distance, against the same projections with all the points."""
    error = {name: [] for name in estimators}
    size, rng_points = {}, np.random.default_rng(0)
    for _ in range(reps):
        X, Y = batch(n, d, rng), batch(n, d, rng, 0.5, 1.5)
        seed = int(rng.integers(2**31))
        for name, estimator in estimators.items():
            mu, nu = summarize(X, Y, estimator, L, seed)
            exact = float(st.sliced_wasserstein(X, Y, theta=mu.theta))
            value = float(st.stream_sliced_wasserstein(mu, nu, split_mean=False))
            error[name].append(abs(value - exact) / exact)
            size[name] = mu.size
            if isinstance(estimator, st.KLL):
                m, stored = min(mu.size * L // d, n), f"points({name})"
                kept = (Z[rng_points.choice(n, m, replace=False)] for Z in (X, Y))
                value = float(st.sliced_wasserstein(*kept, theta=mu.theta))
                error.setdefault(stored, []).append(abs(value - exact) / exact)
                size[stored] = mu.size
    return {name: {"atoms_per_slice": size[name], "relative_error": float(np.mean(e))} for name, e in error.items()}


def memory(sizes, d, L, rng):
    """Numbers kept by one stream after each number of points in ``sizes``, and by a table of all the points."""
    stream, kept = st.SlicedStream(d, st.KLL(200), n_projections=L, rng=0), []
    for size in sizes:
        while stream.n < size:
            stream.update(batch(1000, d, rng))
        kept.append(stream.size * L)
    return {"points": list(sizes), "stream": kept, "all_points": [size * d for size in sizes]}


def blobs(n, rng, share):
    """Two blobs on the left; ``share`` of the points are in the upper one."""
    up = np.where(rng.random(n) < share, 1.0, -1.0)
    return np.stack([-2.2 + 0.35 * rng.standard_normal(n), 1.3 * up + 0.35 * rng.standard_normal(n)], axis=1)


def arc(n, rng, share):
    """Half a ring on the right; ``share`` of the points are in the upper half."""
    angle = np.where(rng.random(n) < share, 1.0, -1.0) * rng.uniform(0, np.pi / 2, n)
    radius = 1.6 + 0.12 * rng.standard_normal(n)
    return np.stack([1 + radius * np.cos(angle), radius * np.sin(angle)], axis=1)


def plan_of_streams(n_batches, n, L, seed):
    """Four plans between two streams whose shares change with time, each read at the last batch of points."""
    rng = np.random.default_rng([seed, 1])
    Xs = [blobs(n, rng, s) for s in np.linspace(0.2, 0.8, n_batches)]
    Ys = [arc(n, rng, s) for s in np.linspace(0.7, 0.3, n_batches)]
    mu = st.SlicedStream(2, st.KLL(200), n_projections=L, rng=seed)
    nu = mu.twin()
    for x, y in zip(Xs, Ys):
        mu.update(x)
        nu.update(y)

    X, Y, x, y = np.concatenate(Xs), np.concatenate(Ys), Xs[-1], Ys[-1]
    k = min(mu.size * L // 2, len(X))
    kept_x, kept_y = X[rng.permutation(len(X))[:k]], Y[rng.permutation(len(Y))[:k]]
    at_x = np.concatenate([x, kept_x])
    a = np.concatenate([np.full(n, 1e-9 / n), np.full(k, (1 - 1e-9) / k)])

    whole = st.sliced_plan(X, Y, theta=mu.theta)
    ours = st.stream_sliced_plan(mu, nu, x, y)
    last = st.sliced_plan(x, y, theta=mu.theta)
    sample = st.sliced_plan(at_x, kept_y, a, theta=mu.theta)
    maps = {"all points": whole.barycentric(Y)[-n:], "streams": ours.barycentric(y), "last batches": last.barycentric(y),
            "random sample of points": sample.barycentric(kept_y)[:n]}
    costs = {"all points": plan_cost(whole, X, Y), "streams": plan_cost(ours, x, y), "last batches": plan_cost(last, x, y),
             "random sample of points": plan_cost(sample, at_x, kept_y)}
    true = st.sliced_wasserstein(X, Y, theta=mu.theta)
    distances = {"all points": true, "streams": st.stream_sliced_wasserstein(mu, nu, split_mean=False),
                 "last batches": st.sliced_wasserstein(x, y, theta=mu.theta),
                 "random sample of points": st.sliced_wasserstein(kept_x, kept_y, theta=mu.theta)}
    weight = np.bincount(ours.i, ours.w, minlength=n)
    numbers = {"distance_error": {name: float(abs(value / true - 1)) for name, value in distances.items()},
               "cost": costs, "map_error": {name: rms(T - maps["all points"]) for name, T in maps.items()},
               "upper_blob": {"all points": np.mean(X[:, 1] > 0), "streams": weight[x[:, 1] > 0].sum(),
                              "last batches": np.mean(x[:, 1] > 0), "random sample of points": np.mean(kept_x[:, 1] > 0)},
               "smallest_and_largest_weight_times_n": [n * weight.min(), n * weight.max()],
               "numbers_kept": {"all points": X.size + Y.size, "streams": 2 * mu.size * L + x.size + y.size,
                                "last batches": x.size + y.size, "random sample of points": kept_x.size + kept_y.size}}
    return numbers, (X, Y, x, y, maps)


def plan_cost(plan, X, Y):
    """Transport cost <P, C> with the squared Euclidean distance."""
    return float(np.sum(plan.w * np.sum((X[plan.i] - Y[plan.j]) ** 2, axis=1)))


def rms(D):
    """Root mean square length of the rows."""
    return float(np.sqrt(np.mean(np.sum(D ** 2, axis=1))))


def average(rows):
    """Mean of nested dictionaries and lists of numbers."""
    if isinstance(rows[0], dict):
        return {key: average([r[key] for r in rows]) for key in rows[0]}
    return np.mean(rows, axis=0).tolist()


def change(t):
    """Shift and scale of batch t: a shift in batches 20 to 29, a larger spread in batches 40 to 49."""
    if 20 <= t < 30:
        return 0.6, 1.0
    if 40 <= t < 50:
        return 0.0, 1.8
    return 0.0, 1.0


def monitor(n_batches, n, d, L, rng):
    """Distance of each batch to the summary of a long reference stream, with the threshold from normal batches."""
    reference = st.SlicedStream(d, st.KLL(200), n_projections=L, rng=0)
    for _ in range(100):
        reference.update(batch(2000, d, rng))
    null = [float(st.stream_sliced_wasserstein(batch(n, d, rng), reference)) for _ in range(200)]
    threshold = float(np.quantile(null, 0.99))
    values = np.array([float(st.stream_sliced_wasserstein(batch(n, d, rng, *change(t)), reference))
                       for t in range(n_batches)])
    return reference, values, threshold


def run(quick, seed, out):
    """The four experiments and the figures; returns the numbers."""
    rng = np.random.default_rng(seed)
    d, L = 5, 50
    n, reps = (5000, 2) if quick else (50_000, 10)
    ks = (25, 100) if quick else (25, 50, 100, 200, 400)
    estimators = {f"KLL({k})": st.KLL(k) for k in ks} | {f"Reservoir({3 * k})": st.Reservoir(3 * k) for k in ks}
    results = {"n": n, "accuracy": accuracy(estimators, n, d, L, reps, rng)}

    reference, values, threshold = monitor(60, 100 if quick else 300, d, L, rng)
    changed = np.array([change(t) != (0.0, 1.0) for t in range(len(values))])
    results["monitor"] = {"points_in_the_reference": reference.n, "atoms_per_slice": reference.size,
                          "threshold": threshold, "detected": float(np.mean(values[changed] > threshold)),
                          "false_alarms": float(np.mean(values[~changed] > threshold))}

    sizes = [1000, 10_000] if quick else [1000, 3000, 10_000, 30_000, 100_000, 300_000, 1_000_000]
    results["memory"] = memory(sizes, d, L, np.random.default_rng([seed, 2]))
    n_batches, size, seeds = (10, 200, 1) if quick else (100, 1000, 10)
    runs = [plan_of_streams(n_batches, size, L, seed + r) for r in range(seeds)]
    results["plan"] = {"points_per_stream": n_batches * size, "points_per_batch": size, "slices": L,
                       "repetitions": seeds, **average([numbers for numbers, _ in runs])}
    plot_distance(results, out / "streaming.png")
    plot_plans(*runs[0][1], out / "stream_plan.png")
    plot_monitor(results["monitor"], values, out / "monitoring.png")
    return results


def plot_distance(results, path):
    """Left: memory against the number of points. Right: error against the size of the summary."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2))
    kept = results["memory"]
    left.loglog(kept["points"], kept["all_points"], "o-", color="0.5", label="all the points")
    left.loglog(kept["points"], kept["stream"], "o-", color=BLUE, label="KLL sketches of 50 projections")
    left.set(title="memory of one stream in dimension 5", xlabel="points seen", ylabel="numbers kept")
    left.legend()
    for prefix, color, label in (("KLL", BLUE, "KLL sketch (Stream-SW)"),
                                 ("Reservoir", RED, "random sample per projection"),
                                 ("points", GREEN, "random sample of the points")):
        rows = [r for name, r in results["accuracy"].items() if name.startswith(prefix)]
        right.loglog([r["atoms_per_slice"] for r in rows], [r["relative_error"] for r in rows], "o-", color=color,
                     label=label)
    right.set(title=f"distance between two streams of {results['n']:,} points", xlabel="numbers kept per projection",
              ylabel="relative error")
    right.legend()
    save(fig, path)


def plot_plans(X, Y, x, y, maps, path):
    """The two streams, and where each plan sends the same points of the last batch."""
    fig, axes = plt.subplots(1, 4, figsize=(12, 3), sharex=True, sharey=True)
    axes[0].set_title("the last batches (dark)\nand 1% of the past points (light)", fontsize=11)
    axes[0].scatter(*X[::100].T, s=5, color=BLUE, alpha=0.2)
    axes[0].scatter(*Y[::100].T, s=5, color=RED, alpha=0.2)
    axes[0].scatter(*x[::5].T, s=9, color=BLUE)
    axes[0].scatter(*y[::5].T, s=9, color=RED)
    titles = {"last batches": "plan of the last batches alone", "streams": "plan of the two streams",
              "all points": "plan of all the points"}
    for ax, (name, title) in zip(axes[1:], titles.items()):
        ax.scatter(*Y[::100].T, s=5, color=RED, alpha=0.2)
        for start, end in zip(x[:80], maps[name][:80]):
            ax.plot(*np.stack([start, end]).T, color="0.6", lw=0.7)
        ax.scatter(*x[:80].T, s=12, color=BLUE)
        ax.scatter(*maps[name][:80].T, s=12, color=GREEN, zorder=3)
        ax.set_title(title, fontsize=11)
    for ax in axes:
        ax.set(xticks=[], yticks=[], aspect="equal")
    save(fig, path)


def plot_monitor(result, values, path):
    """The distance of every batch to the reference stream."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.axvspan(19.5, 29.5, color="0.9")
    ax.axvspan(39.5, 49.5, color="0.9")
    ax.plot(values, "o-", color=BLUE, ms=4)
    ax.axhline(result["threshold"], color=RED, ls="--", label="99% of normal batches")
    top = values.max()
    ax.text(24.5, 1.05 * top, "shift", ha="center")
    ax.text(44.5, 1.05 * top, "larger spread", ha="center")
    ax.set(title="each batch against the reference stream", xlabel="batch", ylabel="distance", ylim=(0, 1.15 * top))
    ax.legend(loc="lower left", fontsize=8)
    save(fig, path)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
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
