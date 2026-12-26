# SPDX-License-Identifier: MIT
"""Diverse samples of distributions: a determinantal point process with the sliced Wasserstein kernel.

A determinantal point process (DPP) on a finite set gives a subset S a probability proportional to
det(K_S). With the kernel K = exp(-gamma SW_2^2) its atoms are distributions, and distributions that
are close in sliced Wasserstein distance rarely appear together. This is the finite distributional
DPP of Nguyen, Ni, Juarez-Colunga and Mueller (arXiv:2607.21847).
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
from sklearn.datasets import load_digits

import sliced_transport as st

BLUE, RED = "#0072B2", "#D55E00"


def digits_as_measures(n, seed):
    """Images -> weighted 2D point clouds: pixel positions weighted by the ink."""
    images, labels = load_digits(return_X_y=True)
    pick = np.random.default_rng(seed).permutation(len(images))[:n]
    images, labels = images[pick].reshape(-1, 8, 8), labels[pick]
    clouds, weights = [], []
    for im in images:
        r, c = np.nonzero(im)
        clouds.append(np.stack([c, 7.0 - r], 1) / 7.0)
        weights.append(im[r, c] / im.sum())
    return images, labels, clouds, weights


def _sample_projection(V, rng):
    """Exact sample of the projection DPP with orthonormal eigenvectors V (n, k): k distinct indices."""
    chosen = []
    while V.shape[1]:
        prob = np.sum(V**2, 1)
        i = int(rng.choice(len(prob), p=prob / prob.sum()))
        chosen.append(i)
        j = int(np.argmax(np.abs(V[i])))
        V = np.delete(V - np.outer(V[:, j], V[i] / V[i, j]), j, axis=1)
        V = np.linalg.qr(V)[0] if V.shape[1] else V
    return sorted(chosen)


def sample_kdpp(K, k, rng, size=1):
    """``size`` exact samples of k points, P(S) proportional to det(K_S) (Kulesza and Taskar, 2012, Algorithm 8)."""
    lam, V = np.linalg.eigh(K)
    lam = np.clip(lam, 0, None) / lam.max()
    n = len(lam)
    e = np.zeros((k + 1, n + 1))
    e[0] = 1.0
    for r in range(1, k + 1):
        for m in range(1, n + 1):
            e[r, m] = e[r, m - 1] + lam[m - 1] * e[r - 1, m - 1]
    samples = []
    for _ in range(size):
        keep, r = [], k
        for m in range(n, 0, -1):
            if r == 0:
                break
            if rng.random() < lam[m - 1] * e[r - 1, m - 1] / e[r, m]:
                keep.append(m - 1)
                r -= 1
        samples.append(_sample_projection(V[:, keep], rng))
    return samples


def mean_size(K):
    """Expected number of points of the DPP with L-ensemble K: trace of K (I + K)^-1."""
    lam = np.clip(np.linalg.eigvalsh(K), 0, None)
    return float(np.sum(lam / (1 + lam)))


def ellipses(n, size, seed):
    """Elongated point clouds with a random angle and a random elongation: many are nearly the same."""
    rng = np.random.default_rng(seed)
    angle, long = np.pi * rng.random(n), np.sqrt(rng.random(n))
    out = []
    for a, t in zip(angle, long):
        Z = rng.standard_normal((size, 2)) * [1 + t, 1 - 0.9 * t]
        out.append(Z @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]))
    return out


def spread(D, sets):
    """For every sample, the smallest distance between two selected distributions."""
    S = np.array(sets)
    i, j = np.triu_indices(S.shape[1], 1)
    return D[S[:, i], S[:, j]].min(1)


def choose_bandwidth(D2, k, rng, grid, pilot):
    """Multiple of 1 / median(D2) whose k-DPP has the largest smallest distance, on pilot samples."""
    scale, D = np.median(D2[np.triu_indices(len(D2), 1)]), np.sqrt(np.maximum(D2, 0))
    score = {c: float(spread(D, sample_kdpp(np.exp(-c / scale * D2), k, rng, pilot)).mean()) for c in grid}
    return max(score, key=score.get), score


def sliced_distances(clouds, weights, seed):
    """Squared sliced Wasserstein distances (n, n), from the vectors of the embedding: n sorts, not n^2."""
    E = np.asarray(st.sliced_wasserstein_embedding(clouds, a=weights, n_projections=50, rng=seed))
    return np.maximum(np.sum(E**2, 1)[:, None] + np.sum(E**2, 1) - 2 * E @ E.T, 0)


def largest_gap(D, sets):
    """Mean over the samples of the largest distance from a distribution to its nearest selected one."""
    return float(np.mean([D[:, s].min(1).max() for s in sets]))


def experiment(clouds, weights, k, reps, seed, quick):
    """Uniform samples against samples of the k-DPP with the chosen bandwidth."""
    rng = np.random.default_rng(seed)
    D2 = sliced_distances(clouds, weights, seed)
    D = np.sqrt(D2)
    grid = (0.1, 1.0, 10.0) if quick else (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
    c, score = choose_bandwidth(D2, k, rng, grid, 30 if quick else 100)
    gamma = c / float(np.median(D2[np.triu_indices(len(D2), 1)]))
    K = np.exp(-gamma * D2)
    uniform = [sorted(rng.choice(len(D2), k, replace=False)) for _ in range(reps)]
    dpp = sample_kdpp(K, k, rng, reps)
    low = {"uniform": spread(D, uniform), "k-DPP": spread(D, dpp)}
    results = {"n_distributions": len(D2), "k": k, "repetitions": reps, "gamma_times_median": c,
               "pilot_smallest_distance": {f"{c:g}": v for c, v in score.items()},
               "smallest_distance": {m: float(v.mean()) for m, v in low.items()},
               "largest_gap": {"uniform": largest_gap(D, uniform), "k-DPP": largest_gap(D, dpp)},
               "size_without_a_fixed_k": mean_size(K)}
    return results, D2, uniform, dpp, low


def run(quick, seed, out):
    """The experiment on ellipses and on digits, and the figure of the ellipses; returns the numbers."""
    n, k, reps = (80, 6, 50) if quick else (300, 12, 500)
    clouds = ellipses(n, 500 if quick else 2000, seed)
    results = {}
    results["ellipses"], D2, uniform, dpp, low = experiment(clouds, None, k, reps, seed, quick)
    plot(clouds, D2, uniform, dpp, low, out / "dpp_samples.png")

    _, labels, digits, weights = digits_as_measures(60 if quick else 250, seed)
    results["digits"], _, uniform, dpp, _ = experiment(digits, weights, 10, reps, seed, quick)
    results["digits"]["distinct_digits"] = {m: float(np.mean([len(set(labels[s])) for s in sets]))
                                            for m, sets in (("uniform", uniform), ("k-DPP", dpp))}
    return results


def mds(D2):
    """Classical multidimensional scaling: 2D points whose distances are close to the square roots of D2."""
    n = len(D2)
    J = np.eye(n) - 1.0 / n
    lam, V = np.linalg.eigh(-0.5 * J @ D2 @ J)
    return V[:, -2:][:, ::-1] * np.sqrt(np.clip(lam[-2:][::-1], 0, None))


def draw_sample(ax, P, clouds, chosen, name, color):
    """Map of all distributions in gray; the chosen ones are drawn as small clouds at their place."""
    scale = 0.035 * np.ptp(P) / 2
    ax.scatter(*P.T, s=10, color="0.8")
    for i in chosen:
        ax.scatter(*(P[i] + scale * clouds[i][:100]).T, s=2, color=color)
    ax.set(title=f"typical {name} sample of {len(chosen)} distributions", xticks=[], yticks=[], aspect="equal")


def plot(clouds, D2, uniform, dpp, low, path):
    """One typical sample of each kind (median smallest distance), and the smallest distances of all samples."""
    P = mds(D2)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), width_ratios=[1, 1, 0.8])
    bins = np.linspace(0, max(v.max() for v in low.values()) * 1.05, 35)
    for ax, sets, name, color in ((axes[0], uniform, "uniform", BLUE), (axes[1], dpp, "k-DPP", RED)):
        typical = int(np.argmin(np.abs(low[name] - np.median(low[name]))))
        draw_sample(ax, P, clouds, sets[typical], name, color)
        axes[2].hist(low[name], bins=bins, alpha=0.6, density=True, label=name, color=color)
    axes[2].set(title="smallest distance within a sample", xlabel="sliced Wasserstein distance", yticks=[])
    axes[2].legend()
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
