# SPDX-License-Identifier: MIT
"""How much of the true distance do a few optimized projections recover on new samples?

X is standard Gaussian in dimension d. Y differs only in a hidden random plane: it is shifted by 1 along one axis of the
plane, and has standard deviation 0.5 along the other. The projections are optimized on one pair of samples. The distances
are then measured on new pairs, so noise that was learned does not count. The true squared distance is 1 + 0.5^2 = 1.25.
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
import torch

import sliced_transport as st

TRUE = 1.25
METHODS = ("OSW, 2 projections", "max-SW", "learned distribution", "true plane", "random")
STYLES = {"OSW, 2 projections": ("#009E73", "^", "OSW, 2 projections"), "max-SW": ("#0072B2", "o", "Max-SW, 1 projection"),
          "random": ("0.35", "s", r"$d \times$ SW, random")}


def hidden_plane(d, seed):
    """Orthonormal basis (d, 2) of a random plane."""
    return np.linalg.qr(np.random.default_rng([seed, 31]).standard_normal((d, 2)))[0]


def sample_pair(n, d, plane, rng):
    """X ~ N(0, I), and Y ~ N(0, I) but with mean (1, 0) and standard deviations (1, 0.5) in the plane."""
    X, Y = rng.standard_normal((2, n, d))
    inside = rng.standard_normal((n, 2)) * [1, 0.5] + [1, 0]
    return X, Y - (Y @ plane) @ plane.T + inside @ plane.T


def sum_of_projections(X, Y, theta):
    """Sum of the squared 1D distances along the rows of theta."""
    return float(st.solve_line(theta @ X.T, theta @ Y.T).cost.sum())


def learn_distribution(X, Y, steps, seed, L=64, lr=0.05, diversity=0.5):
    """Distributional SW: the matrix W of a law of directions W e / |W e|, with e Gaussian, learned by ascent."""
    X, Y = torch.as_tensor(X), torch.as_tensor(Y)
    W = torch.eye(X.shape[1], dtype=X.dtype, requires_grad=True)
    optimizer = torch.optim.Adam([W], lr=lr)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        theta = torch.nn.functional.normalize(torch.randn(L, len(W), generator=generator, dtype=X.dtype) @ W.T, dim=1)
        overlap = ((theta @ theta.T).abs().sum() - L) / (L * (L - 1))
        loss = diversity * overlap - st.sliced_cost(X, Y, theta=theta)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return W.detach().numpy()


def unit(theta):
    return theta / np.linalg.norm(theta, axis=1, keepdims=True)


def learn(X, Y, steps, seed):
    """What is optimized on the training pair. OSW: the best of the default start and four random starts."""
    starts = [st.optimize_slices(X, Y, n_projections=2)]
    starts += [st.optimize_slices(X, Y, n_projections=2, init="random", rng=10 * seed + k) for k in range(4)]
    return {"OSW, 2 projections": max(starts, key=lambda result: float(result.value)).theta,
            "max-SW": st.optimize_slices(X, Y, constraint="sphere").theta,
            "learned distribution": learn_distribution(X, Y, steps, seed)}


def projections(learned, plane, rng, L=100):
    """Name -> projections (L, d) used on a new pair. The scale of the projections does not change the ratios below."""
    d = len(plane)
    return {**{name: learned[name] for name in ("OSW, 2 projections", "max-SW")},
            "learned distribution": unit(rng.standard_normal((L, d)) @ learned["learned distribution"].T),
            "true plane": unit(rng.standard_normal((L, 2))) @ plane.T, "random": unit(rng.standard_normal((L, d)))}


def one_dimension(d, n, steps, reps, seed):
    """For new pairs: share of the true squared distance, ratio of the distance to that between two samples of the same
    distribution, and share of the projections in the plane."""
    plane = hidden_plane(d, seed)
    rng = np.random.default_rng([seed, d])
    learned = learn(*sample_pair(n, d, plane, rng), steps, seed)
    different, equal = ({name: [] for name in METHODS} for _ in range(2))
    share = {}
    for _ in range(reps):
        pair, null = sample_pair(n, d, plane, rng), rng.standard_normal((2, n, d))
        for name, theta in projections(learned, plane, rng).items():
            different[name].append(sum_of_projections(*pair, theta) ** 0.5)
            equal[name].append(sum_of_projections(*null, theta) ** 0.5)
            share.setdefault(name, []).append(np.sum((theta @ plane) ** 2) / np.sum(theta**2))
    ratio = {name: float(np.mean(different[name]) / np.mean(equal[name])) for name in METHODS}
    share = {name: float(np.mean(values)) for name, values in share.items()}
    weight = {"OSW, 2 projections": 1, "max-SW": 1, "random": d / 100}
    of_true = {name: float(np.mean(np.square(different[name])) * w / TRUE) for name, w in weight.items()}
    return {"share_of_the_true_squared_distance": of_true, "ratio": ratio,
            "share_in_the_plane": share}, (pair, plane, learned["max-SW"][0])


def run(quick, seed, out):
    """The sweep over the dimension and the figure; returns the numbers."""
    dims, n, steps, reps = ([5, 50], 400, 60, 3) if quick else ([2, 5, 10, 20, 50, 100, 200], 1000, 300, 10)
    results = {"n": n, "repetitions": reps, "dimensions": {}}
    for d in dims:
        results["dimensions"][str(d)], shown = one_dimension(d, n, steps, reps, seed)
        if d == 50:
            pair, plane, direction = shown
    plot(results["dimensions"], pair, plane, direction, out / "held_out.png")
    return results


def plot(by_dimension, pair, plane, direction, path):
    """The hidden plane, two projections of the new points in dimension 50, and the shares against the dimension."""
    X, Y = pair
    random_direction = unit(np.random.default_rng(0).standard_normal((1, X.shape[1])))[0]
    with plt.rc_context({"font.size": 13, "axes.titlesize": 13, "legend.fontsize": 13}):
        fig = plt.figure(figsize=(9.4, 8.6))
        grid = fig.add_gridspec(2, 3, height_ratios=(1, 1.7))
        top = [fig.add_subplot(grid[0, k]) for k in range(3)]
        bottom = fig.add_subplot(grid[1, :])
        for Z, color, name in ((X, "#0072B2", "X"), (Y, "#D55E00", "Y")):
            top[0].scatter(*(Z @ plane).T, s=4, color=color, label=name)
            for ax, theta in ((top[1], random_direction), (top[2], direction)):
                bins = np.linspace(-4, 4, 33)
                ax.hist(Z @ theta, bins, color=color, alpha=0.3)
                ax.hist(Z @ theta, bins, color=color, histtype="step", lw=2.2)
        top[0].set(title="hidden plane, $d = 50$", aspect="equal")
        top[1].set(title="new points,\nrandom projection", yticks=[])
        top[2].set(title="new points,\nmax-SW projection", yticks=[])
        dims = [int(d) for d in by_dimension]
        for name, (color, marker, label) in STYLES.items():
            bottom.plot(dims, [r["share_of_the_true_squared_distance"][name] for r in by_dimension.values()], marker=marker,
                        lw=2.8, ms=8, color=color, label=label)
        bottom.axhline(1, color="0.3", lw=2, ls=":", label="true value")
        bottom.set(xscale="log", xlabel="dimension $d$", ylim=(0, 1.9), title="squared distance on new points / true value")
        bottom.set_xticks(dims, dims)
        bottom.minorticks_off()
        fig.tight_layout()
        top[2].legend(*top[0].get_legend_handles_labels(), loc="center left", bbox_to_anchor=(1.03, 0.5), frameon=False,
                      markerscale=4, handletextpad=0.3)
        bottom.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, handlelength=3)
        fig.savefig(path, dpi=160, bbox_inches="tight")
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
    (out / "held_out.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(results, indent=1))
    return results


if __name__ == "__main__":
    main()
