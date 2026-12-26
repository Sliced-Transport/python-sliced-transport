# SPDX-License-Identifier: MIT
"""Slicing images with random convolutions instead of random directions.

``convolution_sliced_wasserstein`` projects an image with a few small random kernels. This script
compares its cost with that of the usual sliced Wasserstein distance, and uses both as losses to move
noise images towards patches of photographs, with a tuned rate for each loss and at equal time.
"""

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import ot
import torch
from sklearn.datasets import load_sample_image

import sliced_transport as st

GRAY, BLUE = "#6B6B6B", "#0072B2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def patches(n, size, seed):
    """Random square patches (n, 3, size, size) of the two scikit-learn photographs, in [0, 1]."""
    rng = np.random.default_rng(seed)
    images = [load_sample_image(f) / 255.0 for f in ("china.jpg", "flower.jpg")]
    out = []
    for i in range(n):
        im = images[i % 2]
        r, c = (int(rng.integers(0, s - 2 * size)) for s in im.shape[:2])
        out.append(im[r:r + 2 * size:2, c:c + 2 * size:2].transpose(2, 0, 1))
    return torch.as_tensor(np.stack(out), dtype=torch.float32, device=DEVICE)


def linear_sw(X, Y, L, rng):
    """Squared sliced Wasserstein distance of flattened images: a projection is as large as an image."""
    return st.sliced_cost(X.flatten(1), Y.flatten(1), n_projections=L, rng=rng)


def conv_sw(X, Y, L, rng, **kw):
    """Squared convolution sliced Wasserstein distance: images (n, channels, height, width) go in as they are."""
    return st.convolution_sliced_wasserstein(X, Y, n_projections=L, rng=rng, **kw) ** 2


def n_parameters(size, kind):
    """Numbers that define one projection of an image with 3 channels."""
    P = st.projections.Convolution((3, size, size), kind) if kind else st.Linear()
    return int(np.prod(P.param_shape(3 * size * size)))


def seconds(f, reps):
    """Median time of f() after one call to warm up."""
    f()
    times = []
    for _ in range(reps):
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        f()
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    return float(np.median(times))


def flow(loss, X, steps, lr, every):
    """Adam on the images X for a stochastic loss(X, step): copies of X every few steps, and the time of a step."""
    X = X.clone().requires_grad_(True)
    opt = torch.optim.Adam([X], lr=lr)
    copies = {}
    t = time.perf_counter()
    for k in range(steps):
        opt.zero_grad()
        loss(X, k).backward()
        opt.step()
        if (k + 1) % every == 0:
            copies[k + 1] = X.detach().clone()
    float(X.detach().sum())
    return copies, (time.perf_counter() - t) / steps


def exact_w2(X, Y):
    """Exact Wasserstein distance between two sets of flattened images (POT)."""
    M = ot.dist(X.flatten(1).double().cpu().numpy(), Y.flatten(1).double().cpu().numpy())
    return float(ot.emd2([], [], M)) ** 0.5


def cost_of_a_loss(sizes):
    """Numbers that define a projection, and time of one loss, for square images of the given sizes."""
    rows = {}
    for s in sizes:
        A, B = torch.rand(2, 32, 3, s, s, device=DEVICE)
        linear, conv = (partial(f, A, B, 500, 0) for f in (linear_sw, conv_sw))
        rows[str(s)] = {
            "numbers_per_slice": {"linear": n_parameters(s, None), "convolution": n_parameters(s, "stride")},
            "milliseconds": {"linear": 1e3 * seconds(linear, 7), "convolution": 1e3 * seconds(conv, 7)}}
    return rows


def noise_to_photographs(n, size, steps, L, rates, seed):
    """Moves noise images towards the patches with each loss and rate; returns the numbers and the images.

    The losses are compared after the same number of steps, and after the time that the fastest loss needs for
    these steps. Each loss has the rate of the grid that is the best one for it in that comparison.
    """
    Y = patches(n, size, seed)
    X0 = torch.rand(Y.shape, generator=torch.Generator().manual_seed(seed)).to(DEVICE)
    losses = {"linear projections": lambda X, k: linear_sw(X, Y, L, k),
              "convolution, stride": lambda X, k: conv_sw(X, Y, L, k),
              "convolution, dilation": lambda X, k: conv_sw(X, Y, L, k, layers="dilation")}
    every = steps // 30
    flow(losses["linear projections"], X0, every, rates[0], every)
    curves, copies, step_time = {}, {}, {}
    for name, loss in losses.items():
        runs = {lr: flow(loss, X0, steps, lr, every) for lr in rates}
        copies[name] = {lr: c for lr, (c, _) in runs.items()}
        curves[name] = {lr: {k: exact_w2(x, Y) for k, x in c.items()} for lr, (c, _) in runs.items()}
        step_time[name] = float(np.median([t for _, t in runs.values()]))
    budget = steps * min(step_time.values())
    numbers = {"start": {"exact_W2_to_the_patches": exact_w2(X0, Y)}, "steps": steps,
               "equal_time_seconds": round(budget, 1)}
    images = {"noise (start)": X0}
    for name in losses:
        affordable = max(every, min(steps, int(budget / step_time[name] + 1e-6) // every * every))
        numbers[name] = {"milliseconds_per_step": round(1e3 * step_time[name], 2)}
        for case, k in (("equal_steps", steps), ("equal_time", affordable)):
            by_rate = {lr: curves[name][lr][k] for lr in rates}
            best = min(by_rate, key=by_rate.get)
            numbers[name][case] = {"steps": k, "best_rate": best, "exact_W2_to_the_patches": by_rate[best],
                                   "exact_W2_for_each_rate": {str(lr): v for lr, v in by_rate.items()}}
        images[name] = copies[name][best][affordable]
    images["photographs (target)"] = Y
    return numbers, images


def run(quick, seed, out):
    """Both experiments and the figures; returns the numbers."""
    n, size, steps, L = (16, 16, 30, 50) if quick else (64, 32, 1500, 100)
    rates = [0.02, 0.05] if quick else [0.0025, 0.005, 0.01, 0.02, 0.04, 0.08]
    results = {"device": DEVICE, "cost_of_a_loss": cost_of_a_loss([16, 32] if quick else [32, 64, 128])}
    results["flow"], images = noise_to_photographs(n, size, steps, L, rates, seed)
    plot_slices(results["cost_of_a_loss"], out / "convolution_slices.png")
    plot_flow(images, results["flow"], out / "image_flow.png")
    return results


def plot_slices(costs, path):
    """Left: the numbers of one projection of each kind, one cell per number. Right: time of a loss."""
    sizes = sorted(costs, key=int)
    numbers = costs[sizes[-1]]["numbers_per_slice"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), width_ratios=[1.5, 1])
    side = int(np.ceil(numbers["linear"] ** 0.5))
    small = int(np.ceil(numbers["convolution"] ** 0.5))
    rng = np.random.default_rng(0)
    left.imshow(rng.standard_normal((side, side)), cmap="Greys", vmin=-4, vmax=4, extent=(0, 1, 0, 1))
    at = np.stack(np.divmod(np.arange(numbers["convolution"]), small)[::-1], 1) / side
    for x, y in at:
        left.add_patch(plt.Rectangle((1.6 + x, 0.5 - y), 1 / side, 1 / side, color=BLUE, lw=0))
    left.text(0.5, 1.05, "usual projection", ha="center", fontsize=17, color=GRAY)
    left.text(0.5, -0.05, f"{numbers['linear']:,} numbers", ha="center", va="top", fontsize=17, color=GRAY)
    left.text(1.6, 1.05, "convolution projection", ha="center", fontsize=17, color=BLUE)
    left.text(1.6, -0.05, f"{numbers['convolution']} numbers", ha="center", va="top", fontsize=17, color=BLUE)
    left.annotate("drawn at the\nsame scale", (1.6, 0.515), (1.6, 0.72), ha="center", fontsize=13, color="0.35",
                  arrowprops=dict(arrowstyle="->", color="0.35"))
    left.set(xlim=(-0.02, 2.1), ylim=(-0.2, 1.2), aspect="equal")
    left.axis("off")
    x = [int(s) for s in sizes]
    for kind, label, color, shift, va in (("linear", "usual projections", GRAY, 1.25, "bottom"),
                                          ("convolution", "convolution projections", BLUE, 0.42, "top")):
        y = [costs[s]["milliseconds"][kind] for s in sizes]
        right.plot(x, y, "o-", ms=9, lw=2.5, color=color)
        right.text(x[-1], y[-1] * shift, f"{label}\n{y[-1]:.{0 if y[-1] >= 10 else 1}f} ms", ha="right", va=va, fontsize=14,
                   color=color)
    right.set(yscale="log", xscale="log", ylim=(1.5, 400), xlim=(x[0] * 0.85, x[-1] * 1.15))
    right.set_xticks(x, [f"{s}\u00d7{s}" for s in sizes], fontsize=13)
    right.set_yticks([3, 10, 30, 100], ["3", "10", "30", "100"], fontsize=13)
    right.minorticks_off()
    right.set_xlabel("image size", fontsize=14)
    right.set_title("Time of one loss (ms)", fontsize=16)
    right.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_flow(images, numbers, path):
    """Sixteen images of each set, in a 4 x 4 mosaic, with the exact distance to the patches."""
    distance = {"noise (start)": numbers["start"]["exact_W2_to_the_patches"]}
    distance |= {name: r["equal_time"]["exact_W2_to_the_patches"] for name, r in numbers.items()
                 if isinstance(r, dict) and "equal_time" in r}
    fig, axes = plt.subplots(1, len(images), figsize=(3 * len(images), 3.8))
    for ax, (name, X) in zip(axes, images.items()):
        first = X[:16].clamp(0, 1).cpu().numpy().transpose(0, 2, 3, 1)
        rows = [np.concatenate(list(first[r:r + 4]), axis=1) for r in range(0, 16, 4)]
        ax.imshow(np.concatenate(rows, axis=0))
        ax.axis("off")
        title = f"\n$W_2$ = {distance[name]:.1f}" if name in distance else "\n"
        ax.set_title(name + title, fontsize=15)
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
