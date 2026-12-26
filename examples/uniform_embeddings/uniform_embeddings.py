# SPDX-License-Identifier: MIT
"""Self-supervised embeddings of digits on the sphere, spread by a distance to the uniform law.

A small network sends two distorted copies of each digit to nearby points of the sphere S^2 (alignment). Alone, this
loss sends all digits to one point. A second term keeps the embeddings close to the uniform law. Four such terms are
compared, each with several weights, and also no term. The labels are used only for the evaluation.

All weights and seeds of a term are trained at the same time: the distances accept a batch of clouds.

Usage: python uniform_embeddings.py [--quick]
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
import ot
import torch
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

import sliced_transport as st

BLUE, RED, GREEN, PURPLE, GRAY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#7F7F7F"
WIDTH = 256
NONE = "no term"


def uniform_like(Z):
    """A fresh uniform sample of the sphere, one per cloud."""
    return F.normalize(torch.randn_like(Z), dim=-1)


def ssw_uniform(Z, L):
    return st.spherical_sliced_wasserstein_uniform(Z, n_projections=L) ** 2


def lssot(Z, L):
    return st.linear_spherical_sliced_ot(Z, uniform_like(Z), n_projections=L) ** 2


def s3w(Z, L):
    return st.stereographic_sliced_wasserstein(Z, uniform_like(Z), n_projections=L) ** 2


def gaussian_kernel(Z, L):
    """The uniformity loss of Wang and Isola (2020), with t = 2. It uses all pairs, and no projection."""
    n = Z.shape[-2]
    squared = 2 - 2 * Z @ Z.transpose(-1, -2)
    off = ~torch.eye(n, dtype=torch.bool, device=Z.device)
    return torch.log((torch.exp(-2 * squared) * off).sum((-2, -1)) / (n * (n - 1)))


TERMS = {
    "SSW to uniform": (ssw_uniform, (5, 20, 80, 320), BLUE, "o"),
    "LSSOT": (lssot, (5, 20, 80, 320), GREEN, "s"),
    "S3W": (s3w, (1, 5, 20, 80), PURPLE, "^"),
    "Gaussian kernel": (gaussian_kernel, (0.12, 0.25, 1, 4), RED, "D"),
}


def load_data():
    """Digits as (n, 64) in [0, 1]: training images, held-out images, and their labels."""
    X, y = load_digits(return_X_y=True)
    return train_test_split((X / 16).astype(np.float32), y, test_size=500, random_state=0, stratify=y)


def augment(X, generator):
    """Move every image by up to one pixel and add noise."""
    shift = (2 * torch.rand(len(X), 2, device=X.device, generator=generator) - 1) * 2 / 8
    A = torch.zeros(len(X), 2, 3, device=X.device)
    A[:, 0, 0] = A[:, 1, 1] = 1
    A[:, :, 2] = shift
    grid = F.affine_grid(A, (len(X), 1, 8, 8), align_corners=False)
    moved = F.grid_sample(X.view(-1, 1, 8, 8), grid, align_corners=False).view(len(X), 64)
    return moved + 0.1 * torch.randn(moved.shape, device=X.device, generator=generator)


def init_networks(seeds, device):
    """One network per seed, stacked: [W1, b1, W2, b2, W3, b3] with a first axis for the network."""
    sizes, layers = (64, WIDTH, WIDTH, 3), []
    for seed in seeds:
        generator = torch.Generator().manual_seed(int(seed))
        layers.append([p for i, o in zip(sizes, sizes[1:]) for p in
                       (torch.randn(i, o, generator=generator) * (2 / i) ** 0.5, torch.zeros(1, o))])
    return [torch.stack(p).to(device).requires_grad_() for p in zip(*layers)]


def embed(params, X):
    """Features (networks, n, WIDTH) and points of the sphere (networks, n, 3). X is (n, 64) or (networks, n, 64)."""
    W1, b1, W2, b2, W3, b3 = params
    H = F.relu(F.relu(X @ W1 + b1) @ W2 + b2)
    return H, F.normalize(H @ W3 + b3, dim=-1)


def train(term, weights, seeds, X, steps, batch, L):
    """Train one network per (weight, seed). Returns the networks and the milliseconds per step."""
    params = init_networks(seeds, X.device)
    weights = torch.tensor(weights, dtype=X.dtype, device=X.device)
    optimizer = torch.optim.Adam(params, lr=1e-3)
    generator = torch.Generator(X.device).manual_seed(0)
    torch.manual_seed(0)
    for step in range(steps + 10):
        if step == 10:
            torch.cuda.synchronize() if X.is_cuda else None
            start = time.perf_counter()
        images = X[torch.randperm(len(X), device=X.device, generator=generator)[:batch]]
        A, B = (embed(params, augment(images, generator))[1] for _ in range(2))
        loss = ((A - B) ** 2).sum(-1).mean(-1)
        if term is not None:
            loss = loss + weights * (term(A, L) + term(B, L)) / 2
        optimizer.zero_grad(set_to_none=True)
        loss.sum().backward()
        optimizer.step()
    torch.cuda.synchronize() if X.is_cuda else None
    return params, 1e3 * (time.perf_counter() - start) / steps


def step_times(X, cfg):
    """Milliseconds per step for one network on the CPU: median, smallest and largest of some rounds over the terms."""
    times = {name: [] for name in (NONE, *TERMS)}
    for _ in range(1 if cfg.quick else 15):
        for name in times:
            term = TERMS[name][0] if name in TERMS else None
            times[name].append(train(term, (1,), (0,), X, 5 if cfg.quick else 20, cfg.batch, cfg.projections)[1])
    return {name: [float(np.median(t)), min(t), max(t)] for name, t in times.items()}


def spread_points(n):
    """n well spread points of the sphere (a Fibonacci spiral)."""
    z, angle = 1 - (2 * np.arange(n) + 1) / n, np.pi * (1 + 5 ** 0.5) * np.arange(n)
    r = np.sqrt(1 - z ** 2)
    return np.stack([r * np.cos(angle), r * np.sin(angle), z], axis=1)


def distance_to_uniform(Z):
    """Exact geodesic W_2, in radians, to as many well spread points. No training term uses this number."""
    Z = Z.astype(float)
    cost = np.arccos(np.clip(Z @ spread_points(len(Z)).T, -1, 1)) ** 2
    return float(np.sqrt(ot.emd2([], [], cost)))


def evaluate(params, data):
    """One dictionary per network, on the held-out images."""
    X, X_new, y, y_new = data
    device, rows = params[0].device, []
    with torch.no_grad():
        (H, Z), (H_new, Z_new) = ([v.cpu().numpy() for v in embed(params, torch.tensor(x, device=device))]
                                  for x in (X, X_new))
    for h, z, h_new, z_new in zip(H, Z, H_new, Z_new):
        scale = h.std() + 1e-12
        linear = LogisticRegression(max_iter=100, tol=1e-2).fit(h / scale, y)
        rows.append({"knn": KNeighborsClassifier(20).fit(z, y).score(z_new, y_new),
                     "linear": linear.score(h_new / scale, y_new), "uniform": distance_to_uniform(z_new)})
    return rows, Z_new


def summary(rows):
    """Mean and standard deviation over the seeds."""
    return {key: [float(np.mean([r[key] for r in rows])), float(np.std([r[key] for r in rows]))] for key in rows[0]}


def references(data, seeds):
    """Untrained networks, the raw pixels, and the distance of a uniform sample to the well spread points."""
    X, X_new, y, y_new = data
    rng = np.random.default_rng(0)
    samples = [rng.standard_normal((len(X_new), 3)) for _ in seeds]
    floor = [distance_to_uniform(S / np.linalg.norm(S, axis=1, keepdims=True)) for S in samples]
    return {"untrained network": summary(evaluate(init_networks(seeds, "cpu"), data)[0]),
            "raw pixels": {"knn": KNeighborsClassifier(20).fit(X, y).score(X_new, y_new)},
            "uniform sample": {"uniform": [float(np.mean(floor)), float(np.std(floor))]}}


def run(cfg, out):
    data = load_data()
    X = torch.tensor(data[0], device=cfg.device)
    seeds = list(range(cfg.seed, cfg.seed + cfg.seeds))
    results = {"steps": cfg.steps, "batch": cfg.batch, "projections": cfg.projections, "seeds": seeds,
               "device": cfg.device, "references": references(data, seeds), "terms": {}}
    clouds = {}
    for name, (term, weights, _, _) in ({NONE: (None, (0,), GRAY, "x")} | TERMS).items():
        weights = weights[1:3] if cfg.quick and term else weights
        params, _ = train(term, np.repeat(weights, len(seeds)), np.tile(seeds, len(weights)), X, cfg.steps, cfg.batch,
                          cfg.projections)
        rows, Z = evaluate(params, data)
        table = {str(w): summary(rows[k * len(seeds):(k + 1) * len(seeds)]) for k, w in enumerate(weights)}
        best = max(range(len(weights)), key=lambda k: table[str(weights[k])]["knn"][0])
        results["terms"][name] = {"weights": table, "best": str(weights[best])}
        clouds[name] = Z[best * len(seeds)]
        print(f"{name}: {results['terms'][name]}", flush=True)
    for name, ms in step_times(X.cpu(), cfg).items():
        results["terms"][name]["ms per step"] = ms
    plot(results, clouds, data[3], out / "uniform_embeddings.png")
    return results


def draw_map(ax, Z, y, title):
    """All the embeddings on an equal-area map of the sphere (Mollweide)."""
    longitude, latitude = np.arctan2(Z[:, 1], Z[:, 0]), np.arcsin(np.clip(Z[:, 2], -1, 1))
    for k in range(10):
        ax.scatter(longitude[y == k], latitude[y == k], marker=f"${k}$", color=plt.cm.tab10(k), s=26, lw=0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=14)


def plot(results, clouds, y, path):
    fig = plt.figure(figsize=(11.5, 6), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.15))
    accuracy = {name: term["weights"][term["best"]]["knn"][0] for name, term in results["terms"].items()}
    titles = (f"alignment alone: accuracy {accuracy[NONE]:.2f}",
              f"alignment and SSW to uniform: accuracy {accuracy['SSW to uniform']:.2f}")
    for k, (name, title) in enumerate(zip((NONE, "SSW to uniform"), titles)):
        draw_map(fig.add_subplot(grid[k, 0], projection="mollweide"), clouds[name], y, title)
    handles = [plt.Line2D([], [], marker="o", ls="", color=plt.cm.tab10(k), label=str(k)) for k in range(10)]
    fig.axes[1].legend(handles=handles, loc="upper center", ncols=10, frameon=False, columnspacing=0.3,
                       handletextpad=-0.4, bbox_to_anchor=(0.5, 0), fontsize=12)
    ax = fig.add_subplot(grid[:, 1])
    names = ["untrained network", NONE, *TERMS]
    colors = [GRAY, GRAY, *(color for _, _, color, _ in TERMS.values())]
    best = [results["references"]["untrained network"]["knn"],
            *(term["weights"][term["best"]]["knn"] for term in (results["terms"][name] for name in names[1:]))]
    bars = ax.barh(range(len(names)), [m for m, _ in best], xerr=[s for _, s in best], color=colors, height=0.62,
                   error_kw={"lw": 2, "capsize": 4, "ecolor": "0.2"})
    ax.bar_label(bars, [f"{m:.2f}" for m, _ in best], padding=8, fontsize=13)
    ax.set_yticks(range(len(names)), ["alignment alone" if name == NONE else name for name in names], fontsize=13)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.9)
    ax.set_xlabel("accuracy on new digits", fontsize=13)
    ax.set_title(f"mean and spread over {len(results['seeds'])} seeds", fontsize=14)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="small smoke test")
    ap.add_argument("--seed", type=int, default=0, help="first seed")
    ap.add_argument("--seeds", type=int, default=None, help="number of seeds (default 5, quick 2)")
    ap.add_argument("--steps", type=int, default=None, help="training steps (default 400, quick 40)")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--projections", type=int, default=32)
    ap.add_argument("--device", default=None, help="default: the GPU if there is one, and the CPU with --quick")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: outputs, or outputs/quick)")
    cfg = ap.parse_args(argv)
    cfg.device = cfg.device or ("cuda" if torch.cuda.is_available() and not cfg.quick else "cpu")
    cfg.steps = cfg.steps or (40 if cfg.quick else 400)
    cfg.seeds = cfg.seeds or (2 if cfg.quick else 5)
    out = cfg.out or HERE / "outputs" / ("quick" if cfg.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    results = run(cfg, out)
    results["seconds"] = round(time.perf_counter() - start, 1)
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"{results['references']}\n{results['seconds']} s, written to {out}")
    return results


if __name__ == "__main__":
    main()
