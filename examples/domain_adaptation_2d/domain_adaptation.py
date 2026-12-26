# SPDX-License-Identifier: MIT
"""2D optimal-transport domain adaptation on rotated two-moons (sliced_transport example).

A labeled source domain (``make_moons``) and an unlabeled target domain (another
``make_moons`` sample, rotated by ``angle`` degrees and shifted) are coupled by a
transport plan P (n x m). Target labels are then predicted by **label propagation**:
target point j gets the class that sends it the most mass,

    yhat_j = argmax_c  sum_i P_ij [y_i = c].

We also report the classic OTDA variant **mapped 1-NN**: map every source point
with the barycentric projection x_i -> sum_j P_ij y_j / a_i, then classify the
target with a 1-NN fitted on the mapped, labeled source points.

Couplings compared (all on the same cost C = ||x - y||^2 / mean(C)):
  exact       ot.emd(a, b, C)
  sinkhorn    ot.sinkhorn(a, b, C, eps, method="sinkhorn_log")    (POT, torch backend)
  srot        sliced_transport.sliced_regularized_ot
              (Sliced-Regularized OT, Nguyen 2026, arXiv:2604.23944; kernel pi_SOT * exp(-C/eps))
  sliced      sliced_transport.sliced_plan(..., output="dense")      (mean of L 1D plans)
  no-adapt    1-NN on the raw source, applied to the target (baseline)

Run ``python domain_adaptation.py --help``; ``--quick`` is a < 30 s smoke test.
Outputs go to ``outputs/`` (``outputs/quick/`` with ``--quick``) or ``--out``.
"""

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ot
import torch
from sklearn.datasets import make_moons
from sklearn.neighbors import KNeighborsClassifier

import sliced_transport as st

SOURCE_COLOR = "#0072B2"
TARGET_COLOR = "#D55E00"
ACCENT_COLOR = "#009E73"
OTHER_COLOR = "#CC79A7"
CLASS_MARKERS = ("o", "^")
SOURCE_SHADES = (SOURCE_COLOR, "#7FC4EA")
TARGET_SHADES = (TARGET_COLOR, "#F5AE7C")


def cost_matrix(Xs, Xt):
    """Squared Euclidean cost matrix (library helper, accurate for nearby points)."""
    return st.sqeuclidean_cost(Xs, Xt)


def sliced_plan_dense(Xs, Xt, n_projections, seed):
    """Dense mean sliced plan (n, m): average of the L 1D monotone couplings."""
    return st.sliced_plan(Xs, Xt, n_projections=n_projections, rng=seed, output="dense")


def srot_plan(Xs, Xt, C, eps, n_projections, seed, n_iter, tol):
    """SROT plan: entropic OT towards the sliced reference coupling pi_SOT."""
    return st.sliced_regularized_ot(Xs, Xt, eps=eps, ground_cost=C, n_projections=n_projections, rng=seed,
                                    n_iter=n_iter, tol=tol, return_plan=True)[1]


def rotate(X, angle_deg, center):
    """Rotate 2D points by ``angle_deg`` degrees around ``center``."""
    t = np.deg2rad(angle_deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return (X - center) @ R.T + center


def random_moons(n, noise, rng):
    """Two moons with arc positions drawn uniformly (``make_moons`` spaces them evenly).

    Same geometry and class layout as ``sklearn.datasets.make_moons``; the arc
    parameters are redrawn so different seeds give genuinely different samples.
    """
    _, y = make_moons(n, noise=0.0, shuffle=False)
    t = rng.uniform(0.0, np.pi, n)
    X = np.where(y[:, None] == 0, np.stack([np.cos(t), np.sin(t)], 1),
                 np.stack([1.0 - np.cos(t), 0.5 - np.sin(t)], 1))
    X = X + noise * rng.standard_normal((n, 2))
    perm = rng.permutation(n)
    return X[perm], y[perm]


def make_domains(n, angle, seed, noise=0.1, shift=(0.3, 0.4)):
    """Source (Xs, ys) and target (Xt, yt): independent moons samples, target rotated + shifted."""
    Xs, ys = random_moons(n, noise, np.random.default_rng([seed, 0]))
    Xt, yt = random_moons(n, noise, np.random.default_rng([seed, 1]))
    center = np.array([0.5, 0.25])
    Xt = rotate(Xt, angle, center) + np.asarray(shift)
    return Xs.astype(np.float64), ys, Xt.astype(np.float64), yt


def label_propagation(P, ys, n_classes=2):
    """Target labels argmax_c sum_i P_ij [y_i = c]."""
    onehot = np.eye(n_classes)[ys]
    return np.argmax(P.T @ onehot, axis=1)


def barycentric_map(P, Xt):
    """Source points mapped to sum_j P_ij y_j / sum_j P_ij."""
    mass = P.sum(1, keepdims=True)
    return (P @ Xt) / np.maximum(mass, 1e-300)


def mapped_1nn(P, ys, Xt):
    """1-NN fitted on the barycentric images of the labeled source, applied to the target."""
    clf = KNeighborsClassifier(1).fit(barycentric_map(P, Xt), ys)
    return clf.predict(Xt)


def accuracies(P, ys, Xt, yt):
    return {"lp": float(np.mean(label_propagation(P, ys) == yt)),
            "map1nn": float(np.mean(mapped_1nn(P, ys, Xt) == yt))}


def _np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def all_plans(Xs, Xt, args, seed, eps_list):
    """Every coupling for one domain pair: dict name -> (n, m) numpy plan (eps methods keyed by eps)."""
    dev = torch.device(args.device)
    Xs_t = torch.tensor(Xs, device=dev)
    Xt_t = torch.tensor(Xt, device=dev)
    C_t = cost_matrix(Xs_t, Xt_t)
    C_t = C_t / C_t.mean()
    C = _np(C_t)
    n, m = C.shape
    a, b = np.full(n, 1.0 / n), np.full(m, 1.0 / m)
    plans = {"exact": ot.emd(a, b, C, numItermax=1_000_000)}
    plans["sliced"] = _np(sliced_plan_dense(Xs_t, Xt_t, args.n_projections, seed))
    a_t, b_t = torch.tensor(a, device=dev), torch.tensor(b, device=dev)
    for eps in eps_list:
        plans[("sinkhorn", eps)] = _np(ot.sinkhorn(a_t, b_t, C_t, eps, method="sinkhorn_log",
                                                   numItermax=args.n_iter, stopThr=args.tol))
        plans[("srot", eps)] = _np(srot_plan(Xs_t, Xt_t, C_t, eps, args.n_projections, seed,
                                             args.n_iter, args.tol))
    return plans


def run_pair(angle, seed, args, eps_list):
    """Accuracies of every method on one (angle, seed) domain pair."""
    Xs, ys, Xt, yt = make_domains(args.n, angle, seed)
    plans = all_plans(Xs, Xt, args, seed, eps_list)
    out = {key: accuracies(P, ys, Xt, yt) for key, P in plans.items()}
    base = KNeighborsClassifier(1).fit(Xs, ys).predict(Xt)
    out["no-adapt"] = {"lp": float(np.mean(base == yt)), "map1nn": float(np.mean(base == yt))}
    return out, (Xs, ys, Xt, yt, plans)


def _scatter_classes(ax, X, y, color, label, s=14):
    for c, mk in enumerate(CLASS_MARKERS):
        sel = y == c
        ax.scatter(X[sel, 0], X[sel, 1], marker=mk, s=s, color=color, lw=0.8, label=f"{label}class {c}")


def plot_domains(Xs, ys, Xt, yt, plan, path):
    """Left: labeled source and target without labels. Right: the labels that a plan carries to the target."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True)
    left.scatter(*Xt.T, s=26, color=TARGET_COLOR, alpha=0.35, lw=0)
    pred = label_propagation(plan, ys)
    for ax, X, y, shades in ((left, Xs, ys, SOURCE_SHADES), (right, Xt, pred, TARGET_SHADES)):
        for c, (mk, color) in enumerate(zip(CLASS_MARKERS, shades)):
            ax.scatter(*X[y == c].T, marker=mk, s=34, color=color, lw=0)
    bad = pred != yt
    right.scatter(*Xt[bad].T, marker="x", s=80, lw=2, color="0.25")
    handle = partial(plt.Line2D, [], [], ls="", ms=9)
    left.legend(handles=[handle(marker="o", color=SOURCE_SHADES[0], label="source, class 0"),
                         handle(marker="^", color=SOURCE_SHADES[1], label="source, class 1"),
                         handle(marker="o", color=TARGET_COLOR, alpha=0.35, label="target, no labels")],
                fontsize=13, loc="lower center", ncols=3, bbox_to_anchor=(0.5, -0.14), frameon=False,
                handletextpad=0.1, columnspacing=1)
    right.legend(handles=[handle(marker="o", color=TARGET_SHADES[0], label="class 0"),
                          handle(marker="^", color=TARGET_SHADES[1], label="class 1"),
                          handle(marker="x", mew=2, color="0.25", label="error")],
                 fontsize=13, loc="lower center", ncols=3, bbox_to_anchor=(0.5, -0.14), frameon=False,
                 handletextpad=0.1, columnspacing=1)
    left.set_title("Labels in the source only", fontsize=16)
    right.set_title(f"Labels from the sliced plan: {np.mean(~bad):.0%} right", fontsize=16)
    for ax in (left, right):
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_methods(ys, Xt, yt, plans, eps_show, angle, path):
    """Top: barycentric images of the source; bottom: label-propagation predictions on the target."""
    keys = [("exact", "exact plan"), (("sinkhorn", eps_show), rf"Sinkhorn, $\varepsilon = {eps_show:g}$"),
            (("srot", eps_show), rf"SROT, $\varepsilon = {eps_show:g}$"), ("sliced", "average sliced plan")]
    fig, axes = plt.subplots(2, len(keys), figsize=(3.4 * len(keys), 5.6 if angle < 30 else 7.4), sharex=True, sharey=True)
    for k, (key, title) in enumerate(keys):
        P = plans[key]
        ax = axes[0, k]
        ax.scatter(Xt[:, 0], Xt[:, 1], s=8, c=TARGET_COLOR, alpha=0.35, lw=0)
        _scatter_classes(ax, barycentric_map(P, Xt), ys, SOURCE_COLOR, "moved source, ", s=10)
        ax.set_title(f"{title}\nmoved source points", fontsize=13)
        ax = axes[1, k]
        pred = label_propagation(P, ys)
        _scatter_classes(ax, Xt, pred, TARGET_COLOR, "", s=12)
        bad = pred != yt
        ax.scatter(Xt[bad, 0], Xt[bad, 1], marker="x", c="0.2", s=22, lw=0.9, label="error")
        ax.set_title(f"vote: accuracy {np.mean(~bad):.3f}", fontsize=13)
    for ax in axes.ravel():
        ax.set_aspect("equal")
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="lower center", ncols=3, frameon=False)
    fig.suptitle(f"Turn of {angle:g}\u00b0: source blue, target vermillion (marker: class, cross: error)", fontsize=14)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_acc_vs_eps(summary, eps_list, angles, metric, path):
    fig, axes = plt.subplots(1, len(angles), figsize=(4.4 * len(angles), 3.6), squeeze=False)
    for ax, angle in zip(axes[0], angles):
        s = summary[str(angle)]
        for name, color in (("sinkhorn", SOURCE_COLOR), ("srot", TARGET_COLOR)):
            mu = np.array([s[f"{name} eps={e:g}"][metric][0] for e in eps_list])
            sd = np.array([s[f"{name} eps={e:g}"][metric][1] for e in eps_list])
            ax.plot(eps_list, mu, "o-", color=color, label="Sinkhorn" if name == "sinkhorn" else "SROT")
            ax.fill_between(eps_list, mu - sd, mu + sd, color=color, alpha=0.15)
        for name, label, color, ls in (("exact", "exact plan", "0.35", "--"),
                                       ("sliced", "average sliced plan", ACCENT_COLOR, "-."),
                                       ("no-adapt", "no transport", OTHER_COLOR, ":")):
            ax.axhline(s[name][metric][0], color=color, ls=ls, lw=1.8, label=label)
        ax.set_xscale("log")
        ax.set_xlabel(r"$\varepsilon$ / mean cost", fontsize=12)
        ax.set_title(f"turn of {float(angle):g}\u00b0", fontsize=13)
        ax.set_ylim(0.4, 1.02)
    axes[0, 0].set_ylabel({"lp": "accuracy of the vote", "map1nn": "accuracy of the map"}[metric], fontsize=12)
    axes[0, len(angles) // 2].legend(fontsize=10, loc="lower left", ncols=2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--quick", action="store_true", help="smoke test (< 30 s)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--n", type=int, default=300, help="points per domain")
    p.add_argument("--angles", type=float, nargs="+", default=[20.0, 40.0, 60.0], help="target rotations (deg)")
    p.add_argument("--seeds", type=int, default=5, help="number of random domain pairs per angle")
    p.add_argument("--eps", type=float, nargs="+", default=[0.01, 0.03, 0.1, 0.3, 1.0, 3.0],
                   help="eps grid, relative to mean(C)")
    p.add_argument("--n-projections", type=int, default=100, help="projections of the sliced plan / SROT reference")
    p.add_argument("--n-iter", type=int, default=20000, help="max Sinkhorn / SROT iterations")
    p.add_argument("--tol", type=float, default=1e-8, help="marginal error tolerance")
    p.add_argument("--seed", type=int, default=0, help="first seed")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)
    if args.quick:
        args.n, args.angles, args.seeds, args.eps = 200, [40.0], 2, [0.01, 0.1, 1.0]
    if args.out is None:
        args.out = HERE / "outputs" / ("quick" if args.quick else "")
    return args


def _key(k):
    return k if isinstance(k, str) else f"{k[0]} eps={k[1]:g}"


def summarize(runs):
    """{method: {metric: (mean, std)}} over seeds."""
    keys = runs[0].keys()
    return {_key(k): {mt: (float(np.mean([r[k][mt] for r in runs])), float(np.std([r[k][mt] for r in runs])))
                      for mt in ("lp", "map1nn")} for k in keys}


def best_eps(summary, name, metric, eps_list):
    """Eps with the best mean accuracy at one angle, and this accuracy. It uses the hidden target labels."""
    eps = max(eps_list, key=lambda e: summary[f"{name} eps={e:g}"][metric][0])
    return eps, summary[f"{name} eps={eps:g}"][metric][0]


def write_table(summary, angles, eps_list, path):
    cols = ["no-adapt", "exact", "sliced"]
    for name in ("sinkhorn", "srot"):
        cols += [f"{name} eps={e:g}" for e in eps_list]
    lines = []
    for metric, title in (("lp", "Label propagation accuracy"), ("map1nn", "Mapped 1-NN accuracy")):
        lines += [f"### {title} (mean +- std over seeds)", "", "| method | " + " | ".join(f"{a:g} deg" for a in angles)
                  + " |", "|---|" + "---|" * len(angles)]
        for c in cols:
            cells = [f"{summary[str(a)][c][metric][0]:.3f} +- {summary[str(a)][c][metric][1]:.3f}" for a in angles]
            lines.append(f"| {c} | " + " | ".join(cells) + " |")
        for name in ("sinkhorn", "srot"):
            best = [best_eps(summary[str(a)], name, metric, eps_list) for a in angles]
            lines.append(f"| {name}, best eps (chosen with the target labels) | "
                         + " | ".join(f"{acc:.3f} (eps={e:g})" for e, acc in best) + " |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return "\n".join(lines)


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    eps_list = list(args.eps)
    summary, raw = {}, {}
    for angle in args.angles:
        runs = []
        for s in range(args.seeds):
            res, data = run_pair(angle, args.seed + s, args, eps_list)
            runs.append(res)
            if s == 0:
                Xs, ys, Xt, yt, plans = data
                tag = f"{angle:g}"
                plot_domains(Xs, ys, Xt, yt, plans["sliced"], args.out / f"domains_{tag}.png")
                eps_show = min(eps_list, key=lambda e: abs(np.log(e / 0.1)))
                plot_methods(ys, Xt, yt, plans, eps_show, angle, args.out / f"methods_{tag}.png")
        summary[str(angle)] = summarize(runs)
        raw[str(angle)] = [{_key(k): v for k, v in r.items()} for r in runs]
        print(f"angle {angle:g}: exact {summary[str(angle)]['exact']['lp'][0]:.3f}  "
              f"sliced {summary[str(angle)]['sliced']['lp'][0]:.3f}  ({time.perf_counter() - t0:.1f} s)", flush=True)
    angles = [str(a) for a in args.angles]
    plot_acc_vs_eps({a: summary[a] for a in angles}, eps_list, angles, "lp", args.out / "accuracy_vs_eps.png")
    plot_acc_vs_eps({a: summary[a] for a in angles}, eps_list, angles, "map1nn",
                    args.out / "accuracy_vs_eps_map1nn.png")
    table = write_table(summary, args.angles, eps_list, args.out / "results.md")
    runtime = time.perf_counter() - t0
    config = {k: v for k, v in vars(args).items() if k != "out"}
    with open(args.out / "results.json", "w", encoding="utf-8") as f:
        json.dump({"config": config, "runtime_s": runtime, "summary": summary, "runs": raw,
                   "versions": {"sliced_transport": st.__version__, "ot": ot.__version__, "torch": torch.__version__}},
                  f, indent=1)
    print(table)
    print(f"total {runtime:.1f} s -> {args.out}")
    return summary


if __name__ == "__main__":
    main()
