# SPDX-License-Identifier: MIT
"""Color transfer between images with sliced optimal transport (PST).

Pixels are point clouds in RGB ([0, 1]^3, ~2.7e5 points per image). Methods (the short id is used in the
options, the CSV file and the names of the JPEG files; figures and tables use the names of ``LABELS``):

- ``A-map``    iterative distribution transfer (IDT, Pitie et al. 2007) as a map:
               sliced_transport.SliceMatchingMap fitted on a random subsample of
               pixels, then applied to all pixels.
- ``A-iter``   the same algorithm on all pixels, with exact matches and no stored quantiles:
               at each step draw a random orthonormal RGB basis (sliced_transport.StiefelIID),
               solve the 3 1D problems with sliced_transport.solve_line, move every pixel to
               its 1D match along each axis.
- ``A-iter+GF`` the same, with the displacement field smoothed by a guided filter
               (guide = source luminance) to remove grain / JPEG-block artifacts.
- ``A-grad``   gradient descent (SGD) on sliced_transport.sliced_cost w.r.t. the source colors.
- ``B-plan``   one shot: barycentric projection of the averaged sliced plan
               (sliced_transport.sliced_barycentric), new_i = sum_j P_ij y_j / a_i, accumulated
               over chunks of projections so that the COO plan never holds L*(n+m)
               entries at once.
- ``EMD`` / ``Sinkhorn`` baselines: POT ot.da.EMDTransport / SinkhornTransport
               fitted on a pixel subsample, extended to all pixels by POT's
               out-of-sample maps. They get the same float32 torch tensors as the PST
               methods, so every time in one table refers to one device.

Metrics: sliced W2 (PST, fixed directions, all pixels) and exact W2 (POT emd2
on a fixed subsample) between output and target colors; an artifact proxy
(mean |gradient(output) - gradient(source)| on the luminance); runtimes of all
methods on the GPU and on the CPU; a feasibility sweep of sliced_transport.sliced_plan memory / time.

Usage::

    python color_transfer.py            # full resolution, about 5 min on an RTX 3060
    python color_transfer.py --quick    # downsampled smoke run, < 30 s

All randomness is seeded (``--seed``). Outputs go to ``--outdir``
(default: ./outputs next to this file, and ./outputs/quick with ``--quick``).
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "src")))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ot
import torch
from PIL import Image
from scipy.ndimage import uniform_filter

import sliced_transport as st

IMAGES = ("mountain.jpg", "sunset.jpg")
LABELS = {"A-map": "IDT map", "A-iter": "IDT, all pixels", "A-iter+GF": "IDT, smoothed", "A-grad": "gradient descent",
          "B-plan": "average sliced plan", "EMD": "exact OT (POT)", "Sinkhorn": "Sinkhorn (POT)"}
HISTOGRAM_METHODS = ("A-map", "B-plan", "Sinkhorn")


def label(name):
    """Full name of a method; other names (source, target) stay as they are."""
    method, _, rest = name.partition(":")
    return LABELS.get(method, method) + (f":{rest}" if rest else "")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--quick", action="store_true", help="downsampled smoke run (< 30 s)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--downsample", type=int, default=None, help="image downsampling factor (quick: 4, full: 1)")
    p.add_argument("--map-samples", type=int, default=None, help="A-map: pixels per image used to fit the map")
    p.add_argument("--iter-steps", type=int, default=None, help="A-map, A-iter: number of random bases (3 projections each)")
    p.add_argument("--grad-steps", type=int, default=None, help="A-grad: SGD steps")
    p.add_argument("--grad-projections", type=int, default=32, help="A-grad: projections per step")
    p.add_argument("--grad-lr", type=float, default=1.0,
                   help="A-grad: step relative to a full 1D-matching move (lr = grad_lr * n * d / 2)")
    p.add_argument("--plan-projections", type=int, default=None, help="B-plan: total number of projections L")
    p.add_argument("--plan-chunk", type=int, default=50, help="B-plan: projections per chunk")
    p.add_argument("--gf-radius", type=int, default=None, help="guided filter radius (pixels)")
    p.add_argument("--gf-eps", type=float, default=1e-3, help="guided filter regularization")
    p.add_argument("--emd-samples", type=int, default=None, help="pixels used to fit the POT baselines")
    p.add_argument("--sinkhorn-reg", type=float, default=2e-2,
                   help="entropic reg (colors in [0, 1]); 1e-2 is ~100x slower to fit")
    p.add_argument("--metric-samples", type=int, default=None, help="pixels for exact W2 (POT emd2)")
    p.add_argument("--metric-projections", type=int, default=1000, help="projections for the sliced W2 metric")
    p.add_argument("--no-cpu-timing", action="store_true", help="skip the timing of all methods on GPU and CPU")
    p.add_argument("--timing-repeats", type=int, default=3, help="runs per method and device (the median is kept)")
    p.add_argument("--no-feasibility", action="store_true", help="skip the sliced_plan scalability sweep")
    p.add_argument("--outdir", default=None)
    args = p.parse_args(argv)
    q = args.quick
    defaults = dict(downsample=4 if q else 1, map_samples=5000 if q else 50000,
                    iter_steps=20 if q else 40, grad_steps=30 if q else 60,
                    plan_projections=100 if q else 500, gf_radius=2 if q else 4,
                    emd_samples=500 if q else 2000, metric_samples=1000 if q else 2500)
    for k, v in defaults.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.outdir is None:
        args.outdir = os.path.join(HERE, "outputs", *(["quick"] if args.quick else []))
    if args.quick:
        args.no_feasibility = True
    return args


def load_image(name, downsample):
    """Image of the folder ``images`` as float32 (h, w, 3) in [0, 1]."""
    im = Image.open(os.path.join(HERE, "images", name)).convert("RGB")
    if downsample > 1:
        im = im.resize((im.width // downsample, im.height // downsample), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def timed(fn, device):
    """Run fn() and return (result, wall seconds), synchronizing CUDA."""
    sync(device)
    t0 = time.perf_counter()
    out = fn()
    sync(device)
    return out, time.perf_counter() - t0


def barycentric_rows(i, j, w, Yv, n):
    """Barycentric map (..., n) of batched 1D plans with entries (..., K), for the values Yv (..., m).

    Row i gets sum_k w_k Yv[j_k] / sum_k w_k over the entries with i_k = i.
    """
    num = torch.zeros(i.shape[:-1] + (n,), dtype=Yv.dtype, device=Yv.device)
    num.scatter_add_(-1, i, w * torch.gather(Yv, -1, j))
    mass = torch.zeros_like(num).scatter_add_(-1, i, w)
    return num / mass


def transfer_map(X, Y, steps, n_fit, seed):
    """A-map: iterative distribution transfer (IDT), fitted on n_fit random pixels, applied to all pixels."""
    rng = np.random.default_rng(seed)
    i, j = (torch.from_numpy(rng.choice(len(Z), min(n_fit, len(Z)), replace=False)).to(Z.device) for Z in (X, Y))
    return st.SliceMatchingMap(n_steps=steps, rng=seed).fit(X[i], Y[j]).transform(X)


def transfer_iterative(X, Y, steps, seed):
    """A-iter: IDT on all pixels, with exact 1D matches on random orthonormal RGB bases.

    Uses sliced_transport.StiefelIID for the bases and sliced_transport.solve_line(..., return_plan=True)
    for the 1D matchings (the barycentric map of the 1D plan handles n != m).
    """
    d = X.shape[1]
    frames = st.StiefelIID(k=d).sample(steps, d, rng=seed, like=X).transpose(1, 2)
    Z = X.clone()
    n = X.shape[0]
    for t in range(steps):
        theta = frames[t]
        u, v = theta @ Z.T, theta @ Y.T
        plan = st.solve_line(u, v, return_plan=True).plan
        target = barycentric_rows(plan.i, plan.j, plan.w, v, n)
        Z = Z + (target - u).T @ theta
    return Z


def transfer_gradient(X, Y, steps, n_projections, lr_rel, seed):
    """A-grad: SGD on SW_2^2 = sliced_transport.sliced_cost(Z, Y) w.r.t. the source colors Z.

    dSW/dZ_i = (2 / (n L)) sum_l theta_l (u_li - t_li); with lr = lr_rel * n * d / 2
    one step moves each pixel by lr_rel * (d / L) sum_l theta_l (t_li - u_li),
    i.e. a full 1D-matching move in expectation (E[theta theta^T] = I / d).
    """
    n, d = X.shape
    Z = X.clone().requires_grad_(True)
    opt = torch.optim.SGD([Z], lr=lr_rel * n * d / 2.0)
    for t in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = st.sliced_cost(Z, Y, n_projections=n_projections, rng=seed * 100003 + t)
        loss.backward()
        opt.step()
    return Z.detach()


def transfer_plan(X, Y, n_projections, chunk, seed):
    """B-plan: barycentric projection of the mean sliced plan, accumulated over chunks of projections."""
    return st.sliced_barycentric(X, Y, n_projections=n_projections, rng=seed, chunk_size=chunk)


def guided_filter(guide, src, radius, eps):
    """He et al. guided filter (gray guide (h, w), src (h, w, c)), box filters of size 2r+1."""
    size = 2 * radius + 1
    box = lambda z: uniform_filter(z, size=size, mode="reflect")
    mI = box(guide)
    vI = box(guide * guide) - mI * mI
    out = np.empty_like(src)
    for c in range(src.shape[2]):
        p = src[..., c]
        mp = box(p)
        cov = box(guide * p) - mI * mp
        A = cov / (vI + eps)
        B = mp - A * mI
        out[..., c] = box(A) * guide + box(B)
    return out


def smooth_displacement(src_img, out_img, radius, eps):
    """A+GF: guided-filter the displacement field out - src with the source luminance as guide."""
    gray = src_img @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    disp = guided_filter(gray, out_img - src_img, radius, eps)
    return src_img + disp


def transfer_pot(X, Y, method, n_fit, reg, rng):
    """POT baseline fitted on n_fit random pixels of each image, applied to all source pixels.

    X and Y are torch tensors, so POT works on their device (the exact solver itself always runs on the CPU).
    Returns the new colors and the seconds spent in fit and in transform.
    """
    ia, ib = (torch.from_numpy(rng.choice(len(Z), n_fit, replace=False)).to(Z.device) for Z in (X, Y))
    if method == "emd":
        model = ot.da.EMDTransport()
    else:
        model = ot.da.SinkhornTransport(reg_e=reg, method="sinkhorn", out_of_sample_map="ferradans")
    _, fit = timed(lambda: model.fit(Xs=X[ia], Xt=Y[ib]), X.device)
    Z, transform = timed(lambda: model.transform(Xs=X, batch_size=4096), X.device)
    return Z, fit, transform


def sliced_w2(A, B, theta, chunk=100):
    """Sliced W2 with fixed directions, by chunks: all of them at once need about 8 GiB for L = 1000, n = m = 2.7e5."""
    return float(st.sliced_wasserstein(A, B, theta=theta, chunk_size=chunk))


def exact_w2(A, B, idx_a, idx_b):
    a, b = A[idx_a].astype(np.float64), B[idx_b].astype(np.float64)
    M = ot.dist(a, b)
    return float(np.sqrt(ot.emd2(ot.unif(len(a)), ot.unif(len(b)), M, numItermax=10_000_000)))


def grad_error(src_img, out_img):
    """Mean |grad L(out) - grad L(src)| on the luminance (artifact / detail-loss proxy, x 255)."""
    w = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    ls, lo = src_img @ w, np.clip(out_img, 0, 1) @ w
    e = 0.0
    for ax in (0, 1):
        e += np.abs(np.diff(lo, axis=ax) - np.diff(ls, axis=ax)).mean()
    return 255.0 * e / 2


def feasibility_sweep(X, Y, Ls, device):
    """Time and peak GPU memory of one sliced_transport.sliced_plan call + barycentric map on all pixels."""
    rows = []
    for L in Ls:
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        try:
            def run():
                P = st.sliced_plan(X, Y, n_projections=L, rng=0)
                P.barycentric(Y)
                return P.i.numel()
            nnz, sec = timed(run, device)
            peak = torch.cuda.max_memory_allocated() / 2**30 if str(device).startswith("cuda") else float("nan")
            rows.append(dict(L=L, nnz=nnz, seconds=sec, peak_gib=peak, status="ok"))
        except (torch.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" not in str(e):
                raise
            rows.append(dict(L=L, nnz=L * X.shape[0], seconds=float("nan"), peak_gib=float("nan"), status="OOM"))
        print(f"  sliced_plan L={L}: {rows[-1]}")
        if rows[-1]["status"] == "OOM":
            break
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return rows


def save_grid(results, names, path):
    """The two images and the results of the first direction, three pictures per row."""
    images = next(iter(results.values()))
    titles = {"source": "image", "target": "colors to use"}
    cols = ["source", "target"] + names
    fig, axes = plt.subplots(-(-len(cols) // 3), 3, figsize=(12, 2.95 * -(-len(cols) // 3)))
    for ax, col in zip(axes.flat, cols):
        ax.imshow(np.clip(images[col], 0, 1))
        ax.set_title(titles.get(col, label(col)), fontsize=13)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_histograms(results, names, path, bins=48):
    """One row per color channel and one column per direction: the target (gray area), the source and some methods."""
    styles = {"source": dict(color="0.35", ls=":"), "A-map": dict(color="#0072B2"),
              "B-plan": dict(color="#D55E00", ls="--"), "Sinkhorn": dict(color="#009E73", ls="-.")}
    edges = np.linspace(0, 1, bins + 1)
    centers = 0.5 * (edges[1:] + edges[:-1])

    def density(image, channel):
        return np.histogram(np.clip(image[..., channel], 0, 1), bins=edges, density=True)[0]

    with plt.rc_context({"font.size": 13, "axes.titlesize": 14}):
        fig, axes = plt.subplots(3, len(results), figsize=(9, 9.4), sharex=True, squeeze=False)
        for column, (key, images) in zip(axes.T, results.items()):
            for ch, (ax, channel) in enumerate(zip(column, ("red", "green", "blue"))):
                ax.fill_between(centers, density(images["target"], ch), color="0.78", lw=0, label="target")
                for name in ["source", *names]:
                    ax.plot(centers, density(images[name], ch), lw=2.6, label=label(name), **styles[name])
                ax.set(title=f"{key.replace('->', 'to')}: {channel}", yticks=[], xlim=(0, 1))
                ax.set_ylim(bottom=0)
            column[-1].set_xlabel("channel value")
        for ax in axes[:, 0]:
            ax.set_ylabel("density")
        fig.tight_layout(rect=(0, 0.075, 1, 1))
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncols=3, frameon=False)
        fig.savefig(path, dpi=160)
        plt.close(fig)


def save_scatter(results, names, path, n_pts, seed):
    rows = list(results)
    cols = ["source", "target"] + names
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(1.45 * len(cols), 1.75 * len(rows)))
    rng = np.random.default_rng(seed)
    for r, key in enumerate(rows):
        for c, name in enumerate(cols):
            P = np.clip(results[key][name].reshape(-1, 3), 0, 1)
            P = P[rng.choice(len(P), min(n_pts, len(P)), replace=False)]
            ax = axes[r, c]
            ax.scatter(P[:, 0], P[:, 1], c=P, s=1.5, linewidths=0)
            ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.set_aspect("equal")
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(label(name).replace(" ", "\n", 1), fontsize=11)
            if c == 0:
                ax.set_ylabel(f"{key.replace('->', 'to')}\ngreen against red", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_direction(src_img, tgt_img, args, dev, rng_np, timings):
    """All methods for one transfer direction. Returns {name: (h, w, 3) image}."""
    h, w, _ = src_img.shape
    Xs, Xt = src_img.reshape(-1, 3), tgt_img.reshape(-1, 3)
    X, Y = torch.from_numpy(Xs).to(dev), torch.from_numpy(Xt).to(dev)
    out, sec = {}, {}

    Z, sec["A-map"] = timed(lambda: transfer_map(X, Y, args.iter_steps, args.map_samples, args.seed), dev)
    out["A-map"] = Z.cpu().numpy().reshape(h, w, 3)

    Z, sec["A-iter"] = timed(lambda: transfer_iterative(X, Y, args.iter_steps, args.seed), dev)
    out["A-iter"] = Z.cpu().numpy().reshape(h, w, 3)
    t0 = time.perf_counter()
    out["A-iter+GF"] = smooth_displacement(src_img, out["A-iter"], args.gf_radius, args.gf_eps)
    sec["A-iter+GF"] = sec["A-iter"] + time.perf_counter() - t0

    Z, sec["A-grad"] = timed(lambda: transfer_gradient(X, Y, args.grad_steps, args.grad_projections,
                                                       args.grad_lr, args.seed), dev)
    out["A-grad"] = Z.cpu().numpy().reshape(h, w, 3)

    Z, sec["B-plan"] = timed(lambda: transfer_plan(X, Y, args.plan_projections, args.plan_chunk, args.seed), dev)
    out["B-plan"] = Z.cpu().numpy().reshape(h, w, 3)

    for name, method in (("EMD", "emd"), ("Sinkhorn", "sinkhorn")):
        Z, fit, transform = transfer_pot(X, Y, method, args.emd_samples, args.sinkhorn_reg, rng_np)
        out[name], sec[name] = Z.cpu().numpy().reshape(h, w, 3), fit + transform
    timings.append(sec)
    return out


def device_timing(src_img, tgt_img, args, device):
    """Median wall time of every method on one device (one direction), with the images already on it."""
    X, Y = (torch.from_numpy(z.reshape(-1, 3)).to(device) for z in (src_img, tgt_img))
    methods = {
        "A-map": lambda: transfer_map(X, Y, args.iter_steps, args.map_samples, args.seed),
        "A-iter": lambda: transfer_iterative(X, Y, args.iter_steps, args.seed),
        "A-grad": lambda: transfer_gradient(X, Y, args.grad_steps, args.grad_projections, args.grad_lr, args.seed),
        "B-plan": lambda: transfer_plan(X, Y, args.plan_projections, args.plan_chunk, args.seed)}
    res = {name: float(np.median([timed(fn, device)[1] for _ in range(args.timing_repeats)]))
           for name, fn in methods.items()}
    for name, method in (("EMD", "emd"), ("Sinkhorn", "sinkhorn")):
        runs = [transfer_pot(X, Y, method, args.emd_samples, args.sinkhorn_reg, np.random.default_rng(args.seed))[1:]
                for _ in range(args.timing_repeats)]
        fit, transform = np.median(runs, axis=0)
        res[name], res[f"{name}: fit only"] = float(fit + transform), float(fit)
    return res


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    rng_np = np.random.default_rng(args.seed)
    os.makedirs(args.outdir, exist_ok=True)
    dev = torch.device(args.device)
    tag = "_quick" if args.quick else ""
    print(f"config: {json.dumps(vars(args))}")
    t_main = time.perf_counter()

    imgs = {n.split(".")[0]: load_image(n, args.downsample) for n in IMAGES}
    (a_name, a_img), (b_name, b_img) = imgs.items()
    print(f"images: {a_name} {a_img.shape}, {b_name} {b_img.shape} -> {a_img.shape[0] * a_img.shape[1]} pixels")

    transfer_pot(*torch.rand(2, 2000, 3, device=dev), "emd", 500, args.sinkhorn_reg, np.random.default_rng(0))
    w = torch.rand(2000, 3, device=dev)
    transfer_map(w, w, 2, 500, 0), transfer_iterative(w, w, 2, 0), transfer_gradient(w, w, 2, 4, 1.0, 0), transfer_plan(w, w, 4, 2, 0)
    sync(dev)

    directions = {f"{a_name} -> {b_name}": (a_img, b_img), f"{b_name} -> {a_name}": (b_img, a_img)}
    names = ["A-map", "A-iter", "A-iter+GF", "A-grad", "B-plan", "EMD", "Sinkhorn"]
    results, timings, rows = {}, [], []
    theta_metric = st.SphereIID().sample(args.metric_projections, 3, rng=args.seed + 1,
                                          like=torch.zeros(1, 3, device=dev))
    for key, (src, tgt) in directions.items():
        print(f"[{key}]  (elapsed {time.perf_counter() - t_main:.1f}s)")
        out = run_direction(src, tgt, args, dev, rng_np, timings)
        results[key] = {"source": src, "target": tgt, **out}
        T = tgt.reshape(-1, 3)
        Tt = torch.from_numpy(T).to(dev)
        n = T.shape[0]
        ia = np.random.default_rng(args.seed + 2).choice(n, args.metric_samples, replace=False)
        ib = np.random.default_rng(args.seed + 3).choice(n, args.metric_samples, replace=False)
        for name in ["source"] + names:
            O = np.clip(results[key][name], 0, 1).reshape(-1, 3)
            row = dict(direction=key, method=name,
                       sw2=sliced_w2(torch.from_numpy(O).to(dev), Tt, theta_metric),
                       w2=exact_w2(O, T, ia, ib),
                       grad_err=grad_error(src, results[key][name]) if name != "source" else 0.0,
                       seconds=timings[-1].get(name, 0.0))
            rows.append(row)
            print(f"  {name:10s} SW2={row['sw2']:.4f}  W2={row['w2']:.4f}  grad_err={row['grad_err']:.2f}"
                  f"  time={row['seconds']:.2f}s")

    T = b_img.reshape(-1, 3)
    i0 = np.random.default_rng(args.seed + 4).permutation(len(T))
    floor = exact_w2(T, T, i0[:args.metric_samples], i0[args.metric_samples:2 * args.metric_samples])

    gpu, cpu = {}, {}
    if not args.no_cpu_timing and dev.type == "cuda":
        print(f"timing on GPU and CPU (first direction) ...  (elapsed {time.perf_counter() - t_main:.1f}s)")
        gpu, cpu = (device_timing(a_img, b_img, args, d) for d in (dev, "cpu"))
        print(f"  GPU {gpu}\n  CPU {cpu}")

    feas = []
    if not args.no_feasibility and dev.type == "cuda":
        print(f"sliced_plan feasibility, all pixels, one call ...  (elapsed {time.perf_counter() - t_main:.1f}s)")
        X = torch.from_numpy(a_img.reshape(-1, 3)).to(dev)
        Y = torch.from_numpy(b_img.reshape(-1, 3)).to(dev)
        feas = feasibility_sweep(X, Y, [10, 50, 100, 200, 400], dev)
        feas_ne = feasibility_sweep(X, Y[: (3 * Y.shape[0]) // 4], [100, 200], dev)
        for r in feas_ne:
            r["L"] = f"{r['L']} (m=0.75n)"
        feas += feas_ne
        del X, Y

    save_grid(results, names, os.path.join(args.outdir, f"grid{tag}.png"))
    save_histograms(results, HISTOGRAM_METHODS, os.path.join(args.outdir, f"histograms{tag}.png"))
    save_scatter(results, names, os.path.join(args.outdir, f"scatter_rg{tag}.png"), 4000, args.seed)
    for key in results:
        stem = key.replace(" -> ", "_to_")
        for name in names:
            Image.fromarray((np.clip(results[key][name], 0, 1) * 255).round().astype(np.uint8)).save(
                os.path.join(args.outdir, f"{stem}_{name.replace('+', '_')}{tag}.jpg"), quality=92)

    with open(os.path.join(args.outdir, f"results{tag}.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    md = [f"# Color transfer results{' (quick)' if args.quick else ''}", "",
          f"pixels per image: {a_img.shape[0] * a_img.shape[1]}, device: {dev}, seed: {args.seed}", "",
          f"Colors in [0, 1]. SW2: sliced_transport.sliced_wasserstein, {args.metric_projections} fixed directions, all pixels. "
          f"W2: POT emd2 on {args.metric_samples} random pixels per image "
          f"(sampling floor, target vs itself: {floor:.4f}). grad_err: mean |grad luminance| change x255.", "",
          "| direction | method | SW2 | W2 | grad_err | time (s) |", "|---|---|---|---|---|---|"]
    md += [f"| {r['direction']} | {label(r['method'])} | {r['sw2']:.4f} | {r['w2']:.4f} | {r['grad_err']:.2f} | "
           f"{r['seconds']:.2f} |" for r in rows]
    if cpu:
        md += ["", f"## All methods on GPU ({dev}) and on CPU ({torch.get_num_threads()} threads), direction "
               f"{list(directions)[0]}, median of {args.timing_repeats} runs", "",
               "| method | GPU (s) | CPU (s) | speedup |", "|---|---|---|---|"]
        md += [f"| {label(k)} | {gpu[k]:.2f} | {v:.2f} | {v / gpu[k]:.1f}x |" for k, v in cpu.items()]
    if feas:
        md += ["", "## sliced_transport.sliced_plan feasibility (one call, all pixels, incl. barycentric map)", "",
               "| L | COO entries | time (s) | peak GPU mem (GiB) | status |", "|---|---|---|---|---|"]
        md += [f"| {r['L']} | {r['nnz']:,} | {r['seconds']:.2f} | {r['peak_gib']:.2f} | {r['status']} |"
               for r in feas]
    md += ["", "config:", "", "```", json.dumps({k: v for k, v in vars(args).items() if k != "outdir"}, indent=1), "```", ""]
    with open(os.path.join(args.outdir, f"results{tag}.md"), "w") as f:
        f.write("\n".join(md))
    print(f"wrote outputs to {args.outdir}")
    return rows


if __name__ == "__main__":
    t_start = time.perf_counter()
    main()
    print(f"total {time.perf_counter() - t_start:.1f}s")
