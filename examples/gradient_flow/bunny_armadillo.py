# SPDX-License-Identifier: MIT
"""Turn the Stanford bunny into the Armadillo with a sliced Wasserstein gradient flow.

Points are sampled on the bunny and moved by gradient descent on SW_2^2 to points sampled on the Armadillo:

    X <- X - lr * (n / 2) * grad_X SW_2^2(X, Y)

The frames are rendered with Mitsuba (``examples/render3d.py``). Each point keeps the color of its place on the bunny.

The meshes come from the Stanford 3D Scanning Repository. They are downloaded at the first run and are not part of
PST: they are free for research, with credit to the Stanford Computer Graphics Laboratory, and not for commercial use.

Usage: python bunny_armadillo.py [--quick] [--meshes FOLDER]      (needs torch, pot, plyfile, mitsuba)
"""

import argparse
import gzip
import hashlib
import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.append(str(HERE.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ot
import render3d
import torch

import sliced_transport as st

SITE = "https://graphics.stanford.edu/pub/3Dscanrep/"
SHA256 = {"bunny": "b1acc63bece78444aa2e15bdcc72371a201279b98c6f5d4b74c993d02f0566fe",
          "armadillo": "483563fca686b66168e1e45339c50e71a5dc8a526a04a545a16b9237d5eaa023"}
CACHE = Path.home() / ".cache" / "sliced_transport_examples"


def load_mesh(name, folder=CACHE):
    """Vertices and triangles of "bunny" or "armadillo", downloaded once into ``folder``."""
    from plyfile import PlyData

    path = Path(folder) / f"{name}.ply"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = SITE + {"bunny": "bunny.tar.gz", "armadillo": "armadillo/Armadillo.ply.gz"}[name]
        print("downloading", url)
        with urllib.request.urlopen(url, timeout=60) as reply:
            data = reply.read()
        if name == "bunny":
            with tarfile.open(fileobj=io.BytesIO(data)) as tar:
                data = tar.extractfile("bunny/reconstruction/bun_zipper.ply").read()
        else:
            data = gzip.decompress(data)
        if hashlib.sha256(data).hexdigest() != SHA256[name]:
            raise OSError(f"{url} is not the file this script was written for")
        path.write_bytes(data)
    ply = PlyData.read(str(path))
    V = np.stack([ply["vertex"][k] for k in "xyz"], 1).astype(np.float64)
    return V, np.stack(ply["face"].data["vertex_indices"]).astype(np.int64)


def sample_surface(V, F, n, rng):
    """n points, uniform on the surface of the mesh."""
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = np.linalg.norm(np.cross(B - A, C - A), axis=1)
    k = rng.choice(len(F), n, p=area / area.sum())
    s, t = np.sqrt(rng.random((n, 1))), rng.random((n, 1))
    return (1 - s) * A[k] + s * (1 - t) * B[k] + s * t * C[k]


def upright(P, turn=1.0):
    """Stand the shape on z = 0, centered, with largest side 1.5; ``turn=-1`` shows its other side."""
    P = np.stack([turn * P[:, 0], -turn * P[:, 2], P[:, 1]], 1)
    low, high = P.min(0), P.max(0)
    P = (P - (low + high) / 2) * (1.5 / (high - low).max())
    return P - [0, 0, P[:, 2].min()]


def flow(X, Y, steps, keep, lr=1.0, n_projections=100, seed=0, device="cpu"):
    """Clouds of the flow at the iterations ``keep``."""
    x = torch.tensor(X, dtype=torch.float32, device=device, requires_grad=True)
    y = torch.tensor(Y, dtype=torch.float32, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    frames = {0: X.astype(np.float32)}
    for k in range(1, steps + 1):
        (g,) = torch.autograd.grad(st.sliced_cost(x, y, n_projections=n_projections, rng=gen), x)
        with torch.no_grad():
            x -= lr * len(X) / 2 * g
        if k in keep:
            frames[k] = x.detach().cpu().numpy().copy()
    return frames


def w2(X, Y, m=2000):
    """Exact W_2 between the first m points of each cloud."""
    X, Y = X[:m].astype(np.float64), Y[:m].astype(np.float64)
    return float(np.sqrt(ot.emd2([], [], ot.dist(X, Y), numItermax=10**7)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="fewer points and small images")
    parser.add_argument("--meshes", default=CACHE, help="folder of bunny.ply and armadillo.ply")
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    out = Path(args.out) if args.out else HERE / "outputs" / ("quick" if args.quick else "")
    out.mkdir(parents=True, exist_ok=True)
    n, size, spp = (1500, 160, 32) if args.quick else (args.n, 640, 256)

    rng = np.random.default_rng(0)
    X = upright(sample_surface(*load_mesh("bunny", args.meshes), n, rng))
    target = upright(sample_surface(*load_mesh("armadillo", args.meshes), 2 * n, rng), turn=-1.0)
    Y, fresh = target[:n], target[n:]
    steps = [0, 3, 10, 35, 100, 250, 1000, 4000]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    frames = flow(X, Y, max(steps), set(steps), device=device)

    along = X @ np.array([1.0, 0.3, 0.6])
    colors = plt.get_cmap("viridis")(np.argsort(np.argsort(along)) / (n - 1))[:, :3] ** 2.2
    result = {"W2": {k: w2(frames[k], Y) for k in steps}, "W2 between two samples of the target": w2(fresh, Y)}
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.4))
    for ax, k in zip(axes.flat, steps, strict=True):
        ax.imshow(render3d.render(frames[k], colors, size, spp))
        ax.set_title(f"step {k:,}", fontsize=11)
        ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 0.95, 0.01, 0.08)
    fig.savefig(out / "bunny_armadillo.png", dpi=140)
    plt.close(fig)
    (out / "bunny_armadillo.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main()
