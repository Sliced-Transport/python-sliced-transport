# SPDX-License-Identifier: MIT
"""A generator of digits trained with one loss: the sliced Wasserstein distance between generated and real images.

There is no second network (no discriminator, no encoder).

Usage: python sw_generative.py [--quick]
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import load_digits

import sliced_transport as st

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NOISE_DIM = 16


def make_generator():
    """Small network from noise to images of 8 x 8 pixels in [0, 1]."""
    return torch.nn.Sequential(torch.nn.Linear(NOISE_DIM, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256),
                               torch.nn.ReLU(), torch.nn.Linear(256, 64), torch.nn.Sigmoid()).to(DEVICE)


def train(generator, images, snapshots, batch=256):
    """Train until the last snapshot. Return the loss of each step and the images made from a fixed noise."""
    optimizer = torch.optim.Adam(generator.parameters(), lr=1e-3)
    noise = torch.randn(40, NOISE_DIM, device=DEVICE)
    losses, pictures = [], {}
    for step in range(max(snapshots) + 1):
        if step in snapshots:
            with torch.no_grad():
                pictures[step] = generator(noise).cpu().numpy()
        real = images[torch.randint(len(images), (batch,), device=DEVICE)]
        fake = generator(torch.randn(batch, NOISE_DIM, device=DEVICE))
        loss = st.sliced_cost(fake, real, n_projections=256)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    return torch.stack(losses).cpu().numpy(), pictures


def loss_of_real_batches(images, batch=256, repeats=200):
    """Mean loss between two batches of real images: about the smallest value that the training can reach."""
    draws = [images[torch.randint(len(images), (2, batch), device=DEVICE)] for _ in range(repeats)]
    return float(np.mean([st.sliced_cost(a, b, n_projections=256).item() for a, b in draws]))


def show(ax, images, rows, title):
    """Mosaic of 8 x 8 images, with a border around each."""
    tiles = np.pad(images.reshape(rows, -1, 8, 8), ((0, 0), (0, 0), (1, 1), (1, 1)))
    ax.imshow(tiles.transpose(0, 2, 1, 3).reshape(10 * rows, -1), cmap="Blues", vmin=0, vmax=1)
    ax.set_title(title, fontsize=12)
    ax.axis("off")


def plot_samples(real, fake, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 2.9), layout="constrained")
    show(axes[0], real, 4, "real digits")
    show(axes[1], fake, 4, "generated digits")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_training(losses, pictures, path):
    """The same noise at several steps, and the loss."""
    fig, axes = plt.subplot_mosaic([[f"{s}" for s in pictures], ["loss"] * len(pictures)], figsize=(2.3 * len(pictures), 4.6),
                                   height_ratios=(1.0, 1.0), layout="constrained")
    for step, images in pictures.items():
        show(axes[f"{step}"], images[:16], 4, f"step {step}")
    axes["loss"].loglog(np.arange(len(losses)) + 1, losses, color="#0072B2", lw=0.9)
    axes["loss"].set(xlabel="training step", ylabel=r"loss, $\mathrm{SW}_2^2$")
    axes["loss"].spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(quick=False, out=HERE / "outputs"):
    torch.manual_seed(0)
    images = torch.as_tensor(load_digits().data / 16.0, dtype=torch.float32, device=DEVICE)
    snapshots = (0, 20, 50, 100) if quick else (0, 100, 300, 1000, 3000)
    losses, pictures = train(make_generator(), images, snapshots)
    results = {"first loss": float(losses[0]), "mean of the last 50 losses": float(losses[-50:].mean()),
               "loss between two batches of real digits": loss_of_real_batches(images)}
    print(json.dumps(results, indent=1))
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    plot_samples(images[:40].cpu().numpy(), pictures[max(snapshots)], out / "samples.png")
    plot_training(losses, pictures, out / "training.png")
    return losses, pictures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="small smoke test, written to outputs/quick")
    args = parser.parse_args()
    main(args.quick, HERE / "outputs" / ("quick" if args.quick else ""))
