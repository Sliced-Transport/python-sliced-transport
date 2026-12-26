# SPDX-License-Identifier: MIT
"""Write the animations of the documentation. Every number and position in them is computed by PST.

- ``direction``: a turning direction, the matching on the line and the sliced distance (docs/_static);
- ``loss``: points that move to a ring by gradient descent (examples/basic_loss);
- ``shapes``: a heart that becomes a star by sliced barycenters (examples/barycenters_interpolation);
- ``bunny``: the bunny that becomes the Armadillo (examples/gradient_flow; needs mitsuba, about 6 minutes on a GPU).

Usage: python scripts/make_animations.py [NAME ...] [--out FOLDER]       (all the names by default)
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
sys.path[:0] = [str(ROOT / "src"), str(EXAMPLES / "barycenters_interpolation"), str(EXAMPLES / "gradient_flow")]

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image, ImageDraw, ImageFont

import sliced_transport as st

BLUE, ORANGE, GREEN, INK = "#0072B2", "#D55E00", "#009E73", "#2f4358"


def picture(fig):
    """The figure as an image."""
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])


def write_gif(frames, path, milliseconds, colors=64):
    """Save the images as an endless GIF, with one set of colors for all of them."""
    some = [frames[k] for k in np.linspace(0, len(frames) - 1, 9).astype(int)]
    palette = Image.fromarray(np.concatenate([np.asarray(f) for f in some])).quantize(colors, Image.Quantize.MEDIANCUT)
    small = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    values = np.array(palette.getpalette()).reshape(-1, 3)
    values[small[0].getpixel((0, 0))] = 255
    for f in small:
        f.putpalette(values.ravel().tolist())
    small[0].save(path, save_all=True, append_images=small[1:], duration=milliseconds, loop=0, optimize=True)
    print(f"{path}: {len(frames)} frames, {Path(path).stat().st_size / 1e6:.2f} MB")


def turning_direction(n=14, n_angles=90, seed=3):
    """Two clouds, their projections on a direction that turns by 180 degrees, and the distance on each line."""
    rng = np.random.default_rng(seed)
    angle, radius = 2 * np.pi * rng.random((2, n)), np.sqrt(rng.random((2, n)))
    X, Y = np.stack([radius * np.cos(angle), radius * np.sin(angle)], -1)
    X, Y = X * [0.6, 1.5] + [-1.2, 0.2], Y * [1.0, 0.6] + [1.1, -0.4]
    angles = np.linspace(0, np.pi, n_angles, endpoint=False)
    theta = np.c_[np.cos(angles), np.sin(angles)]
    U, V = X @ theta.T, Y @ theta.T
    cost = st.solve_line(U.T, V.T).cost
    sw2 = np.cumsum(cost) / np.arange(1, n_angles + 1)
    degrees = np.degrees(angles)

    frames = []
    fig, (plane, line, curve) = plt.subplots(1, 3, figsize=(10.4, 3.5), dpi=90, width_ratios=[1, 1.1, 1.1])
    fig.subplots_adjust(0.01, 0.15, 0.985, 0.88, 0.16)
    for k in range(n_angles):
        for ax in (plane, line, curve):
            ax.clear()
        u, v, t = U[:, k], V[:, k], theta[k]
        plane.plot(*np.outer([-2.6, 2.6], t).T, color=GREEN, lw=2.5, zorder=1)
        for P, s, color in ((X, u, BLUE), (Y, v, ORANGE)):
            foot = np.outer(s, t)
            plane.plot(*np.stack([P, foot], 1).transpose(2, 1, 0), color=color, lw=0.8, alpha=0.45, zorder=2)
            plane.scatter(*P.T, s=34, color=color, zorder=4)
            plane.scatter(*foot.T, s=13, color=color, zorder=3)
        plane.set(xlim=(-2.6, 2.6), ylim=(-2.1, 2.1), aspect="equal", xticks=[], yticks=[])
        plane.set_title("1. project on a direction", color=INK, fontsize=12)

        i, j = np.argsort(u), np.argsort(v)
        line.plot([u[i], v[j]], [1, 0], color="0.45", lw=1.3, zorder=1)
        line.scatter(u, np.ones(n), s=34, color=BLUE, zorder=2)
        line.scatter(v, np.zeros(n), s=34, color=ORANGE, zorder=2)
        line.set(xlim=(-3, 3), ylim=(-0.25, 1.25), yticks=[], xlabel="position on the line")
        line.set_title("2. match the points in order", color=INK, fontsize=12)

        curve.plot(degrees[:k + 1], cost[:k + 1], color=GREEN, lw=2.5)
        curve.scatter(degrees[k], cost[k], s=45, color=GREEN, zorder=3)
        curve.plot(degrees[:k + 1], sw2[:k + 1], color=INK, lw=2, ls="--")
        curve.text(178, 1.27 * cost.max(), f"this direction: {cost[k]:.2f}", color=GREEN, fontsize=11, ha="right")
        curve.text(178, 1.14 * cost.max(), f"average so far: {sw2[k]:.2f}", color=INK, fontsize=11, ha="right")
        curve.set(xlim=(0, 182), ylim=(0, 1.38 * cost.max()), xticks=range(0, 181, 45), xlabel="direction (degrees)")
        curve.set_title("3. average the squared distances", color=INK, fontsize=12)
        for ax in (line, curve):
            ax.spines[["top", "right"]].set_visible(False)
        line.spines["left"].set_visible(False)
        frames.append(picture(fig))
    plt.close(fig)
    return frames + [frames[-1]] * 12


def training_loss(n=300, n_steps=160):
    """Points moved to a ring by Adam on the squared sliced distance."""
    generator = torch.Generator().manual_seed(0)
    angle = 2 * torch.pi * torch.rand(n, generator=generator)
    target = torch.stack([torch.cos(angle), torch.sin(angle)], 1)
    x = (0.3 * torch.randn(n, 2, generator=generator)).requires_grad_()
    optimizer = torch.optim.Adam([x], lr=0.02)
    losses, frames = [], []
    fig, (plane, curve) = plt.subplots(1, 2, figsize=(7.6, 3.6), dpi=90, width_ratios=[1, 1.2])
    fig.subplots_adjust(0.01, 0.15, 0.98, 0.9, 0.22)
    for step in range(n_steps + 1):
        optimizer.zero_grad()
        loss = st.sliced_cost(x, target, n_projections=50, rng=generator)
        loss.backward()
        losses.append(float(loss.detach()))
        if step % 2 == 0:
            plane.clear()
            curve.clear()
            plane.scatter(*target.T, s=12, color=ORANGE)
            plane.scatter(*x.detach().T, s=12, color=BLUE)
            plane.set(aspect="equal", xticks=[], yticks=[], xlim=(-1.3, 1.3), ylim=(-1.3, 1.3))
            plane.set_title(f"step {step}", color=INK, fontsize=12)
            curve.semilogy(losses, color=GREEN, lw=2.5)
            curve.set(xlim=(0, n_steps), ylim=(3e-6, 1), xlabel="step")
            curve.set_title("loss: squared sliced distance", color=INK, fontsize=12)
            curve.spines[["top", "right"]].set_visible(False)
            frames.append(picture(fig))
        optimizer.step()
    plt.close(fig)
    return frames + [frames[-1]] * 15


def heart_to_star(n=1500, n_frames=25):
    """Sliced barycenters of a heart and a star, with weights that move from one to the other and back."""
    import barycenters as example

    device = "cuda" if torch.cuda.is_available() else "cpu"
    heart, star = (torch.tensor(example.make_shape(name, n, 0), device=device) for name in ("heart", "star"))
    weights = np.linspace(0, 1, n_frames)
    clouds = [heart, *(example.sw_barycenter([heart, star], [1 - t, t], steps=200) for t in weights[1:-1]), star]
    frames = []
    fig = plt.figure(figsize=(3.8, 4.0), dpi=90)
    for t, P in zip(weights, clouds, strict=True):
        fig.clear()
        ax = fig.add_axes((0.02, 0.02, 0.96, 0.88))
        color = (1 - t) * np.array(matplotlib.colors.to_rgb(BLUE)) + t * np.array(matplotlib.colors.to_rgb(ORANGE))
        ax.scatter(*P.cpu().T, s=5, color=color)
        ax.set(aspect="equal", xticks=[], yticks=[], xlim=(-1.15, 1.15), ylim=(-1.15, 1.15))
        ax.set_title(f"{100 * (1 - t):.0f}% heart, {100 * t:.0f}% star", color=INK, fontsize=12)
        frames.append(picture(fig))
    plt.close(fig)
    rest = 8
    return frames[:1] * rest + frames + frames[-1:] * rest + frames[-2:0:-1]


def bunny_to_armadillo(n=10_000, n_frames=52, size=400):
    """The gradient flow of examples/gradient_flow/bunny_armadillo.py, with many more moments."""
    import bunny_armadillo as example

    rng = np.random.default_rng(0)
    X = example.upright(example.sample_surface(*example.load_mesh("bunny"), n, rng))
    Y = example.upright(example.sample_surface(*example.load_mesh("armadillo"), 2 * n, rng), turn=-1.0)[:n]
    steps = [0, *sorted({int(round(s)) for s in np.geomspace(1, 4000, n_frames)})]
    clouds = example.flow(X, Y, steps[-1], set(steps), device="cuda" if torch.cuda.is_available() else "cpu")
    along = X @ np.array([1.0, 0.3, 0.6])
    colors = plt.get_cmap("viridis")(np.argsort(np.argsort(along)) / (n - 1))[:, :3] ** 2.2
    return label([Image.fromarray(example.render3d.render(clouds[k], colors, size, 128)) for k in steps], steps)


def label(frames, steps):
    """Write the step on each image and let the first and the last one rest."""
    font = ImageFont.truetype(matplotlib.font_manager.findfont("DejaVu Sans"), 15)
    for image, step in zip(frames, steps, strict=True):
        ImageDraw.Draw(image).text((12, 10), f"step {step:,}", fill=INK, font=font)
    return frames[:1] * 8 + frames + frames[-1:] * 15


ANIMATIONS = {"direction": (turning_direction, ROOT / "docs" / "_static" / "sliced_wasserstein.gif", 80, 64),
              "loss": (training_loss, EXAMPLES / "basic_loss" / "outputs" / "loss.gif", 80, 64),
              "shapes": (heart_to_star, EXAMPLES / "barycenters_interpolation" / "outputs" / "heart_star.gif", 90, 96),
              "bunny": (bunny_to_armadillo, EXAMPLES / "gradient_flow" / "outputs" / "bunny_armadillo.gif", 110, 128)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("names", nargs="*", metavar="NAME", help=", ".join(ANIMATIONS))
    parser.add_argument("--out", type=Path, help="write to this folder instead")
    args = parser.parse_args(argv)
    for name in args.names or ANIMATIONS:
        make, path, milliseconds, colors = ANIMATIONS[name]
        write_gif(make(), args.out / path.name if args.out else path, milliseconds, colors)


if __name__ == "__main__":
    main()
