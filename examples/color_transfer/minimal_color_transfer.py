# SPDX-License-Identifier: MIT
"""Color transfer in a few lines: give a photograph the colors of another one.

An image is a cloud of pixels in the RGB cube. We use iterative distribution transfer (IDT; Pitie, Kokaram and Dahyot,
2007): each step picks three random orthogonal axes and matches the two clouds along each axis, which only needs sorting.
``st.SliceMatchingMap`` stores the steps, so we fit the map on some of the pixels and apply it to all of them. A guided
filter (He, Sun and Tang, 2010) then smooths the change of the colors, which keeps the sky clean.

Usage: python minimal_color_transfer.py [--quick]
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

import sliced_transport as st


def transfer_colors(source, target, steps, n_fit, rng):
    """Image with the content of ``source`` and the colors of ``target``."""
    X, Y = source.reshape(-1, 3), target.reshape(-1, 3)
    some_X, some_Y = (rng.choice(Z, min(n_fit, len(Z)), replace=False) for Z in (X, Y))
    idt = st.SliceMatchingMap(n_steps=steps, rng=rng).fit(some_X, some_Y)
    return idt.transform(X).reshape(source.shape)


def smooth(source, result, radius=16, eps=1e-3):
    """Smooth the change ``result - source``, except across the edges of ``source`` (guided filter)."""
    def mean(z):
        return uniform_filter(z, size=(2 * radius + 1, 2 * radius + 1, 1))

    gray, change = source @ np.array([[0.299], [0.587], [0.114]]), result - source
    slope = (mean(gray * change) - mean(gray) * mean(change)) / (mean(gray**2) - mean(gray) ** 2 + eps)
    offset = mean(change) - slope * mean(gray)
    return np.clip(source + mean(slope) * gray + mean(offset), 0, 1)


def main(quick=False, out=HERE / "outputs"):
    """Transfer in one direction, with the distance between the colors before and after."""
    step = 8 if quick else 1
    source, target = (np.asarray(Image.open(HERE / "images" / name))[::step, ::step] / 255.0
                      for name in ("mountain.jpg", "sunset.jpg"))
    moved = transfer_colors(source, target, steps=10, n_fit=50_000, rng=np.random.default_rng(0))
    result = smooth(source, moved, radius=16 // step)

    theta = st.SphereIID().sample(100, 3, rng=1, like=source)
    before, after, smoothed = (float(st.sliced_wasserstein(image.reshape(-1, 3), target.reshape(-1, 3), theta=theta))
                               for image in (source, moved, result))
    print(f"distance between the colors: before {before:.4f}, after {after:.4f}, smoothed {smoothed:.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.4))
    for ax, image, name in zip(axes, (source, target, result), ("image", "colors to use", "result")):
        ax.imshow(image)
        ax.set_title(name, fontsize=13)
        ax.axis("off")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "minimal.png", dpi=110)
    plt.close(fig)
    return before, after


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="small smoke test, written to outputs/quick")
    args = parser.parse_args()
    main(args.quick, HERE / "outputs" / ("quick" if args.quick else ""))
