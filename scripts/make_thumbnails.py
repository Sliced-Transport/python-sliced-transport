# SPDX-License-Identifier: MIT
"""Crop the thumbnails of the website's examples gallery from the figures in ``examples/*/outputs``.

Writes docs/_static/gallery/<example>.png (needs Pillow):

    python scripts/make_thumbnails.py circular_times     # one or more examples, after changing their figures
    python scripts/make_thumbnails.py                    # all of them
"""

import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CROPS = {
    "basic_distance": ("distance", (0.0, 0.0, 0.51, 1.0)),
    "basic_plan": ("plan", (0.0, 0.0, 0.5, 1.0)),
    "basic_loss": ("loss", (0.255, 0.0, 0.51, 1.0)),
    "basic_line": ("line", (0.5, 0.0, 1.0, 1.0)),
    "basic_pieces": ("pieces", (0.33, 0.0, 1.0, 1.0)),
    "basic_many_clouds": ("clouds", (0.0, 0.0, 0.485, 1.0)),
    "gradient_flow": ("bunny_armadillo", (0.0, 0.05, 1.0, 1.0)),
    "barycenters_interpolation": ("shape_barycenters", (0.02, 0.05, 1.0, 1.0)),
    "color_transfer": ("minimal", (0.672, 0.07, 0.99, 0.93)),
    "two_sample_test": ("minimal", (0.665, 0.0, 1.0, 1.0)),
    "abc": ("minimal", (0.5, 0.0, 1.0, 0.89)),
    "spherical_density_fitting": ("sphere_3d", (0.0, 0.1, 0.2, 1.0)),
    "sw_generative": ("samples", (0.5, 0.1, 1.0, 0.92)),
    "distribution_classification": ("objects", (0.29, 0.0, 0.71, 0.48)),
    "domain_adaptation_2d": ("domains_40", (0.6, 0.135, 1.0, 0.87)),
    "image_convolution": ("convolution_slices", (0.0, 0.08, 0.545, 0.85)),
    "points_with_normals": ("sphere_to_bunny", (0.765, 0.0, 1.0, 0.48)),
    "cloud_summaries": ("summaries", (0.0, 0.0, 0.335, 1.0)),
    "dpp_distributions": ("dpp_samples", (0.36, 0.0, 0.70, 0.90)),
    "dataset_distance": ("dataset_distance", (0.0, 0.0, 0.342, 1.0)),
    "streaming": ("streaming", (0.497, 0.0, 1.0, 1.0)),
    "orlicz_tails": ("orlicz_tails", (0.44, 0.0, 1.0, 1.0)),
    "circular_times": ("circular_times", (0.0, 0.0, 0.335, 1.0)),
    "manifold_data": ("manifold_data", (0.03, 0.1, 0.4, 0.93)),
    "gaussian_mixtures": ("mixture_transport", (0.0, 0.0, 0.51, 0.31)),
    "matching_2d": ("matching", (0.8, 0.14, 1.0, 1.0)),
    "partial_matching": ("partial_matching", (0.751, 0.0, 1.0, 1.0)),
    "learned_slicer": ("learned_slicer", (0.505, 0.13, 0.745, 0.835)),
    "amortized_ot": ("amortized", (0.27, 0.545, 0.42, 0.93)),
    "gromov_spaces": ("matching", (0.05, 0.05, 0.6, 0.75)),
    "optimized_slicing": ("lower_bounds", (0.0, 0.0, 0.43, 1.0)),
    "batch_effect": ("batch_effect", (0.36, 0.03, 0.67, 1.0)),
    "changed_directions": ("changed_directions", (0.0, 0.0, 0.6, 0.345)),
    "uniform_embeddings": ("uniform_embeddings", (0.0, 0.5, 0.395, 0.9)),
    "robust_quantiles": ("robust_quantiles", (0.0, 0.0, 0.395, 1.0)),
    "tabular_drift": ("tabular_drift", (0.0, 0.0, 0.538, 1.0)),
    "projection_accuracy": ("projection_accuracy", (0.5, 0.0, 1.0, 0.81)),
}


def main():
    out = ROOT / "docs" / "_static" / "gallery"
    out.mkdir(parents=True, exist_ok=True)
    for example in sys.argv[1:] or CROPS:
        figure, (x0, y0, x1, y1) = CROPS[example]
        image = Image.open(ROOT / "examples" / example / "outputs" / f"{figure}.png").convert("RGB")
        w, h = image.size
        image = image.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))
        image.thumbnail((480, 360))
        image.save(out / f"{example}.png", optimize=True)


if __name__ == "__main__":
    main()
