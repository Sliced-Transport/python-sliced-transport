# SPDX-License-Identifier: MIT
"""Build the examples gallery of the website from ``examples/``.

Each example folder becomes one page: its README, the figures committed in ``outputs/`` and the script.
The pages are written to ``docs/examples/`` before Sphinx reads the sources, and are not committed.
To add an example, create its folder and add it to ``GALLERY`` below, to the table of ``examples/README.md``
and to ``scripts/make_thumbnails.py``.
"""

import re
import shutil
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]
EXAMPLES = DOCS.parent / "examples"
REPO = "https://github.com/sliced-transport/python-sliced-transport/blob/main/examples"

GALLERY = {
    "Basic usage": ("Short scripts for the first steps: a few lines of code and one figure each.", [
        ("basic_distance", "A first distance"),
        ("basic_plan", "A first transport plan"),
        ("basic_loss", "A distance as a training loss"),
        ("basic_line", "1D optimal transport"),
        ("basic_pieces", "Change one piece of a distance"),
        ("basic_many_clouds", "Compare several clouds"),
    ]),
    "Move and average shapes": ("Use a sliced distance as a loss to move, average or deform shapes.", [
        ("gradient_flow", "Gradient flows of 3D point clouds"),
        ("barycenters_interpolation", "Barycenters and interpolation"),
        ("points_with_normals", "Point clouds with normals"),
    ]),
    "Train and fit models": ("Use a sliced distance as the loss of a generative model or a simulator.", [
        ("sw_generative", "Generative models of digits"),
        ("image_convolution", "Convolution projections for images"),
        ("abc", "Approximate Bayesian computation"),
    ]),
    "Match points": ("Find which point goes with which.", [
        ("matching_2d", "Matchings and transport plans"),
        ("domain_adaptation_2d", "Domain adaptation"),
        ("gromov_spaces", "Gromov-Wasserstein between spaces"),
    ]),
    "Learn a map": ("Send one dataset onto another, and new points too.", [
        ("color_transfer", "Color transfer (IDT)"),
        ("batch_effect", "Batch effect correction (IDT)"),
        ("gaussian_mixtures", "Gaussian mixtures"),
    ]),
    "Test and monitor data": ("Detect a difference, once or as the data arrive.", [
        ("two_sample_test", "Two-sample tests"),
        ("tabular_drift", "Drift in a table"),
        ("streaming", "Distances and plans between streams"),
    ]),
    "Many measures": ("Treat each dataset, image or batch as one measure, and compare them.", [
        ("distribution_classification", "Recognize 3D objects"),
        ("cloud_summaries", "Small summaries of large clouds"),
        ("dataset_distance", "Distance between labeled datasets"),
        ("dpp_distributions", "Diverse subsets with a DPP"),
    ]),
    "Handle outliers": ("Reduce their effect, ignore them, or match around them.", [
        ("orlicz_tails", "Sliced Orlicz-Wasserstein tests"),
        ("robust_quantiles", "Robust quantile estimators"),
        ("partial_matching", "Partial and unbalanced matching"),
    ]),
    "Spheres and manifolds": ("Use a projection made for data on a circle, a sphere or a manifold.", [
        ("spherical_density_fitting", "Density fitting on the sphere"),
        ("uniform_embeddings", "Even embeddings on the sphere"),
        ("circular_times", "Times of day on the circle"),
        ("manifold_data", "Data on manifolds"),
    ]),
    "Optimizing the slicing measure": ("Search for the best directions instead of drawing them at random.", [
        ("optimized_slicing", "Which projections should be used?"),
        ("changed_directions", "Which directions changed?"),
    ]),
    "Speed and accuracy": ("Choose the number of projections, or replace a slower solver.", [
        ("projection_accuracy", "How many projections? An experiment"),
        ("learned_slicer", "A learned slicer"),
        ("amortized_ot", "Amortized OT"),
    ]),
}
BY_METHOD = {
    "1D OT on the line": ("basic_line",),
    "Sliced Wasserstein (SW)": ("basic_distance", "basic_loss", "gradient_flow", "two_sample_test", "sw_generative"),
    "Sliced plans, Min-SWGG": ("basic_plan", "matching_2d", "domain_adaptation_2d"),
    "Optimizing the slicing measure: Max-SW, OSW": ("optimized_slicing", "changed_directions"),
    "Sliced-regularized OT (SROT)": ("matching_2d",),
    "Iterative distribution transfer (IDT)": ("color_transfer", "batch_effect"),
    "Barycenters": ("barycenters_interpolation",),
    "Sliced partial and unbalanced OT": ("partial_matching",),
    "Sliced Gromov-Wasserstein": ("gromov_spaces",),
    "Sliced Orlicz-Wasserstein": ("orlicz_tails",),
    "Quantile estimators, Stream-SW": ("robust_quantiles", "streaming"),
    "Sketches, streams of distribution functions": ("cloud_summaries",),
    "Learned slicers, amortized OT": ("learned_slicer", "amortized_ot"),
    "Kernels, embeddings, pairwise distances": ("basic_many_clouds", "distribution_classification",
                                                "dpp_distributions"),
    "Spherical distances": ("spherical_density_fitting", "uniform_embeddings"),
    "1D OT on the circle": ("circular_times",),
    "Hyperbolic spaces, covariance matrices": ("manifold_data",),
    "Convolution SW": ("image_convolution",),
    "Gaussian mixtures": ("gaussian_mixtures",),
    "Hybrid projections": ("points_with_normals",),
    "Labeled datasets (s-OTDD), vertical SW": ("dataset_distance",),
    "Number of projections, quasi-Monte Carlo": ("projection_accuracy", "spherical_density_fitting"),
}
CAPTIONS = {
    "abc/gaussian_accuracy_curves":
        "Gaussian model: error and coverage against the acceptance rate and the number of simulations.",
    "abc/gaussian_pmc_marginals":
        "Gaussian model: sequential ABC (PMC) and rejection with the same number of simulations.",
    "abc/gaussian_posterior_marginals": "Gaussian model: posterior of each parameter.",
    "abc/gaussian_posterior_scatter": "Gaussian model: posterior samples of two parameters, for every distance.",
    "abc/gk_accuracy_curves":
        "g-and-k model: error and coverage against the acceptance rate and the number of simulations.",
    "abc/gk_pmc_marginals": "g-and-k model: sequential ABC (PMC) and rejection with the same number of simulations.",
    "abc/gk_posterior_marginals": "g-and-k model: posterior of each parameter.",
    "barycenters_interpolation/barycenters_1d": "Barycenters of distributions on the line.",
    "barycenters_interpolation/clouds_3d": "From a sphere to a torus and a cube through barycenters.",
    "barycenters_interpolation/flow_loss": "The barycenter objective at every step, with new projections.",
    "color_transfer/grid": "The mountain with the colors of the sunset, for every method.",
    "color_transfer/histograms": "Histograms of the three color channels in both directions, for three of the methods.",
    "color_transfer/scatter_rg": "The colors of the pixels in the red and green plane.",
    "domain_adaptation_2d/domains_20": "Labels moved by the sliced plan, for a turn of 20 degrees.",
    "domain_adaptation_2d/domains_60": "Labels moved by the sliced plan, for a turn of 60 degrees.",
    "domain_adaptation_2d/methods_20":
        "The four plans for a turn of 20 degrees: moved points (top) and predicted labels (bottom).",
    "domain_adaptation_2d/methods_40":
        "The four plans for a turn of 40 degrees: moved points (top) and predicted labels (bottom).",
    "domain_adaptation_2d/methods_60":
        "The four plans for a turn of 60 degrees: moved points (top) and predicted labels (bottom).",
    "gradient_flow/helix2trefoil_snapshots": "From a helix to a trefoil knot, for every loss.",
    "gradient_flow/sphere2torus_snapshots": "From a sphere to a torus, for every loss.",
    "gradient_flow/w2_vs_time": "Distance to the target against the time, for 100 projections per step.",
    "matching_2d/srot_sinkhorn": "Entropic OT, SROT and the exact plan, and their transport costs.",
    "spherical_density_fitting/curves": "Distances to the target against the flow step.",
    "spherical_density_fitting/sphere_3d": "The target, the start, and the final points for three sets of circles.",
    "matching_2d/minimal": "The matching drawn by the short script.",
    "two_sample_test/power_n50": "Power of six tests with 50 points per sample.",
    "two_sample_test/power_n200": "Power of five tests with 200 points per sample.",
}


def _slug(section):
    return section.lower().replace(" ", "_")


def _figures(folder):
    outputs = EXAMPLES / folder / "outputs"
    return [p for p in sorted([*outputs.glob("*.png"), *outputs.glob("*.gif")]) if "_quick" not in p.stem]


KEYWORDS = {
    "two_sample_test": "! two sample test, ! two-sample test, ! p-value, ! p value, ! statistical test, "
                       "! permutation test, ! hypothesis test",
    "basic_loss": "! loss function, ! training loss",
    "distribution_classification": "! classification",
    "circular_times": "! circular data, ! periodic data",
}


def _page(folder):
    source = EXAMPLES / folder
    text = (source / "README.md").read_text(encoding="utf-8").rstrip()
    figures = []
    for path in _figures(folder):
        name = f"{folder}-{path.name}"
        shutil.copyfile(path, DOCS / "examples" / "images" / name)
        if f"](outputs/{path.name})" not in text:
            caption = CAPTIONS.get(f"{folder}/{path.stem}", f"`{path.name}`")
            figures += [f"```{{figure}} images/{name}", f":alt: {caption}", "", caption, "```", ""]
    text = text.replace("](outputs/", f"](images/{folder}-")
    text = re.sub(r"\]\(\.\./(\w+)/README\.md", r"](\1.md", text)
    if folder in KEYWORDS:
        text = re.sub(r"^# .*\n", lambda title: f"{title[0]}\n```{{index}} {KEYWORDS[folder]}\n```\n", text, count=1)
    lines = [text, ""]
    lines += ["## Figures", "", *figures] if figures else []
    lines += ["## Code", ""]
    for script in sorted(source.glob("*.py"), key=lambda p: (not p.name.startswith("minimal"), p.name)):
        if not script.name.startswith("test_"):
            lines += [f"[`{script.name}`]({REPO}/{folder}/{script.name})", "",
                      f"```{{literalinclude}} ../../examples/{folder}/{script.name}", ":language: python", "```", ""]
    return "\n".join(lines)


def generate(app=None):
    out = DOCS / "examples"
    (out / "images").mkdir(parents=True, exist_ok=True)
    listed = {folder for _, cards in GALLERY.values() for folder, _ in cards}
    found = {p.parent.name for p in EXAMPLES.glob("*/README.md")}
    figures = {f"{folder}-{path.name}" for folder in found for path in _figures(folder)}
    for path in (out / "images").iterdir():
        if path.name not in figures:
            path.unlink()
    if listed != found:
        raise RuntimeError(f"docs/_ext/example_gallery.py: GALLERY and examples/ differ: {sorted(listed ^ found)}")
    titles = {folder: title for _, cards in GALLERY.values() for folder, title in cards}
    index = ["# Examples gallery", "",
             "New to PST? Start with [basic usage](basic_usage.md): six short scripts with one figure each. The other "
             "sections are complete applications, from common tasks to special topics. Each page has the results, the "
             "figures and the full script.", "",
             "The scripts are in the [`examples/`]"
             "(https://github.com/sliced-transport/python-sliced-transport/tree/main/examples) folder of the "
             "repository. Clone it to run them: "
             "`git clone https://github.com/sliced-transport/python-sliced-transport.git`.", "",
             "Looking for a method? See the [list by method](#by-method).", ""]
    index += ["```{toctree}", ":hidden:", ""] + [f"{section} <{_slug(section)}>" for section in GALLERY] + ["```", ""]
    for section, (summary, cards) in GALLERY.items():
        gallery = ["::::{container} gallery", ""]
        for folder, title in cards:
            (out / f"{folder}.md").write_text(_page(folder), encoding="utf-8", newline="\n")
            gallery += [f":::{{figure}} /_static/gallery/{folder}.png", ":alt:", "",
                        f"[{title}]({folder}.md)", ":::", ""]
        gallery += ["::::", ""]
        index += [f"## [{section}]({_slug(section)}.md)", "", summary, "", *gallery]
        page = [f"# {section}", "", summary, "", "```{toctree}", ":hidden:", "",
                *(f"{title} <{folder}>" for folder, title in cards), "```", "", *gallery]
        (out / f"{_slug(section)}.md").write_text("\n".join(page), encoding="utf-8", newline="\n")
    index += ["(by-method)=", "## By method", "", "| Method | Examples |", "|---|---|"]
    index += [f"| {method} | " + ", ".join(f"[{titles[f]}]({f}.md)" for f in folders) + " |"
              for method, folders in BY_METHOD.items()] + [""]
    (out / "index.md").write_text("\n".join(index), encoding="utf-8", newline="\n")


def setup(app):
    app.connect("builder-inited", generate)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
