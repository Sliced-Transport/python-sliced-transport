# SPDX-License-Identifier: MIT
"""What search engines and link previews read: a description of each page, its preview, and sitemap.xml.

The description is the one of ``DESCRIPTIONS``, or else the first paragraph of the page.
"""

from __future__ import annotations

import re
from html import escape, unescape
from pathlib import Path

from docutils import nodes

SITE = "PST: Sliced Optimal Transport in Python"
PREVIEW = "_static/pst-preview.png"
LENGTH = 160
HIDDEN = ("_modules/", "genindex", "py-modindex", "search")

DESCRIPTIONS = {
    "index":
        "PST is a Python library for sliced optimal transport: sliced Wasserstein distances and transport plans with "
        "NumPy, PyTorch and JAX. pip install sliced-transport",
    "installation":
        "Install PST, the Python library for sliced optimal transport, with pip. PyTorch and JAX are optional.",
    "quickstart":
        "Compute a sliced Wasserstein distance and a transport plan in Python with NumPy, PyTorch or JAX, in a few "
        "lines.",
    "user_guide/choose":
        "Which sliced optimal transport method should I use? Every sliced Wasserstein distance and transport plan of "
        "PST, with its function and its paper.",
    "user_guide/mixtures":
        "Sliced optimal transport between Gaussian mixtures in Python: sliced distances and lifted transport plans.",
    "user_guide/workflow":
        "Build a sliced Wasserstein distance or a transport plan in Python: choose a projection, a 1D solver and a "
        "reducer.",
    "user_guide/line":
        "One-dimensional optimal transport in Python: exact Wasserstein distances and plans on the line, in batches, "
        "on CPU and GPU.",
    "user_guide/circle":
        "Optimal transport on the circle in Python: exact distances and plans between angles, on CPU and GPU.",
    "user_guide/sliced":
        "Options of the sliced Wasserstein distance in Python: projections, weights, batches, memory and gradients.",
    "user_guide/projections":
        "Projections for sliced Wasserstein distances in Python: linear, spherical, convolution, hyperbolic, "
        "covariance matrices and Gaussian mixtures.",
    "user_guide/plans":
        "Transport plans from sliced optimal transport in Python: sliced plans, Min-SWGG and expected sliced plans.",
    "user_guide/optimal":
        "Optimize the slicing measure in Python: max-sliced, max-K-sliced and Optimal Sliced Wasserstein.",
    "user_guide/regularized":
        "Sliced-regularized optimal transport (SROT) in Python: Sinkhorn iterations with a sliced plan as reference.",
    "user_guide/unbalanced":
        "Sliced partial and sliced unbalanced optimal transport in Python, for outliers and different total masses.",
    "user_guide/gromov": "Sliced Gromov-Wasserstein in Python: compare point clouds of different dimensions.",
    "user_guide/barycenters": "Sliced Wasserstein barycenters in Python: average several point clouds.",
    "user_guide/multimarginal":
        "Sliced multi-marginal optimal transport in Python: one distance for three or more point clouds.",
    "user_guide/transfer":
        "Iterative distribution transfer (IDT) in Python: a map between two distributions, for example for color "
        "transfer.",
    "user_guide/kernels":
        "Sliced Wasserstein kernels, embeddings and pairwise distances between many distributions, in Python.",
    "user_guide/streaming_cdf":
        "Sliced Wasserstein distances from distribution functions in Python: combine data from several machines "
        "without sorting, or compare Gaussian mixtures.",
    "user_guide/streaming":
        "Streaming sliced Wasserstein (Stream-SW) in Python: compare data streams without storing them.",
    "user_guide/orlicz": "Sliced Orlicz-Wasserstein distances in Python, with power, exponential and Huber functions.",
    "user_guide/accuracy":
        "Choose the number of projections of a sliced Wasserstein distance automatically, from a target error.",
    "user_guide/qmc": "Quasi-Monte Carlo and orthogonal directions for sliced Wasserstein distances in Python.",
    "user_guide/backends":
        "Sliced Wasserstein distances with PyTorch, JAX and NumPy: GPU, gradients and training losses.",
    "user_guide/amortized":
        "Amortized optimal transport in Python: predict the plans of many similar pairs with sliced potentials.",
    "user_guide/learned":
        "Learned slicers in Python: train a line or a neural network once, then get transport plans of new pairs.",
    "examples/index":
        "Examples of sliced optimal transport in Python: gradient flows, color transfer, two-sample tests, generative"
        " models and more.",
    "tutorials/index":
        "Notebooks on sliced optimal transport in Python, from a first distance to streams and optimized projections.",
    "contribute":
        "Contribute to PST: report a bug, suggest a paper or add a sliced optimal transport method in 5 steps.",
    "api": "API reference of PST, the Python library for sliced optimal transport.",
    "tutorials/01_quickstart":
        "A short tour of PST: a sliced Wasserstein distance, its transport plan and its gradient in Python.",
    "tutorials/04_sliced_wasserstein":
        "Notebook on sliced Wasserstein distances and lifted plans in Python: projections, costs and reducers.",
    "tutorials/08_qmc":
        "Notebook on quasi-Monte Carlo directions for sliced Wasserstein distances, compared with random ones.",
    "tutorials/10_quantiles_and_streams":
        "Notebook on trimmed and smoothed quantiles, and on sliced distances and plans between data streams.",
    "examples/match_points":
        "Examples of matchings with sliced optimal transport in Python: transport plans, domain adaptation and "
        "Gromov-Wasserstein.",
    "examples/orlicz_tails":
        "Two-sample permutation tests in Python with contaminated data: sliced Orlicz-Wasserstein distances with the "
        "Huber function.",
    "examples/abc":
        "Approximate Bayesian computation in Python with sliced Wasserstein distances: keep the parameters whose "
        "simulated data are close to the observed data.",
    "examples/dpp_distributions":
        "Pick diverse distributions in Python with a determinantal point process and a sliced Wasserstein kernel.",
    "examples/matching_2d":
        "Sparse transport plans between 2D point clouds in Python: sliced plans, lifted plans and sliced-"
        "regularized OT.",
    "examples/points_with_normals":
        "Move a cloud of points with normals onto another one in Python with the hierarchical hybrid sliced "
        "Wasserstein distance.",
    "examples/sw_generative":
        "Train a generative model of digits with the sliced Wasserstein distance as the only loss, in PyTorch.",
    "benchmarks":
        "Benchmarks of PST on CPU and GPU: time and memory of sliced Wasserstein distances and 1D optimal "
        "transport in Python.",
    "user_guide/qmc_details":
        "How the quasi-Monte Carlo directions of PST are built and randomized, with their measured error.",
    "examples/uniform_embeddings":
        "Spread embeddings evenly on the sphere with a spherical sliced distance to the uniform law, in PyTorch.",
}


def _first_paragraph(doctree):
    """The first paragraph of plain text, cut after a sentence if possible."""
    for p in doctree.findall(nodes.paragraph) if doctree is not None else ():
        text = " ".join(p.astext().split())
        if len(text) < 40 or next(p.findall(nodes.math), None) is not None:
            continue
        if len(text) <= LENGTH:
            return text
        end = max(text.rfind(mark, 0, LENGTH) for mark in (". ", "? "))
        return text[:end + 1] if end >= 40 else text[:LENGTH - 3].rsplit(" ", 1)[0].rstrip(",;:.") + "..."
    return SITE


def _add_tags(app, pagename, templatename, context, doctree):
    if pagename.startswith(HIDDEN):
        return
    title = SITE if pagename == app.config.root_doc else unescape(re.sub(r"<[^>]+>", "", context.get("title", SITE)))
    text = DESCRIPTIONS.get(pagename) or _first_paragraph(doctree)
    if text == SITE and pagename != app.config.root_doc:
        text = f"{title} in PST, the Python library for sliced optimal transport."
    base = app.config.html_baseurl
    url = base if pagename == app.config.root_doc else base + app.builder.get_target_uri(pagename)
    context["pageurl"] = url
    tags = {"og:type": "website", "og:site_name": SITE, "og:title": title, "og:description": text,
            "og:url": url, "og:image": base + PREVIEW}
    context["metatags"] = "\n".join([
        context.get("metatags", ""),
        f'<meta name="description" content="{escape(text)}">',
        *(f'<meta property="{k}" content="{escape(v)}">' for k, v in tags.items()),
        '<meta name="twitter:card" content="summary_large_image">'])


def _write_sitemap(app, error):
    if error is not None or app.builder.name != "html":
        return
    base, root = app.config.html_baseurl, app.config.root_doc
    urls = sorted(base + ("" if p == root else app.builder.get_target_uri(p)) for p in app.env.found_docs)
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
             *(f"  <url><loc>{escape(u)}</loc></url>" for u in urls), "</urlset>", ""]
    (Path(app.outdir) / "sitemap.xml").write_text("\n".join(lines), encoding="utf-8")


def setup(app):
    app.connect("html-page-context", _add_tags)
    app.connect("build-finished", _write_sitemap)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
