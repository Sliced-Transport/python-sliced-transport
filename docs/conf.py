# SPDX-License-Identifier: MIT
"""Sphinx configuration for PST.

The API reference is generated with autodoc/autosummary from the *installed*
package ``sliced_transport`` (``pip install -e ".[docs]"``).
"""

from __future__ import annotations

import os
import re
import sys
from datetime import date
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "_ext"))

project = "PST"
author = "Khai Nguyen"
copyright = f"{date.today().year}, {author}"

try:
    release = metadata.version("sliced-transport")
except metadata.PackageNotFoundError:
    release = "0.0.0+unknown"
version = ".".join(release.split(".")[:2])

html_assets_policy = "always"
mathjax_path = "https://cdn.jsdelivr.net/npm/mathjax@4.1.3/tex-mml-chtml.js"
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "example_gallery",
    "search_meta",
    "myst_nb",
]

source_suffix = {".rst": "restructuredtext", ".md": "myst-nb", ".ipynb": "myst-nb"}
root_doc = "index"
templates_path = ["_templates"]
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "ARCHITECTURE.md",
    "archive/**",
    "dev/**",
]

myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist"]
myst_heading_anchors = 3
myst_footnote_transition = False

nb_execution_mode = "off"
nb_merge_streams = True

autosummary_generate = True
autosummary_imported_members = True
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": False,
    "member-order": "bysource",
}
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented"

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_rtype = False
napoleon_preprocess_types = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "torch": ("https://docs.pytorch.org/docs/stable/", None),
    "jax": ("https://docs.jax.dev/en/latest/", None),
    "ot": ("https://pythonot.github.io/", None),
}
if os.environ.get("SPHINX_NO_INTERSPHINX"):
    intersphinx_mapping = {}


html_theme = "furo"
html_title = "PST: Sliced Optimal Transport in Python"
html_baseurl = "https://sliced-transport.github.io/python-sliced-transport/"
html_static_path = ["_static"]
html_css_files = ["css/pst.css"]
html_js_files = [("js/visits.js", {"defer": "defer"})]
html_show_copyright = False
html_logo = "_static/pst-logo.svg"
html_favicon = "_static/pst-favicon.svg"
html_theme_options = {
    "sidebar_hide_name": True,
    "top_of_page_buttons": [],
    "light_css_variables": {
        "color-brand-primary": "#500000",
        "color-brand-content": "#1f6fb4",
        "color-brand-visited": "#1f6fb4",
        "color-sidebar-background": "#ffffff",
        "color-sidebar-caption-text": "#500000",
        "color-sidebar-link-text": "#333333",
        "color-sidebar-link-text--top-level": "#333333",
        "color-sidebar-item-background--current": "#f5eeee",
        "color-sidebar-item-background--hover": "#f5f5f5",
    },
}

copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True


def _copy_agents_file(app, error):
    """Serve AGENTS.md at the root of the website as llms.txt."""
    if error is None and app.builder.name == "html":
        text = (Path(__file__).resolve().parents[1] / "AGENTS.md").read_text(encoding="utf-8")
        (Path(app.outdir) / "llms.txt").write_text(text, encoding="utf-8")


def _correct_docs_links(app, error):
    """Let the [docs] links of the source pages lead to the entry of a class or function of a submodule."""
    if error is None and app.builder.name == "html":
        link = re.compile(r'(generated/(sliced_transport(?:\.\w+)*?)\.(\w+)\.html#)sliced_transport\.\3(?=[".])')
        for page in (Path(app.outdir) / "_modules").rglob("*.html"):
            text = page.read_text(encoding="utf-8")
            page.write_text(link.sub(r"\1\2.\3", text), encoding="utf-8")


def setup(app):
    app.connect("build-finished", _copy_agents_file)
    app.connect("build-finished", _correct_docs_links)
