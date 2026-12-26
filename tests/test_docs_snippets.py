# SPDX-License-Identifier: MIT
"""The code of the first pages of the website runs, and its tables agree with the library."""

import importlib.util
import inspect
import re
from pathlib import Path

import numpy as np
import pytest

import sliced_transport as st

DOCS = Path(__file__).resolve().parents[1] / "docs"
PAGES = ["index.md", "quickstart.md", "contribute.md", *(f"user_guide/{p.name}" for p in sorted((DOCS / "user_guide").glob("*.md"))),
         "../README.md", "../AGENTS.md"]


@pytest.mark.parametrize("page", PAGES)
def test_code_blocks_run(page):
    names = {}
    text = (DOCS / page).read_text(encoding="utf-8")
    for block in re.findall(r"^```python\n(.*?)^```", text, flags=re.S | re.M):
        for module in ("torch", "jax"):
            if f"import {module}\n" in block:
                pytest.importorskip(module)
        if "LearnedSlicer" in block:
            pytest.importorskip("torch")
        try:
            exec(compile(block, page, "exec"), names)
        except RuntimeError as error:
            if "Windows not yet supported" not in str(error):
                raise


def test_ready_made_table():
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(2, 30, 3))
    X, Y = (z / np.linalg.norm(z, axis=1, keepdims=True) for z in (X, Y))
    text = (DOCS / "user_guide" / "choose.md").read_text(encoding="utf-8").split("## Ready-made distances")[1]
    seeded = [re.sub(r"\)$", ", rng=0)", c) for c in re.findall(r"`(st\.[^`]*\(X, Y.*?\))`", text)]
    pairs = seeded[:2 * text.split("Written as recipes")[0].count("\n| ") - 2]
    assert len(pairs) == 16
    names = {"st": st, "X": X, "Y": Y}
    for short, long in zip(pairs[::2], pairs[1::2]):
        assert long.startswith(("st.Sliced(", "st.Lifted("))
        np.testing.assert_allclose(eval(short, names), eval(long, names), rtol=1e-12)


def test_recipes_and_every_distance_is_listed():
    rng = np.random.default_rng(0)
    X, Y = 0.3 * rng.normal(size=(2, 30, 3)).clip(-1, 1)
    text = (DOCS / "user_guide" / "choose.md").read_text(encoding="utf-8")
    images = rng.normal(size=(9, 3, 8, 8))
    recipes = text.split("Written as recipes")[1].split("Other functions")[0]
    for call in re.findall(r"`(st\.[^`]*)`", recipes):
        assert eval(call, {"st": st, "X": X, "Y": Y, "images1": images[:4], "images2": images[4:]}) > 0
    assert [name for name in st.distances.__all__ if f"st.{name}" not in text] == []


def test_agents_file_calls_work():
    rng = np.random.default_rng(0)
    X, Y = 0.3 * rng.normal(size=(2, 400, 3)).clip(-1, 1)
    sphere = [z / np.linalg.norm(z, axis=1, keepdims=True) for z in (X, Y)]
    images = rng.normal(size=(9, 3, 8, 8))
    text = (DOCS.parent / "AGENTS.md").read_text(encoding="utf-8")
    table = text.split("## Which function?")[1].split("\n## ")[0]
    names = {"st": st, "X": X, "Y": Y, "Z": Y, "Xs": [X, Y], "d": 3, "u": X[:, 0] % 1, "v": Y[:, 0] % 1,
             "images1": images[:4], "images2": images[4:]}
    names["mu"] = st.SlicedStream(3, rng=0).update(X)
    names["nu"] = names["mu"].twin().update(Y)
    for call in re.findall(r"`(st\.[^`]*\))`", table):
        if "LearnedSlicer" in call and importlib.util.find_spec("torch") is None:
            continue
        points = dict(zip("XY", sphere)) if "spherical" in call else {}
        assert eval(call, names | points) is not None
    for name in re.findall(r"\bst\.([A-Za-z_]+(?:\.[A-Za-z_]+)?)", text):
        inspect.getattr_static(st, name.split(".")[0])


def test_api_page_lists_every_public_name():
    listed = set(re.findall(r"^   ([\w.]+)$", (DOCS / "api.rst").read_text(encoding="utf-8"), flags=re.M))
    public = {name for name in st.__all__ if not inspect.ismodule(getattr(st, name))}
    assert sorted(public - listed) == []
    assert sorted(set(st.projections.__all__) - {name.split(".")[-1] for name in listed}) == []


def test_every_example_names_the_papers_of_its_methods():
    for readme in sorted((DOCS.parent / "examples").glob("*/README.md")):
        text = readme.read_text(encoding="utf-8")
        assert "\n## Methods and papers\n" in text, readme.parent.name
        section = text.split("\n## Methods and papers\n")[1].split("\n## ")[0]
        assert "](http" in section and "- **" in section, readme.parent.name
