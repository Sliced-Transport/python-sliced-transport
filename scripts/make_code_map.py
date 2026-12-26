# SPDX-License-Identifier: MIT
"""Write docs/code_map.md, which links every feature to its source, tests, guide and examples.

    python scripts/make_code_map.py                  # rewrite the page
    python scripts/make_code_map.py --check          # fail if the page is out of date
    python scripts/make_code_map.py --find min_swgg  # list the files that mention a name, with line numbers

A new source file must be added to GROUPS below. Everything else is read from the code.
"""

import argparse
import ast
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "sliced_transport"
PAGE = ROOT / "docs" / "code_map.md"
REPO = "https://github.com/sliced-transport/python-sliced-transport/blob/main"

GROUPS = [
    ("The sliced pipeline", [
        ("Sliced distances", "metric.py"),
        ("Options passed between functions", "_options.py"),
        ("Ready-made distances", "distances.py"),
        ("`Sliced` and `Lifted`", "workflow.py"),
        ("Plans and lifted distances", "plan.py"),
        ("Automatic number of projections", "adaptive.py"),
    ]),
    ("The pieces you can swap", [
        ("Linear projection", "projections/linear.py"),
        ("Spherical projection", "projections/sphere.py"),
        ("Manifold projections", "projections/manifold.py"),
        ("Circular and hybrid projections", "projections/generalized.py"),
        ("Image projections", "projections/convolution.py"),
        ("Gaussian projections", "projections/gaussian.py"),
        ("Random directions", "samplers/sphere.py"),
        ("Quasi-Monte Carlo and orthogonal directions", "samplers/qmc.py"),
        ("Reducers", "reducers.py"),
        ("1D costs", "costs.py"),
        ("Ground costs", "lifted.py"),
        ("Quantile estimators", "quantile_estimators.py"),
    ]),
    ("Methods built on projections", [
        ("Optimizing the slicing measure", "optimal.py"),
        ("Nonlinear optimized slices", "nonlinear.py"),
        ("Search for the best lifted slice", "search.py"),
        ("Learned slicers", "slicer.py"),
        ("Sliced barycenters", "barycenter.py"),
        ("Sliced multi-marginal OT", "multimarginal.py"),
        ("Iterative distribution transfer", "maps.py"),
        ("Dual potentials", "potentials.py"),
        ("Amortized OT", "amortized.py"),
        ("Sliced-regularized OT", "regularized.py"),
        ("Unbalanced and partial OT", "unbalanced.py"),
        ("Gromov-Wasserstein", "gromov.py"),
        ("Gaussian mixtures", "gmm.py"),
        ("Sliced kernels and embeddings", "kernels.py"),
        ("Vertical SW between collections of clouds", "vertical.py"),
        ("Streams", "streaming.py"),
        ("Distances from distribution functions", "cdf.py"),
        ("Sketches with error bounds", "sketch.py"),
        ("Distance without projections", "fast.py"),
    ]),
    ("1D solvers", [
        ("Line", "solvers/line.py"),
        ("k-means on the line", "solvers/kmeans.py"),
        ("Circle", "solvers/circle.py"),
        ("Partial OT on the line and the circle", "solvers/partial.py"),
        ("Unbalanced OT on the line", "solvers/unbalanced.py"),
    ]),
    ("Foundations", [
        ("Checks of values on a GPU", "backends/checks.py"),
        ("NumPy operations", "backends/_numpy.py"),
        ("PyTorch operations", "backends/_torch.py"),
        ("JAX operations", "backends/_jax.py"),
        ("Interfaces of the pieces", "protocols.py"),
        ("Symmetric matrices", "_matrix.py"),
        ("Shared parts of the 1D solvers", "solvers/_common.py"),
        ("Quasi-Monte Carlo points", "samplers/_qmc_points.py"),
        ("Stored quasi-Monte Carlo sets", "samplers/_qmc_data.py"),
    ]),
]
TESTS = {"backends/checks.py": ["test_check_values"], "backends/_numpy.py": ["test_backend_ops", "test_backend_numpy"],
         "backends/_torch.py": ["test_backend_ops", "test_backend_torch"],
         "backends/_jax.py": ["test_backend_ops", "test_backend_jax"], "protocols.py": ["test_extension"],
         "_matrix.py": ["test_projections"],
         "_options.py": ["test_user_mistakes"], "solvers/_common.py": ["test_line", "test_circle"],
         "samplers/_qmc_points.py": ["test_qmc"], "samplers/_qmc_data.py": ["test_qmc"],
         "projections/linear.py": ["test_sliced"], "solvers/kmeans.py": ["test_sketch"]}
GUIDES = {"backends/checks.py": ["backends"],
          "backends/_numpy.py": ["backends"], "backends/_torch.py": ["backends"], "backends/_jax.py": ["backends"],
          "protocols.py": ["extending"], "projections/linear.py": ["projections"], "samplers/_qmc_points.py": ["qmc"],
          "samplers/_qmc_data.py": ["qmc_details"], "metric.py": ["sliced"], "distances.py": ["choose"],
          "samplers/sphere.py": ["accuracy"], "solvers/partial.py": ["unbalanced"], "vertical.py": ["kernels"],
          "solvers/unbalanced.py": ["unbalanced"], "solvers/kmeans.py": ["kernels"]}
SKIP = {"_slicer_network.py", "base.py"}

HEAD = """# Code map

This page is for finding the files to edit. {doc}`design` explains how the parts work together, and
{doc}`user_guide/extending` how to write a new one. A script writes this page, so do not edit it by hand:

```bash
python scripts/make_code_map.py                  # update this page
python scripts/make_code_map.py --find min_swgg  # every file that mentions a name
```

## What happens in a call

`st.sliced_wasserstein(X, Y)` goes through these files:

| Step | File |
|---|---|
| 1. Check the inputs | `metric.py` |
| 2. Draw the directions | `samplers/sphere.py`, or `samplers/qmc.py` |
| 3. Project the points | `projections/linear.py` |
| 4. Solve the 1D problems | `solvers/line.py` |
| 5. Combine the costs of the projections | `reducers.py` |

The lifted version adds `lifted.py`, which prices each plan in the original space, and `plan.py`, which returns the
plan.

## Add or change a feature

| What | Where |
|---|---|
| 1. The code | its file in `src/sliced_transport/`; for a new public name also `__init__.py`, in each folder |
| 2. The tests | `tests/`, in NumPy, PyTorch and JAX |
| 3. The guide | the pages of `docs/user_guide/` that list its kind, `AGENTS.md`; for a new page `docs/index.md` |
| 4. The reference | `docs/api.rst`, and `docs/citing.md` for the papers |
| 5. An example | a folder in `examples/`; `examples/README.md`, `docs/_ext/example_gallery.py`, `make_thumbnails.py` |
| 6. The history | `CHANGELOG.md` |
| 7. This map | `GROUPS` in `scripts/make_code_map.py` for a new file, then run the script |

To find all these places, run the script with `--find` and the name of a similar feature, and add yours beside it.
"""


def read(path):
    return path.read_text(encoding="utf-8")


def public_names(path):
    """The names in ``__all__`` of a module, then its others exported by the package; else all its public ones."""
    tree = ast.parse(read(path))
    defined = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    defined = [name for name in defined if not name.startswith("_")]
    listed = exported(tree)
    if listed is None:
        return defined
    package = exported(ast.parse(read(SRC / "__init__.py"))) or []
    return listed + [name for name in defined if name in package and name not in listed]


def exported(tree):
    """The constants of ``__all__``, or None."""
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "__all__":
            return [ast.literal_eval(e) for e in node.value.elts if isinstance(e, ast.Constant)]
    return None


def corpus():
    """kind -> {name: text} of the tests, the guide pages and the examples."""
    examples = {}
    for folder in sorted((ROOT / "examples").iterdir()):
        files = [f for f in folder.glob("*") if f.suffix in (".py", ".md")] if folder.is_dir() else []
        if files:
            examples[folder.name] = "\n".join(read(f) for f in files)
    return {"tests": {f.stem: read(f) for f in sorted((ROOT / "tests").glob("test_*.py"))},
            "guides": {f.stem: read(f) for f in sorted((ROOT / "docs" / "user_guide").glob("*.md"))},
            "examples": examples}


def closest(names, texts, most):
    """The files that mention the names most, where a name found in few files counts more."""
    score = dict.fromkeys(texts, 0.0)
    for name in names:
        counts = {f: len(re.findall(rf"\b{re.escape(name)}\b", text)) for f, text in texts.items()}
        found = sum(c > 0 for c in counts.values())
        for f, c in counts.items():
            if c:
                score[f] += (1 + math.log(c)) * math.log(1 + len(texts) / found)
    top = max(score.values(), default=0.0)
    ranked = sorted((f for f in score if score[f] > 0.4 * top), key=lambda f: (-score[f], f))
    return ranked[:most]


def page():
    listed = [f for _, rows in GROUPS for _, f in rows]
    files = {f.relative_to(SRC).as_posix() for f in SRC.rglob("*.py")}
    missing = sorted(f for f in files - set(listed) if Path(f).name not in SKIP | {"__init__.py", "_version.py"})
    gone = sorted(set(listed) - files)
    if missing or gone:
        sys.exit(f"update GROUPS in scripts/make_code_map.py: not listed {missing}, no longer there {gone}")
    texts, out = corpus(), [HEAD]
    for title, rows in GROUPS:
        out += [f"## {title}\n", "| Feature | Source | Public names | Tests | Guide | Examples |",
                "|---|---|---|---|---|---|"]
        for feature, file in rows:
            internal = Path(file).name.startswith("_")
            names = [] if internal else public_names(SRC / file)
            tests = TESTS.get(file) or closest(names, texts["tests"], 2)
            guides = GUIDES.get(file) or closest(names, texts["guides"], 1)
            examples = closest(names, texts["examples"], 2)
            shown = ", ".join(f"`{n}`" for n in names[:4]) + (f" and {len(names) - 4} more" if len(names) > 4 else "")
            out.append("| " + " | ".join([
                feature, f"[{file}]({REPO}/src/sliced_transport/{file})", shown,
                ", ".join(f"[{t[5:]}]({REPO}/tests/{t}.py)" for t in tests),
                ", ".join(f"[{g}](user_guide/{g}.md)" for g in guides),
                ", ".join(f"[{e}]({REPO}/examples/{e}/README.md)" for e in examples)]) + " |")
        out.append("")
    return "\n".join(out + documents())


def documents():
    """The rows of every guide page, notebook and example with its title, in the order of the files."""
    kinds = [("Guide page", "docs/user_guide", "*.md"), ("Notebook", "docs/tutorials", "*.ipynb"),
             ("Example", "examples", "*/README.md")]
    out = ["## All documents\n", "| Kind | File | Title |", "|---|---|---|"]
    for kind, folder, glob in kinds:
        for path in sorted((ROOT / folder).glob(glob)):
            text = read(path)
            if path.suffix == ".ipynb":
                text = "\n".join("".join(cell["source"]) for cell in json.loads(text)["cells"])
            title = re.search(r"^# (.+)$", text, flags=re.MULTILINE)
            file = path.relative_to(ROOT).as_posix()
            out.append(f"| {kind} | [{file}]({REPO}/{file}) | {title[1].strip() if title else ''} |")
    return [*out, ""]


def find(name):
    """Print the lines that mention ``name``, by kind of file. Case is ignored."""
    folders = [("Source", "src", "*.py"), ("Tests", "tests", "*.py"), ("Docs", "docs", "*.md"),
               ("Docs", "docs", "*.rst"),
               ("Notebooks", "docs/tutorials", "*.ipynb"), ("Examples", "examples", "*.py"),
               ("Examples", "examples", "*.md"), ("Benchmarks", "benchmarks", "*.py"), ("Main folder", ".", "*.md")]
    pattern, last = re.compile(re.escape(name), re.IGNORECASE), None
    for kind, folder, glob in folders:
        for path in sorted((ROOT / folder).glob(glob) if folder == "." else (ROOT / folder).rglob(glob)):
            parts = path.relative_to(ROOT).parts
            if parts[:2] in (("docs", "_build"), ("docs", "examples"), ("docs", "api"), ("docs", "archive")):
                continue
            lines = [k for k, line in enumerate(read(path).splitlines(), 1) if pattern.search(line)]
            if lines:
                if kind != last:
                    print(f"\n{kind}")
                last = kind
                more = f" and {len(lines) - 6} more" if len(lines) > 6 else ""
                print(f"  {'/'.join(parts)}:{lines[0]}" + (f"  (also {', '.join(map(str, lines[1:6]))}{more})"
                                                           if len(lines) > 1 else ""))
    if last is None:
        print(f"nothing mentions {name!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="fail if the page is out of date")
    parser.add_argument("--find", metavar="NAME", help="list the files that mention a name")
    args = parser.parse_args()
    if args.find:
        return find(args.find)
    text = page()
    if args.check:
        if not PAGE.exists() or read(PAGE) != text:
            sys.exit("docs/code_map.md is out of date: run python scripts/make_code_map.py")
        return print("docs/code_map.md is up to date")
    PAGE.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {PAGE.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
