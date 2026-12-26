# Contributing to PST

Thanks for your interest in improving PST. This document explains
how to set up a development environment, the rules every change follows, and
what a pull request needs before it can be merged.

New here? The page [Contribute](docs/contribute.md) has a short version, with five steps to add a method.

To find the files of a feature (source, tests, guide, examples), see the
[code map](docs/code_map.md), or search for a name with
`python scripts/make_code_map.py --find NAME`. AI agents can start from [`AGENTS.md`](AGENTS.md).

By participating you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

**Small corrections.** For a typo or a clearer docstring, change only that file. No changelog entry is needed. If you add or remove a
public name or a file, run `python scripts/make_code_map.py`.

## Development setup

```bash
# fork the repository on GitHub first
git clone https://github.com/YOUR-NAME/python-sliced-transport.git
cd python-sliced-transport
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -e ".[dev]"            # package + test + docs + lint tools
pip install -e ".[torch,jax]"      # PyTorch and JAX: without them, their tests are skipped
```

For CUDA builds of torch or jax, install them first following their own
instructions, then install the package with `pip install -e ".[dev]"`.

## Running the tests

Tests run against the source folder `src`. On each push, CI checks the style and
runs them on Linux with Python 3.12. Before a release, it also covers macOS, Windows, the other Python versions, the
oldest dependencies and the built package.

```bash
pytest                                  # everything available in the environment
pytest tests/test_line.py               # one module
pytest -k "numpy"                       # numpy-parametrized cases only
pytest tests/test_backend_torch.py      # torch backend (skipped without torch)
pytest tests/test_backend_jax.py        # jax backend (skipped without jax)
pytest --cov=sliced_transport --cov-report=term-missing
```

Backends that are not installed are skipped, not failed. To check that the
optional imports stay optional, run the suite in an environment with only
`pip install -e ".[test]"`, exactly like the `numpy-only` CI job. CUDA tests
run only when `torch.cuda.is_available()`.

Benchmarks live in `benchmarks/` and are run by hand, e.g.
`python benchmarks/bench_torch.py --devices cuda`. After a change of an example or of a method,
`python benchmarks/reproduce.py <name>` shows which numbers of the documentation change. If the
new ones are right, update the page and `benchmarks/expected_results.json`.

## Tutorial notebooks

The tutorials in `docs/tutorials/*.ipynb` are rendered on the website from
their **stored outputs**; the docs build never executes them. After changing
the library or a notebook, re-execute them and commit the refreshed outputs:

```bash
pip install nbclient nbformat ipykernel          # plus pot, matplotlib, torch, jax
python scripts/run_notebooks.py                  # smoke run: execute all, write nothing
python scripts/run_notebooks.py --write          # execute and store the outputs in place
python scripts/run_notebooks.py docs/tutorials/03_circle_ot.ipynb --write
```

The script needs no pytest. It fails on any cell error, on a cell exceeding
`--timeout` seconds (default 600), and on any output written to stderr
(tutorials must show no warnings; silence known benign ones explicitly in the
notebook, with a comment). Each notebook should run in under two minutes on a
CPU with fixed seeds, and stay below about 2 MB.

## Ground rules

The code has no comments, except the license line at the top of a file. Good names and short docstrings say what the code
does. If a line needs a reason, write it in the docstring or under
[Numerical details](docs/design.md#numerical-details).

1. **Write once, over backend ops.** Algorithms live in shared Python and use
   only the op set of `sliced_transport.backends` (`nx.sort`, `nx.cumsum`,
   `nx.searchsorted`, `nx.take`, ...) plus array operators. Never apply
   functions of numpy, torch or jax to the arrays of the user in an algorithm module. Code must be functional (no
   in-place mutation), shape-static where possible (jit) and free of host
   syncs on torch/jax (no `.item()`, no data-dependent shapes, no Python
   branches on array values).
2. **Each new backend op needs a cross-backend test.** Adding an op means
   implementing it for numpy, torch and jax, documenting its semantics in the
   backend docstring (axis conventions, stability, dtypes), and adding a test
   that the three implementations agree, including edge cases (ties, empty
   batch axes, float32 / float64, int indices).
3. **Every feature is verified against a reference.** POT when it has the feature, or an explicit formula or an exact
   solution on a small problem, for example for a reducer. If POT (or SciPy, or a dense
   `ot.emd2` LP on small problems) computes the same quantity, the test compares
   against it. Compare costs and marginals, not raw plan entries (plans are
   not unique under ties). Where POT's conventions differ on some inputs,
   compare on inputs where the definitions coincide and against the exact LP.
4. **Gradients are tested.** New differentiable quantities get finite
   difference checks in float64 (`torch.autograd.gradcheck`,
   `jax.test_util.check_grads`) and a torch-vs-jax agreement test.
5. **Optional dependencies stay optional.** `import sliced_transport` must work
   with numpy and scipy alone; torch and jax are imported lazily by their backends.
6. **Results keep their shape.** A function that returns a tuple never gets a longer one. A result class gets new fields only at
   the end, and also in the list of the JAX backend (`backends/_jax.py`).

## Style

- Formatting and lint: `ruff check .` (configured in `pyproject.toml`, line
  length 120). Run `ruff check --fix .` before committing.
- Docstrings: NumPy style (`Parameters`, `Returns`, ...), rendered by Sphinx
  napoleon. Every public function and class has one, with array shapes
  written as `(..., n)`. The names of `sliced_transport` also have a short
  `Examples` section, which is run as a test. Math may use plain text or reST `:math:`.
- Type hints on public signatures. Arrays are typed `Array` (any backend).
- Names: public API in `sliced_transport/__init__.py` and `__all__`; private
  helpers start with `_`.
- Keep functions short and modules focused; prefer composition (sampler,
  projection, solver, reducer) over flags.

## Pull request checklist

- [ ] The change is focused; unrelated refactors go into separate PRs.
- [ ] Tests added or updated, passing locally (`pytest`), including the
      numpy-only environment if imports were touched.
- [ ] New backend ops: implemented for numpy, torch and jax, with a
      cross-backend test.
- [ ] New features: checked against POT (or a documented reference).
- [ ] Gradients tested if the feature is differentiable.
- [ ] `ruff check .` passes.
- [ ] Docstrings (NumPy style) for new public names; added to
      `__all__` and `docs/api.rst` if public.
- [ ] Docs build without warnings (`sphinx-build -W -b html docs docs/_build/html`)
      if docs were touched.
- [ ] `python scripts/make_code_map.py` run, so that `docs/code_map.md` is up
      to date (a new source file goes into its `GROUPS`).
- [ ] New example: its folder added to the table of `examples/README.md`, to
      `docs/_ext/example_gallery.py` and `scripts/make_thumbnails.py`, and this script run.
- [ ] `CHANGELOG.md` updated under "Unreleased".

## Reporting bugs and proposing features

Open a GitHub issue with a minimal reproducible example, the versions of
PST, numpy, torch / jax and POT, your OS, and the device (CPU /
GPU). For security issues see [SECURITY.md](SECURITY.md).
