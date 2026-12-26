# Contribute

Contributions of every size are welcome: a bug report, a paper we should cover, a better sentence, or a new method. Work
in progress is welcome too, and you don't need to know the whole library.

| I want to... | Start here |
|---|---|
| report a bug | [bug form](https://github.com/sliced-transport/python-sliced-transport/issues/new?template=bug_report.yml) |
| suggest a method or a paper | [method form](https://github.com/sliced-transport/python-sliced-transport/issues/new?template=new_method.yml) |
| add a method, from any paper | [the five steps below](#add-a-method) |
| add an example, or improve the documentation | [examples and documentation](#examples-and-documentation) |
| ask a question | [open an issue](https://github.com/sliced-transport/python-sliced-transport/issues/new) or write to <khai199733@gmail.com> |

The method doesn't have to be yours. **Its original paper is always cited**: in the docstring, the guide, the examples and
[How to cite](citing.md).

(add-a-method)=
## Add a method

First tell us about it with the [method form](https://github.com/sliced-transport/python-sliced-transport/issues/new?template=new_method.yml),
so that we can help you find the right place in the library. If you start from existing code that is not yours, check that its
license allows it, and name it.

**1. Set up.** Fork the repository on GitHub, then:

```bash
git clone https://github.com/YOUR-NAME/python-sliced-transport.git
cd python-sliced-transport
pip install -e ".[dev]"          # tests, documentation and style tools
pip install -e ".[all]"          # PyTorch and JAX, optional
```

**2. Write the piece.** Most methods change one piece of a sliced distance: the projection, the 1D cost, the reducer or the
ground cost. A ground cost is only a function:

```python
import numpy as np
import ot
import sliced_transport as st


def manhattan(x, y):
    return abs(x - y).sum(-1)


rng = np.random.default_rng(0)
X, Y = rng.normal(size=(50, 3)), rng.normal(size=(50, 3)) + 1
value, plan = st.Lifted(st.Linear(), st.Min(), manhattan, p=1)(X, Y, rng=0, return_plan=True)
```

[Write your own piece](user_guide/extending.md) shows the others, and [Find your way in the code](code_map.md) lists the
files of every existing method. Inside the library, a projection is a subclass of `_LineProjection` (`projections/base.py`):
copy `Circular`, or `HierarchicalHybrid` if it draws its own parameters.

**3. Test it against a reference**, such as an exact solution on a small problem:

```python
P = plan.to_dense()
np.testing.assert_allclose(P.sum(1), 1 / 50)                          # the plan has the right marginals
assert value >= ot.emd2([], [], ot.dist(X, Y, metric="cityblock"))    # and costs at least the exact plan
```

For a projection, one line in the list `CASES` of `tests/test_projections.py` tests its values with the three libraries and
its gradient with PyTorch. Otherwise put the test in `tests/`, copy the first lines of that file, and run it with NumPy,
PyTorch and JAX if you can. If you can't, say so in the pull request, and we will help.

**4. Document it.** Write a docstring with the reference of the original paper, a short paragraph in a guide page, and, if
you like, an example. [This table](code_map.md#add-or-change-a-feature) lists all the files to update. To see every place
where a similar feature is mentioned, and add yours beside it, run `python scripts/make_code_map.py --find Circular`.

**5. Open a pull request.** Check the style with `ruff check .` first. The
[contributing guide](https://github.com/sliced-transport/python-sliced-transport/blob/main/CONTRIBUTING.md) has the detailed rules and
a checklist.

## Fix a bug

Write a test that fails, then correct the code. For a mistake of the user that should give a clear error, one line in
`MISTAKES` in `tests/test_input_errors.py` is enough: the call, the type of the error, and a few words of the message.

(examples-and-documentation)=
## Examples and documentation

- **Guides** are the Markdown files of `docs/`. For a small correction, edit the file on GitHub directly.
- **Notebooks** are in `docs/tutorials/`, with their outputs stored.
- **Examples** have one folder each in `examples/`: a script, a `README.md`, a small test and the figures. Copy
  `examples/circular_times/` to start: the script has the options `--quick` and `--out`, and `pytest examples/NAME` runs it
  with them. The README becomes a page of this website. Name the methods you use and cite their papers under the heading
  `## Methods and papers`. Add the folder to the table of `examples/README.md`, to `docs/_ext/example_gallery.py` (its place in
  the gallery; the website does not build without it) and to `scripts/make_thumbnails.py`, and run
  `python scripts/make_thumbnails.py NAME` for the picture (it needs Pillow).

To see your changes, build the website and open `docs/_build/html/index.html`:

```bash
sphinx-build -W -b html docs docs/_build/html
```

Everyone who takes part agrees to the
[Code of Conduct](https://github.com/sliced-transport/python-sliced-transport/blob/main/CODE_OF_CONDUCT.md). PST has the MIT license, and
contributions are released under it.
