# PST for AI agents

PST (`sliced-transport`, imported as `sliced_transport`) computes exact one-dimensional optimal transport and sliced
optimal transport with NumPy, PyTorch or JAX. This file is a short reference for AI agents that write code with PST or change it.
It is also served at `https://sliced-transport.github.io/python-sliced-transport/llms.txt`.

- Install: `pip install sliced-transport`. Only NumPy and SciPy are required. PyTorch and JAX are optional.
- Python 3.10 or newer. MIT license.

## Start here

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(500, 3)), rng.normal(size=(400, 3)) + 1      # one point per row
a = np.full(500, 1 / 500)                                            # optional weights, one per point

distance = st.sliced_wasserstein(X, Y, rng=0)                        # SW_2, 100 random directions
weighted = st.sliced_wasserstein(X, Y, a, p=1, n_projections=200, rng=0)
```

## Conventions

- **Arrays.** Points are rows: `X` is `(n, d)` and `Y` is `(m, d)`. Weights `a` `(n,)` and `b` `(m,)` are the third and fourth
  arguments, uniform by default. They are nonnegative and have the same sum, for example 1 (on a GPU checked only after `st.check_values(True)`). The core distances also accept batches `(..., n, d)` and return an array `(...)`.
- **Backend.** The output has the library, precision and device of the inputs. Don't mix libraries in one call.
- **Projections.** A projection function (`projection=`) has a projection parameter (`theta=`): for `st.Linear()`, the inner product and
  a direction, so `theta` is `(L, d)` with rows of norm 1 (not checked). The other projections have other parameters, such as
  great circles or matrices.
- **Randomness.** `rng` is `None`, an integer, a generator, or a JAX key. An integer gives the same projection parameters at every call.
  In a training loop, create one generator and pass the same object at every step, so that the directions change.
- **Values.** Functions named after a distance return the distance, with its root. Most take `p`, 2 by default;
  `optimal_sliced_wasserstein`, `fast_sliced_wasserstein`, `sketch_sliced_wasserstein`, `spherical_sliced_wasserstein_uniform`,
  `sliced_multimarginal_wasserstein` and the Gromov-Wasserstein functions have no `p`. `st.sliced_cost` takes
  `cost` and returns the cost **without** a root: with the default `cost=2` it is the squared distance. The partial and unbalanced
  functions, `lifted_sliced_ot` and `sliced_regularized_ot` also return a cost without a root. `linear_spherical_sliced_ot` returns a distance.
- **Plans.** `sliced_plan`, `sliced_reference_plan` and `stream_sliced_plan` return a plan. `lifted_sliced_ot`, `lifted_partial_ot`, `lifted_unbalanced_ot` and `lifted_gromov_wasserstein`
  return `value, plan`. `solve_line` and `solve_circle` return a result with fields. The others return the value, or `value, plan` with
  `return_plan=True`.
- **Options are keyword-only:** `projection=`, `n_projections=`, `reduce=`, `sampler=`, `theta=`, `rng=`, `ground_cost=`.

## Build a distance from pieces

projection → 1D solver (optional) → sliced or lifted → reducer

```python
sliced = st.Sliced(st.Linear(), st.Mean(), p=2, n_projections=100)
distance = sliced(X, Y, rng=0)                                       # the same as st.sliced_wasserstein

lifted = st.Lifted(st.Linear(), st.Min(), "euclidean")               # Min-SWGG
distance, plan = lifted(X, Y, rng=0, return_plan=True)
P = plan.to_dense()                                                  # (n, m); sparse: plan.coalesce(), then .i, .j, .w
```

| Piece | Choices |
|---|---|
| Projection | `st.Linear()`, `st.SphereToCircle()`, and in `st.projections`: `Convolution`, `Circular`, `Mahalanobis`, `Stereographic`, `Lorentz`, `Poincare`, `SPDLogEuclidean`, `HierarchicalHybrid` and others |
| Reducer | `st.Mean()`, `st.Max()`, `st.Min()`, `st.Softmax()`, `st.Softmin(temperature)`, `st.SmallestK(k)` |
| Ground cost (lifted only) | `"euclidean"`, `"sphere_geodesic"`, a distance of `st.lifted`, or a function `c(x, y)` of paired rows, already to the power `p` (`p=1` for a plain distance) |
| 1D cost | `p=`, or `cost=h` with a convex function h (checked on the CPU only), or `cost=st.Orlicz(phi)` |
| 1D solver | `solver=st.PartialLineSolver(n_matched=k)`, `solver=st.UnbalancedLineSolver(reg_m=r)` |
| Quantile estimator | `quantile=st.TrimmedQuantile(0.05)`, `st.KernelQuantile()`, `st.SplineQuantile()`, `st.LinearQuantile()` |

## Which function?

| Task | Call |
|---|---|
| Distance between two point clouds | `st.sliced_wasserstein(X, Y)` |
| Choose the number of projections from an error | `n_projections="auto"` (5% relative error) or `st.AutoProjections(rtol=0.02)`; to know the number, `st.estimate_n_projections(X, Y, p=2, rtol=0.02).n_projections` |
| Distance with optimized directions | `st.optimal_sliced_wasserstein(X, Y)` (OSW), `st.max_sliced_wasserstein(X, Y)` |
| The direction where they differ most | `st.optimize_slices(X, Y, constraint="sphere").theta[0]` (without `constraint`: the d directions of OSW) |
| Transport plan between the points | `distance, plan = st.min_swgg(X, Y, return_plan=True)` (one direction, few pairs) or `st.sliced_plan(X, Y).coalesce()` (average over the directions) |
| Plans of many similar pairs, learned once | `st.LearnedSlicer().fit([(X, Y)]).plan(X, Y)` (PyTorch) |
| Dense plan between the sliced and the exact one | `st.sliced_regularized_ot(X, Y, eps=0.5, return_plan=True)` (SROT) |
| Cost of matching only some of the points | `st.sliced_partial_ot(X, Y, n_matched=300)` |
| The pairs of a partial matching | `value, plan = st.lifted_partial_ot(X, Y, n_matched=300)` |
| Ignore a few bad rows | `st.sliced_wasserstein(X, Y, quantile=st.TrimmedQuantile(0.1))` |
| Outliers, different total masses | `st.unbalanced_sliced_ot(X, Y, reg_m=1.0)`; with a plan, `value, plan = st.lifted_unbalanced_ot(X, Y, reg_m=1.0)` |
| Clouds in different dimensions | `st.sliced_gromov_wasserstein(X, Y[:, :2])` |
| Points on the unit sphere (rows of norm 1) | `st.spherical_sliced_wasserstein(X, Y)` (a great circle has length 1) |
| Images `(n, channels, height, width)` | `st.convolution_sliced_wasserstein(images1, images2)` |
| How far apart several clouds are, in one number | `st.sliced_multimarginal_wasserstein([X, Y])` |
| Average of several clouds | `st.sliced_wasserstein_barycenter([X, Y])` |
| A map that also applies to new points (IDT) | `st.SliceMatchingMap().fit(X, Y).transform(Z)` |
| Many clouds: distances, vectors | `st.pairwise_sliced_wasserstein(Xs)`, `st.sliced_wasserstein_embedding(Xs)` |
| Kernel exp(-gamma SW²) of many clouds, then with a new one | `st.sliced_wasserstein_kernel(Xs, gamma=1.0, rng=0)`, `st.sliced_wasserstein_kernel([Z], Xs, gamma=1.0, rng=0)`; set `gamma` near 1 / median of SW² |
| Small summaries of large clouds, with error bounds | `st.sketch_sliced_wasserstein(st.sliced_sketch(X, rng=0), st.sliced_sketch(Y, rng=0), return_bounds=True)` |
| Data on several machines, or Gaussian mixtures | `st.cdf_sliced_wasserstein(X, Y)`, also between two `CDFStream(d, radius)` summaries (`twin()`, `update`, `merge`) or mixtures |
| Quick approximation in high dimension | `st.fast_sliced_wasserstein(X, Y)` |
| Data in batches that are not stored | `st.SlicedStream(d)` and its `twin()`, `update`, then `st.stream_sliced_wasserstein(mu, nu)` |
| One-dimensional optimal transport | `st.solve_line(u, v)`, `st.solve_circle(u, v)` (angles divided by 2π, in [0, 1)) |

## Common tasks

Two streams, which must share their directions:

```python
mu = st.SlicedStream(3, rng=0)
nu = mu.twin()                                                       # empty, with the same directions
for batch in np.array_split(X, 5):
    mu.update(batch)
for batch in np.array_split(Y, 4):
    nu.update(batch)
distance = st.stream_sliced_wasserstein(mu, nu)
```

A training loss in PyTorch:

```python
import torch

x = torch.randn(256, 2, requires_grad=True)
target = torch.randn(256, 2) + 3
generator = torch.Generator().manual_seed(0)                         # one generator for the whole loop
optimizer = torch.optim.Adam([x], lr=0.1)
for _ in range(20):
    optimizer.zero_grad()
    loss = st.sliced_cost(x, target, rng=generator)                  # squared distance: no root
    loss.backward()
    optimizer.step()
```

One-dimensional transport with its plan:

```python
result = st.solve_line(X[:, 0], Y[:, 0], return_plan=True)
result.cost                                                          # the squared W_2
result.plan.to_dense()                                               # (500, 400)
```

## Mistakes to avoid

- **Different directions in a comparison.** To rank several distances, give all of them the same integer `rng` or the same `theta`.
- **An integer `rng` in a training loop.** It repeats the same directions at every step. Pass a generator, with another seed than
  the data.
- **`st.Sliced(st.Linear(), st.Min())` is not Min-SWGG.** Min-SWGG is `st.Lifted(st.Linear(), st.Min(), "euclidean")`.
- **Points off the sphere.** Spherical functions need rows of norm 1.
- **NaN.** Missing values raise an error on the CPU, but on a GPU only after `st.check_values(True)`, and never inside `jax.jit`. Remove or fill them first.
- **Images in `st.sliced_wasserstein`.** Four axes are read as batches of clouds. Pass `x.reshape(n, -1)`, or use
  `st.convolution_sliced_wasserstein`.
- **Exact marginals from an estimator.** A plan built with `quantile=` or from streams has only approximately the weights of the points.
- **Combinations that don't exist.** Quantile estimators, Orlicz norms and unbalanced OT work on the line, not on the circle. PST
  raises an error; don't work around it.
- **Out of memory with many projections.** Pass `chunk_size=100`: the result is the same. In JAX, put the call inside `jax.jit`. It works for distances, plans, pairwise
  distances, kernels and embeddings.
- **Large dense plans.** `to_dense()` needs `n * m` numbers. Use the sparse form after `plan.coalesce()`: before it, the entries
  of `st.sliced_plan` can repeat a pair or have weight 0. `st.sliced_barycentric(X, Y)` gives, for each row of X, the mean of the
  points of Y matched to it. It is not a transport map.

## Look things up

- Signatures and options: `help(st.sliced_cost)`. Every public name has a docstring with shapes and references.
- [Which method should I use?](https://sliced-transport.github.io/python-sliced-transport/user_guide/choose.html): every method and its function.
- [Build a distance or a plan](https://sliced-transport.github.io/python-sliced-transport/user_guide/workflow.html): all the choices.
- [API reference](https://sliced-transport.github.io/python-sliced-transport/api.html): every public name.
- [Examples](https://sliced-transport.github.io/python-sliced-transport/examples/index.html): complete applications with results.
- [How to cite](https://sliced-transport.github.io/python-sliced-transport/citing.html): cite PST and the paper of each method you use.

## Change the library

Read `CONTRIBUTING.md` first. `docs/code_map.md` links every feature to its source, tests, guide and examples, and
`python scripts/make_code_map.py --find NAME` finds a name. `docs/design.md` explains the structure.

```bash
pip install -e ".[dev]"
pytest tests/test_line.py           # the tests of one module
ruff check .                        # style, line length 120
python scripts/make_code_map.py     # after adding a file or a public name
```

- Write an algorithm once in `src/sliced_transport/`, with the operations of `sliced_transport.backends`. Don't import NumPy,
  PyTorch or JAX functions into it for work on the arrays.
- Test a new feature in every backend and against [POT](https://pythonot.github.io/) or an exact solution. Test its gradient.
- Add a public name to `__init__.py`, to `docs/api.rst` and to a guide page, with the reference of its paper.
- A combination that has no correct solver must raise a clear error.
- Write no comments in the code. Put a needed reason in the docstring, or under "Numerical details" in `docs/design.md`.
