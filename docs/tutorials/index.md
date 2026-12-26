# Tutorials

These notebooks teach the library, one topic each. They run on a CPU with fixed seeds, and the pages show the stored outputs.
Those of the notebooks on backends and on quasi-Monte Carlo directions also use a GPU.
Download a notebook with the button at the top of its page, or open it from `docs/tutorials/` in a copy of the repository.

Start with the [quickstart](01_quickstart.ipynb). Then pick the topic you need. Short scripts and complete applications are in
the [examples gallery](../examples/index.md).

For the methods and their applications, read the tutorial
[*An Introduction to Sliced Optimal Transport: Foundations, Advances, Extensions, and Applications*](https://www.emerald.com/ftcgv/article/17/3-4/171/1338199/An-introduction-to-sliced-optimal-transport)
(K. Nguyen, Foundations and Trends in Computer Graphics and Vision, 17(3-4), 2025).

## First steps

| Notebook | What it covers |
|---|---|
| [Quickstart](01_quickstart.ipynb) | A first distance, a first plan, the gradient, and a small gradient flow. |

## One dimension

| Notebook | What it covers |
|---|---|
| [Optimal transport on the line](02_one_dimensional_ot.ipynb) | `solve_line`: cost, plan, quantiles, weights, any convex cost, many problems in one call. |
| [Optimal transport on the circle and the sphere](03_circle_ot.ipynb) | `solve_circle`: cost, shift, plan, distance to the uniform measure. Then the sliced distances on the sphere. |

## Build a distance or a plan

| Notebook | What it covers |
|---|---|
| [Projection, reducer, version and cost](04_sliced_wasserstein.ipynb) | `st.Sliced` and `st.Lifted`, the 1D cost, the number of projections, and sliced plans. |
| [Backends and autodiff](05_backends_and_autodiff.ipynb) | NumPy, PyTorch and JAX, gradients, `jit` and `vmap`, batches of clouds, less memory, reproducible runs. |
| [Sliced-regularized OT](06_sliced_regularized_ot.ipynb) | SROT: from the sliced plan towards the exact plan, the sparse version, and a gradient flow. |

## Optimizing the slicing measure

| Notebook | What it covers |
|---|---|
| [Optimize the projections](07_optimized_slices.ipynb) | Find the projections that show the largest difference, read them, and use them on new samples. |

## Quasi-Monte Carlo

| Notebook | What it covers |
|---|---|
| [Quasi-Monte Carlo directions](08_qmc.ipynb) | Evenly spread directions, their error next to random ones, randomized sets, and great circles for the sphere. |

## Many measures

| Notebook | What it covers |
|---|---|
| [Many measures](09_many_distributions.ipynb) | Pairwise distances, a kernel and an embedding for a set of clouds, and one number for a group. |

## Quantile estimators and streaming

| Notebook | What it covers |
|---|---|
| [Quantile estimators and streams](10_quantiles_and_streams.ipynb) | Trimmed and smoothed quantile functions, and streams of points, with distances and plans. |

## Run them on your computer

Install the package with the optional backends and the packages of the notebooks
(`pip install -e ".[all]" pot matplotlib jupyter` in a copy of the repository), then open the notebooks in Jupyter.

```{toctree}
:hidden:
:maxdepth: 1
:caption: First steps

01_quickstart
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: One dimension

02_one_dimensional_ot
03_circle_ot
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Build a distance or a plan

04_sliced_wasserstein
05_backends_and_autodiff
06_sliced_regularized_ot
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Optimizing the slicing measure

07_optimized_slices
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Quasi-Monte Carlo

08_qmc
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Many measures

09_many_distributions
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Quantile estimators and streaming

10_quantiles_and_streams
```
