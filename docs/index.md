# PST: Python Sliced Transport

[![Tests](https://github.com/sliced-transport/python-sliced-transport/actions/workflows/tests.yml/badge.svg)](https://github.com/sliced-transport/python-sliced-transport/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/sliced-transport.svg)](https://pypi.org/project/sliced-transport/)
[![Python](https://img.shields.io/pypi/pyversions/sliced-transport.svg)](https://pypi.org/project/sliced-transport/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/sliced-transport/python-sliced-transport/blob/main/LICENSE)

Distances and matchings between point clouds, images, mixtures and data streams, by sliced optimal transport. PST works
with **NumPy**, **PyTorch** and **JAX**.

A point cloud is an array with one point per row. The Wasserstein distance is the smallest average cost of moving one cloud
onto the other. The sliced distance averages it over random 1D projections.

```{image} _static/sliced_wasserstein.gif
:alt: Animation: a direction turns, the points of two clouds are projected on it and matched in order, and the squared distances are averaged
:width: 100%
```

```bash
pip install sliced-transport
```

MIT license. Python 3.10 or newer.

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(500, 3)), rng.normal(size=(400, 3)) + 2  # two point clouds

st.sliced_wasserstein(X, Y, rng=0)                               # a distance
st.Sliced(st.Linear(), st.Mean())(X, Y, rng=0)                   # the same, built by you
st.max_sliced_wasserstein(X, Y)                                  # with the best direction found
distance, plan = st.min_swgg(X, Y, rng=0, return_plan=True)      # and a matching
```

## Simple usage

One-dimensional optimal transport only needs a sort, so most distances and plans take three choices, and an optional fourth:

1. **Projection** for your data: linear, sphere, hyperbolic space, covariance matrices, images and more.
2. **Reducer** to combine the projections: mean, max, min, softmax and more.
3. **Version**: `Sliced`, or `Lifted` (match the points with their 1D order, then pay the cost in the original space), which also gives a transport plan.
4. **Optional, the 1D solver**: standard, partial or unbalanced transport, or another quantile estimator.

```{image} _static/workflow.svg
:alt: Two clouds are projected, each projection is solved in one dimension, and the sliced or lifted results are reduced to a distance; the lifted version also gives a transport plan
:width: 100%
```

The usual distances are already made of these pieces: SW, energy-based SW, spherical SW, Min-SWGG, expected sliced
transport and others. [See the distances](user_guide/distances.md), [the plans](user_guide/plans.md), or [all the methods](user_guide/choose.md).

## Fast, with little memory

- **One sort per cloud**: many clouds are sorted once each, not once per pair. The plan of one projection has at most $n + m$ entries.
- **Chunks**: `chunk_size=100` gives the same result up to rounding; on a GPU, SW used 0.12 GB instead of 1.77 GB in about the same time.
- **Training**: `loss.backward()` with `chunk_size` took 0.16 GB instead of 2.09 GB, and twice the time. See [Save time and memory](user_guide/efficiency.md).

## Find what you need

| I want to | Page | Example |
|---|---|---|
| compute a first distance | [Quickstart](quickstart.md) | [A first distance](examples/basic_distance.md) |
| test if two samples have the same distribution | [Two-sample tests](examples/two_sample_test.md) | [Drift in a table](examples/tabular_drift.md) |
| choose a method | [Which method should I use?](user_guide/choose.md) | [Compare two datasets](examples/basic_distance.md) |
| combine the pieces yourself | [Build a distance or a plan](user_guide/workflow.md) | [Gradient flows](examples/gradient_flow.md) |
| compare images, unit vectors, matrices or Gaussian mixtures | [Projections](user_guide/projections.md) | [Images](examples/image_convolution.md) |
| match the points of two clouds | [Transport plans](user_guide/plans.md) | [Matchings](examples/matching_2d.md) |
| average several point clouds | [Sliced barycenters](user_guide/barycenters.md) | [Shapes](examples/barycenters_interpolation.md) |
| move a cloud onto another, and new points too | [Iterative distribution transfer](user_guide/transfer.md) | [Color transfer](examples/color_transfer.md), [batch effect](examples/batch_effect.md) |
| train a model, use a GPU | [PyTorch, JAX and GPU](user_guide/backends.md) | [Digit generator](examples/sw_generative.md) |
| use many points or projections, with little memory | [Save time and memory](user_guide/efficiency.md) | [Benchmarks](benchmarks.md) |
| use partial or unbalanced OT, for outliers or missing parts | [Sliced partial and unbalanced OT](user_guide/unbalanced.md) | [Partial matching](examples/partial_matching.md) |
| use Gromov-Wasserstein, for clouds of different dimensions | [Sliced Gromov-Wasserstein](user_guide/gromov.md) | [Different spaces](examples/gromov_spaces.md) |
| find the directions where two samples differ | [Optimizing the slicing measure](user_guide/optimal.md) | [Changed directions](examples/changed_directions.md) |
| get closer to the optimal plan | [Sliced-regularized OT](user_guide/regularized.md) | [Plans side by side](examples/matching_2d.md) |
| compare many measures at once | [Sliced kernels and embeddings](user_guide/kernels.md) | [Recognize 3D objects](examples/distribution_classification.md) |
| compare data that arrive in batches, or on several machines | [Stream-SW](user_guide/streaming.md), [distribution functions](user_guide/streaming_cdf.md) | [Two streams](examples/streaming.md) |
| solve a 1D problem | [On the line](user_guide/line.md), [on the circle](user_guide/circle.md) | [Times of day](examples/circular_times.md) |
| choose the number of projections | [How many projections?](user_guide/accuracy.md) | [Reach a target error](examples/projection_accuracy.md) |
| reuse one training for many similar pairs | [Learned slicers](user_guide/learned.md), [amortized OT](user_guide/amortized.md) | [A learned slicer](examples/learned_slicer.md) |

To cite the library and the methods, see [How to cite](citing.md).

For the methods and their applications, read the tutorial
[*An Introduction to Sliced Optimal Transport: Foundations, Advances, Extensions, and Applications*](https://www.emerald.com/ftcgv/article/17/3-4/171/1338199/An-introduction-to-sliced-optimal-transport)
(K. Nguyen, 2025).

## What PST adds

We did not find these features in POT 0.9.7, OTT 0.6.0 or GeomLoss 0.3.1 (December 2026). Each page cites the papers of its methods.

- **[Optimized sliced plans](user_guide/plans.md)**: the cheapest plan improved by descent, `st.min_swgg(X, Y, n_steps=50)`.
- **[Sliced partial OT](user_guide/unbalanced.md)** and **[sliced Gromov-Wasserstein](user_guide/gromov.md)**: `st.sliced_partial_ot`,
  `st.sliced_gromov_wasserstein`.
- **[Other data](user_guide/projections.md)**: hyperbolic points, covariance matrices, images, Gaussian mixtures.
- **[Learned slicers](user_guide/learned.md)**: plans of new pairs without training, `st.LearnedSlicer`.
- **[Optimizing the slicing measure](user_guide/optimal.md)**: best directions and weights, `st.optimize_slices`.
- **[Plans from estimated distribution functions](user_guide/streaming.md)**: also between streams, `st.stream_sliced_plan`.
- **[Amortized OT from sliced potentials](user_guide/amortized.md)**: predicted entropic plans, `st.AmortizedOT`.

## Examples

Start with [basic usage](examples/basic_usage.md): a first distance, a first plan and a first training loss. These are complete applications,
with the results, the figures and the full script.

::::{container} gallery

:::{figure} /_static/gallery/gradient_flow.png
:alt:

[Gradient flows](examples/gradient_flow.md)
:::

:::{figure} /_static/gallery/color_transfer.png
:alt:

[Color transfer](examples/color_transfer.md)
:::

:::{figure} /_static/gallery/matching_2d.png
:alt:

[Matchings and plans](examples/matching_2d.md)
:::

:::{figure} /_static/gallery/barycenters_interpolation.png
:alt:

[Barycenters](examples/barycenters_interpolation.md)
:::

:::{figure} /_static/gallery/optimized_slicing.png
:alt:

[Optimized projections](examples/optimized_slicing.md)
:::

:::{figure} /_static/gallery/sw_generative.png
:alt:

[Generative models](examples/sw_generative.md)
:::

:::{figure} /_static/gallery/two_sample_test.png
:alt:

[Two-sample tests](examples/two_sample_test.md)
:::

:::{figure} /_static/gallery/streaming.png
:alt:

[Data streams](examples/streaming.md)
:::

:::{figure} /_static/gallery/partial_matching.png
:alt:

[Partial matching](examples/partial_matching.md)
:::

:::{figure} /_static/gallery/gromov_spaces.png
:alt:

[Different spaces](examples/gromov_spaces.md)
:::

:::{figure} /_static/gallery/spherical_density_fitting.png
:alt:

[Spherical data](examples/spherical_density_fitting.md)
:::

:::{figure} /_static/gallery/distribution_classification.png
:alt:

[Recognize 3D objects](examples/distribution_classification.md)
:::
::::

[All the examples](examples/index.md), by task and by method. To learn the library step by step, open the
[notebooks](tutorials/index.md).

```{include} ../README.md
:start-after: <!-- acknowledgments -->
:end-before: <!-- end acknowledgments -->
```

```{toctree}
:maxdepth: 2
:caption: Start here
:hidden:

Install <installation>
quickstart
Choose a method <user_guide/choose>
user_guide/workflow
```

```{toctree}
:maxdepth: 2
:caption: Distances
:hidden:

Sliced Wasserstein distances <user_guide/distances>
Sliced partial and unbalanced OT <user_guide/unbalanced>
Sliced Gromov-Wasserstein <user_guide/gromov>
Sliced Orlicz-Wasserstein <user_guide/orlicz>
Gaussian mixtures <user_guide/mixtures>
```

```{toctree}
:maxdepth: 2
:caption: Plans and maps
:hidden:

Transport plans <user_guide/plans>
Iterative distribution transfer <user_guide/transfer>
Sliced-regularized OT <user_guide/regularized>
Learned slicers <user_guide/learned>
Amortized OT <user_guide/amortized>
```

```{toctree}
:maxdepth: 2
:caption: Many measures
:hidden:

Sliced barycenters <user_guide/barycenters>
Sliced multi-marginal OT <user_guide/multimarginal>
Sliced kernels and embeddings <user_guide/kernels>
```

```{toctree}
:maxdepth: 2
:caption: Streaming sliced OT
:hidden:

With quantile sketches (Stream-SW) <user_guide/streaming>
With distribution functions <user_guide/streaming_cdf>
```

```{toctree}
:maxdepth: 2
:caption: Settings
:hidden:

Choose a projection <user_guide/projections>
Choose the number of projections <user_guide/accuracy>
Quasi-Monte Carlo directions <user_guide/qmc>
Optimizing the slicing measure <user_guide/optimal>
Use PyTorch, JAX and GPU <user_guide/backends>
Save time and memory <user_guide/efficiency>
```

```{toctree}
:maxdepth: 2
:caption: 1D transport
:hidden:

On the line <user_guide/line>
On the circle <user_guide/circle>
```

```{toctree}
:maxdepth: 3
:caption: Examples
:hidden:

examples/index
Notebooks <tutorials/index>
```

```{toctree}
:maxdepth: 2
:caption: Reference
:hidden:

api
Notation <user_guide/notation>
All options of sliced_cost <user_guide/sliced>
Write your own cost or projection <user_guide/extending>
How to cite <citing>
Differences from the papers <differences>
```

```{toctree}
:maxdepth: 2
:caption: Project
:hidden:

contribute
benchmarks
design
Find your way in the code <code_map>
changelog
privacy
GitHub <https://github.com/sliced-transport/python-sliced-transport>
Author's website <https://khainb.com/>
```
