# Build a distance or a plan

Sliced transport projects two point clouds to a line, solves the 1D problem by sorting, and repeats this for many random
projections. A *cloud* is an array with one point per row. The result is a distance, a transport plan, or both. You choose
three pieces, and a fourth one if you need it:

1. **Projection function**: how a point becomes a number. Its *projection parameter* `theta` is drawn at random, or yours.
2. **Reducer**: how the results of the projections are combined.
3. **Version**: `Sliced`, or `Lifted`, which matches the points with their 1D order, then pays the cost in the original space.
4. **Optional, the 1D solver**: standard transport by default, or partial or unbalanced transport, or another quantile estimator.

```{image} ../_static/workflow.svg
:alt: Two clouds are projected, each projection is solved in one dimension, and the sliced or lifted results are reduced to a distance; the lifted version also gives a transport plan
:width: 100%
```

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(500, 3)), rng.normal(size=(400, 3)) + 2

sw = st.Sliced(st.Linear(), st.Mean())                       # sliced version
sw(X, Y, rng=0)

lifted = st.Lifted(st.Linear(), st.Min(), "euclidean")       # lifted version, with a ground cost
distance, plan = lifted(X, Y, rng=0, return_plan=True)
```

The same calls work with PyTorch tensors and JAX arrays. The usual combinations already have a name: see
[the ready-made distances](choose.md#ready-made-distances).

The *projection function* maps a point to a number, such as the inner product $\langle\theta, x\rangle$ of `st.Linear()`. Its
*projection parameter* `theta` is what is drawn at random ([the list](projections.md#the-function-and-the-parameter-of-each-projection));
for the linear projection it is a *direction*, a unit vector. One function with one parameter is a *projection*, or *slice*, and
the distribution of `theta` is the *slicing measure*.

## 1. Pick a projection

| Your data | Projection |
|---|---|
| Vectors | `st.Linear()` [^rabin2011wasserstein] [^bonneel2015sliced] |
| Vectors, nonlinear projection | `st.projections.Circular(r)` [^kolouri2019generalized] |
| Vectors, with a metric A | `st.projections.Mahalanobis(A)` [^bonet2025hadamard] |
| Unit vectors | `st.SphereToCircle()` [^bonet2023spherical], `st.projections.Stereographic()` [^tran2024stereographic] |
| Hyperbolic space | `st.projections.Poincare()`, `st.projections.Lorentz()` [^bonet2025hadamard] |
| Covariance matrices | `st.projections.SPDLogEuclidean()` and others [^bonet2025hadamard] |
| Images, `(n, c, h, w)` or `(n, h, w)` | `st.projections.Convolution()` [^nguyen2022revisiting] |
| Several components, such as positions and normals | `st.projections.HierarchicalHybrid([...])` [^nguyen2024hierarchical] |

What each one needs, with code: {doc}`projections`.

## 2. Pick a reducer

| Reducer | Effect |
|---|---|
| `st.Mean()` | average of the projections, the usual choice |
| `st.Max()` [^deshpande2019max] | the sampled projection where the clouds differ most |
| `st.Softmax()` [^nguyen2023energy] | average that favors the projections where the clouds differ |
| `st.Min()` [^mahey2023fast] | the cheapest projection; used with the lifted version |
| `st.Softmin(t)` [^liu2025expected], `st.SmallestK(k)` | average that favors, or keeps only, the cheap projections |

`st.Softmax(t)` and `st.Softmin(t)` give the projection $l$ a weight proportional to $e^{c_l / t}$ and $e^{-c_l / t}$, where $c_l$ is its
cost ($\mathrm{W}_p^p$, without the root). The temperature `t` is in the units of the costs. The mean cost of a projection is a good
choice (in `st.expected_sliced_transport`, `tau` is `1 / t`):

```python
t = float(st.sliced_cost(X, Y, rng=0))                            # mean cost of the projections
st.Sliced(st.Linear(), st.Softmax(t))(X, Y, rng=0)
```

## 3. Sliced or lifted?

- **`st.Sliced(projection, reducer)`** compares the projected points. It is the fast choice for a loss or a statistic.
- **`st.Lifted(projection, reducer, ground_cost)`** matches the original points with each projection, and pays a ground cost in
  the original space. It also gives a transport plan, and its value is an upper bound of the optimal transport distance, unless
  step 4 changes the weights of the points.

The ground cost says how far a point of `X` is from a point of `Y`: `"euclidean"`, `"sphere_geodesic"`, one of the
distances of `st.lifted` ({doc}`projections`), or your own function `c(x, y)`. It must be a distance to the power `p`.

```{note}
`st.Sliced(st.Linear(), st.Min())` is not Min-SWGG: it returns the smallest cost of the *projected* points. Min-SWGG is
the lifted version.
```

## 4. Optional: pick the 1D solver

| You want | Option | Version | Guide |
|---|---|---|---|
| to match only some of the points | `solver=st.PartialLineSolver(n_matched=100)` | both | {doc}`Partial OT <unbalanced>` |
| to let the masses differ, for outliers | `solver=st.UnbalancedLineSolver(reg_m=1.0)` | both | {doc}`Unbalanced OT <unbalanced>` |
| to ignore the extreme levels | `quantile=st.TrimmedQuantile(0.05)` | both | {doc}`Quantile estimators <line>` |
| smoother quantile functions | `quantile=st.KernelQuantile()`, `st.SplineQuantile()`, `st.LinearQuantile()` | both | {doc}`Quantile estimators <line>` |

```python
st.Sliced(st.Linear(), st.Mean(), solver=st.PartialLineSolver(n_matched=100))(X, Y, rng=0)
st.Sliced(st.Linear(), st.Mean(), quantile=st.TrimmedQuantile(0.05))(X, Y, rng=0)

lifted = st.Lifted(st.Linear(), st.Min(), "euclidean", solver=st.UnbalancedLineSolver(reg_m=1.0))
distance, plan = lifted(X, Y, rng=0, return_plan=True)
```

### Choose the 1D cost

On every projection, moving a point from $u$ to $v$ costs $h(u - v)$, with $h(z) = |z|^p$ and $p = 2$ by default:

| You want | Option | The value is |
|---|---|---|
| another power, at least 1 | `p=1` | the distance, with the root $1/p$ |
| your own convex function | `cost=lambda z: abs(z) + z**2` | the reduced cost, without a root |
| an Orlicz norm, such as Huber | `cost=st.Orlicz(st.costs.HuberN(1.0))` | the reduced norm, see {doc}`Sliced Orlicz-Wasserstein <orlicz>` |

```python
st.Sliced(st.Linear(), st.Mean(), p=1)(X, Y, rng=0)
st.Sliced(st.Linear(), st.Mean(), cost=lambda z: abs(z) + z**2)(X, Y, rng=0)
st.Sliced(st.Linear(), st.Mean(), cost=st.Orlicz(st.costs.HuberN(1.0)))(X, Y, rng=0)
```

$h$ must be convex, because the points are matched in order ([ground costs on the line](line.md#ground-costs)). It compares two
projected points, and is not the ground cost $c(x, y)$ of the lifted version ([details](#details)).

## Which values have a root?

| Function | Returns |
|---|---|
| functions named after a distance, such as `st.sliced_wasserstein`, `st.min_swgg`, `st.linear_spherical_sliced_ot` | the distance, with the p-th root taken |
| `st.Sliced` and `st.Lifted` with `p` | the root `1/p`, also with the solvers of step 4 |
| `st.sliced_cost` | the cost without a root: with the default `cost=2`, the squared distance |
| the partial and unbalanced functions, `st.lifted_sliced_ot`, `st.sliced_regularized_ot`, `st.gmm.lifted_sliced_mixture_transport` | the cost, without a root |

For example, `st.Sliced` with `st.PartialLineSolver(n_matched=100)` gives the square root of
`st.sliced_partial_ot(X, Y, n_matched=100, rng=0)`.

## Shared arguments

`a`, `b` are weights (uniform if omitted), `p` is the exponent (2), `n_projections` the number of projections (100, or `"auto"`),
`rng` the seed, and `theta` your own projection parameters. See [the details](#details). For the cost of every projection, batches of
clouds or less memory, see {doc}`sliced`; to write a new projection, reducer or ground cost, see {doc}`extending`.

Notebook: [Projection, reducer, version and cost](../tutorials/04_sliced_wasserstein.ipynb).

## Details

**Arguments.**

- Weights: `st.sliced_wasserstein(X, Y, a, b)`. They must be nonnegative with the same total, e.g. both sum to 1; only the
  unbalanced functions accept different totals. This is checked on the CPU, and on a GPU after `st.check_values(True)`.
- The pairwise, kernel, embedding, multi-marginal, Gromov (except `solve_gromov_line`) and streaming functions, the sketches,
  `fast_sliced_wasserstein`, `cdf_sliced_wasserstein`, `spherical_sliced_wasserstein_uniform`, the potentials, the
  barycenter, `SliceMatchingMap` and `vertical_sliced_wasserstein` (for `a` and `b`) divide the weights by their total. The
  Orlicz functions need equal totals, and their value does not depend on this total.
- The value has the dtype and the device of `X`: with `X` in float32, `Y` is converted to float32.
- `n_projections` is 100 by default, except `cdf_sliced_wasserstein` (1000), the sliced-regularized functions (50) and
  `optimal_sliced_wasserstein` (the dimension). `"auto"` reaches a target error ({doc}`accuracy`).
- `rng`: JAX needs a key, `rng=jax.random.key(0)`, or an integer for fixed projections. In a training loop, see
  [new projections at every step](backends.md#new-projections-at-every-training-step). `numpy.random.seed` has no effect.

**1D cost.**

- With `cost=st.Orlicz(phi)`, the value is the average of the Orlicz norms of the projections. This is
  `st.sliced_orlicz_wasserstein(X, Y, phi=phi, p=1)`. The default there is `p=2`, the root of the average squared norm.
- On the line, with a fixed ground cost, $h$ changes the sliced value and not the lifted one: the points are matched in order
  for every convex $h$, and the plan is then priced by the ground cost. $h$ can change the matching itself on the circle and with
  partial or unbalanced OT. In `st.sliced_plan` without a ground cost, it also changes the weights of the projections for reducers
  other than the mean.
- `p` also sets the exponent of the ground costs given by name, such as `"euclidean"`. With your own $h$, pass the ground cost as
  an object, such as `st.lifted.Euclidean(2)`.

## References

[^rabin2011wasserstein]: J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011.

[^bonneel2015sliced]: N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.

[^kolouri2019generalized]: S. Kolouri, K. Nadjahi, U. Simsekli, R. Badeau, G. K. Rohde. [Generalized Sliced Wasserstein Distances](https://arxiv.org/abs/1902.00434). NeurIPS 2019.

[^bonet2025hadamard]: C. Bonet, L. Drumetz, N. Courty. [Sliced-Wasserstein Distances and Flows on Cartan-Hadamard Manifolds](https://arxiv.org/abs/2403.06560). Journal of Machine Learning Research 26(32), 2025.

[^tran2024stereographic]: H. Tran, Y. Bai, A. Kothapalli, A. Shahbazi, X. Liu, R. Diaz Martin, S. Kolouri. [Stereographic Spherical Sliced Wasserstein Distances](https://arxiv.org/abs/2402.02345). ICML 2024.

[^bonet2023spherical]: C. Bonet, P. Berg, N. Courty, F. Septier, L. Drumetz, M.-T. Pham. [Spherical Sliced-Wasserstein](https://arxiv.org/abs/2206.08780). ICLR 2023.

[^nguyen2022revisiting]: K. Nguyen, N. Ho. [Revisiting Sliced Wasserstein on Images: From Vectorization to Convolution](https://arxiv.org/abs/2204.01188). NeurIPS 2022.

[^nguyen2024hierarchical]: K. Nguyen, N. Ho. [Hierarchical Hybrid Sliced Wasserstein: A Scalable Metric for Heterogeneous Joint Distributions](https://arxiv.org/abs/2404.15378). NeurIPS 2024.

[^deshpande2019max]: I. Deshpande, Y.-T. Hu, R. Sun, A. Pyrros, N. Siddiqui, S. Koyejo, Z. Zhao, D. Forsyth, A. Schwing. [Max-Sliced Wasserstein Distance and Its Use for GANs](https://arxiv.org/abs/1904.05877). CVPR 2019.

[^nguyen2023energy]: K. Nguyen, N. Ho. [Energy-Based Sliced Wasserstein Distance](https://arxiv.org/abs/2304.13586). NeurIPS 2023.

[^mahey2023fast]: G. Mahey, L. Chapel, G. Gasso, C. Bonet, N. Courty. [Fast Optimal Transport through Sliced Generalized Wasserstein Geodesics](https://arxiv.org/abs/2307.01770). NeurIPS 2023.

[^liu2025expected]: X. Liu, R. Díaz Martín, Y. Bai, A. Shahbazi, M. Thorpe, A. Aldroubi, S. Kolouri. [Expected Sliced Transport Plans](https://arxiv.org/abs/2410.12176). ICLR 2025.
