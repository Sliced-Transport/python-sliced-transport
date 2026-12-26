# Quickstart

```{index} ! point cloud
```

First [install PST](installation.md): `pip install sliced-transport`. A point cloud is an array with one
point per row. The Wasserstein distance is the smallest average cost of moving one cloud onto the other. The sliced distance
averages it over random 1D projections. Create two clouds:

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(500, 3)), rng.normal(size=(400, 3)) + 2
```

The clouds may have different sizes. NumPy arrays, PyTorch tensors and JAX arrays all work, and the result is of the same kind.

## Call a ready-made distance

```python
st.sliced_wasserstein(X, Y, n_projections=200, rng=0)             # 1.968, from 200 random directions
st.max_sliced_wasserstein(X, Y)                                   # 3.406, the most different direction
st.min_swgg(X, Y, rng=0)                                          # 3.903, the cheapest matching found
```

Each projection is a random direction: the points are put on its line, where transport is solved by sorting (the inner product is
the *projection function*, the direction its *projection parameter*, and [other data use others](user_guide/projections.md)).
`n_projections` is their number, and `rng` is the seed that draws them: the same seed gives the same value. For `p = 2`, PST also
uses the [exact difference of the means](user_guide/accuracy.md#the-mean-difference-is-computed-exactly), which reduces the random error.

The three distances (SW [^rabin2011wasserstein] [^bonneel2015sliced], Max-SW [^deshpande2019max] and Min-SWGG [^mahey2023fast]) measure
different things: see [which method should I use?](user_guide/choose.md) and
[Sliced Wasserstein distances](user_guide/distances.md).

If the points have weights, pass them after the points: `st.sliced_wasserstein(X, Y, a, b)`. They must be nonnegative, and `a` and `b` must have the
same sum, for example 1. On a GPU this is checked only after `st.check_values(True)`. The $p$-th power of the distance is proportional to this sum, so divide the weights by their sum to compare
distances.

## Compare two tables

A row is a point. Divide each column by its spread first, or the column with the largest numbers decides everything:

```python
old = np.column_stack([rng.normal(40, 10, 500), rng.normal(50_000, 8_000, 500)])          # age and income
new = np.column_stack([rng.normal(45, 10, 400), rng.normal(50_000, 8_000, 400)])          # five years older

scale = old.std(axis=0)
st.sliced_wasserstein(old / scale, new / scale, rng=0)                      # 0.41
st.sliced_wasserstein(old[:250] / scale, old[250:] / scale, rng=0)          # 0.22, from chance alone
```

The value is in standard deviations of the columns, and it is never exactly 0 for two samples. A
[permutation test](examples/two_sample_test.md) says if a difference is more than chance, and
[drift in a table](examples/tabular_drift.md) shows how to set an alarm and find the column. DataFrames work too, if the columns
are numbers, have no missing values and are in the same order.

## Or build your own

Pick a projection, a reducer, and the sliced or the lifted version. Lifted means: match the points with their 1D order, then pay
the cost in the original space.

```python
st.Sliced(st.Linear(), st.Softmax())(X, Y, rng=0)
st.Lifted(st.Linear(), st.Mean(), "euclidean")(X, Y, rng=0)       # lifted: needs a ground cost, the cost between two points
```

[Build a distance or a plan](user_guide/workflow.md) explains the choices, and the
[ready-made distances](user_guide/choose.md#ready-made-distances) already have a name. The two lines above are energy-based SW [^nguyen2023energy] and expected sliced
transport [^liu2025expected].

## Let PST choose the number of projections

```python
st.sliced_wasserstein(X, Y, n_projections="auto", rng=0)                             # 5% relative error
st.sliced_wasserstein(X, Y, n_projections=st.AutoProjections(rtol=0.02), rng=0)      # 2% relative error
```

PST adds projections until the estimated error is below the target; here both stop at the first batch. See
[how many projections?](user_guide/accuracy.md) for which distances allow it and for orthogonal directions.

## Get a transport plan

A plan says how much mass goes from each point of `X` to each point of `Y`. Lifted distances return it:

```python
distance, plan = st.min_swgg(X, Y, rng=0, return_plan=True)       # plan of the cheapest projection

plan.i, plan.j, plan.w           # mass w goes from X[i] to Y[j]
plan.to_dense()                  # the same as a (500, 400) matrix
plan.barycentric(Y)              # (500, 3): where each point of X goes, on average

lifted = st.Lifted(st.Linear(), st.Mean(), "euclidean")
distance, plan = lifted(X, Y, rng=0, return_plan=True)            # average plan of all the projections
```

More in [transport plans](user_guide/plans.md).

## Use it as a loss

```python
import torch

x = torch.randn(500, 3, requires_grad=True)
y = torch.randn(400, 3) + 2.0
st.sliced_cost(x, y).backward()                                   # SW_2 squared, without a root; x.grad: (500, 3)
```

`sliced_cost` has no root, which suits a training loss. In a training loop, call it without `rng`, as here, so that the directions
change at every step. For images, pass `x.flatten(1)` or use `st.convolution_sliced_wasserstein`.

```python
import jax
import jax.numpy as jnp

grad = jax.jit(jax.grad(lambda x, key: st.sliced_cost(x, jnp.asarray(Y), rng=key)))
grad(jnp.asarray(X), jax.random.key(0))
```

JAX has no global random state: in a training loop, pass a new key at every step. More in
[PyTorch, JAX and GPU](user_guide/backends.md#new-projections-at-every-training-step).

## Exact 1D optimal transport

```python
u, a = np.array([0.0, 1.0, 3.0]), np.array([0.2, 0.5, 0.3])       # points and weights
v, b = np.array([0.5, 2.0]), np.array([0.6, 0.4])

res = st.solve_line(u, v, a, b, cost=2.0, return_plan=True)
res.cost                  # 0.55 = W_2^2
res.plan.to_dense()       # [[0.2, 0. ], [0.4, 0.1], [0. , 0.3]]
```

There are also `st.quantile` and `st.solve_circle`: see [1D transport on the line](user_guide/line.md) [^peyre2019computational] and
[on the circle](user_guide/circle.md) [^delon2010fast].

**Next**: [choose a method](user_guide/choose.md) or [build a distance or a plan](user_guide/workflow.md), then the [examples](examples/index.md).

## References

[^rabin2011wasserstein]: J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011.

[^bonneel2015sliced]: N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.

[^deshpande2019max]: I. Deshpande, Y.-T. Hu, R. Sun, A. Pyrros, N. Siddiqui, S. Koyejo, Z. Zhao, D. Forsyth, A. Schwing. [Max-Sliced Wasserstein Distance and Its Use for GANs](https://arxiv.org/abs/1904.05877). CVPR 2019.

[^mahey2023fast]: G. Mahey, L. Chapel, G. Gasso, C. Bonet, N. Courty. [Fast Optimal Transport through Sliced Generalized Wasserstein Geodesics](https://arxiv.org/abs/2307.01770). NeurIPS 2023.

[^nguyen2023energy]: K. Nguyen, N. Ho. [Energy-Based Sliced Wasserstein Distance](https://arxiv.org/abs/2304.13586). NeurIPS 2023.

[^liu2025expected]: X. Liu, R. Díaz Martín, Y. Bai, A. Shahbazi, M. Thorpe, A. Aldroubi, S. Kolouri. [Expected Sliced Transport Plans](https://arxiv.org/abs/2410.12176). ICLR 2025.

[^peyre2019computational]: G. Peyré, M. Cuturi. [Computational Optimal Transport](https://arxiv.org/abs/1803.00567). Foundations and Trends in Machine Learning 11(5-6), 2019.

[^delon2010fast]: J. Delon, J. Salomon, A. Sobolevski. [Fast Transport Optimization for Monge Costs on the Circle](https://arxiv.org/abs/0902.3527). SIAM Journal on Applied Mathematics 70(7), 2010.
