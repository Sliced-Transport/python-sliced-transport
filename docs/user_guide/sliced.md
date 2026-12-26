# All the options of `sliced_cost`

```{index} ! batches of clouds
```

{func}`~sliced_transport.sliced_cost` is the function under `Sliced`, `Lifted` and the ready-made distances of
{doc}`workflow`. Use it directly when you need the p-th power of a distance, the cost of every projection, another 1D cost,
batches, or your own projection parameters. It returns the cost without a root, while `sliced_wasserstein`
[^rabin2011wasserstein] [^bonneel2015sliced] returns the distance.

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(500, 3)), rng.normal(size=(400, 3)) + 2

st.sliced_cost(X, Y, cost=2.0, n_projections=200, rng=0)            # the squared distance
st.sliced_wasserstein(X, Y, p=2, n_projections=200, rng=0)          # its square root
st.sliced_cost(X, Y, projection=st.Linear(), reduce="softmax", rng=0)
st.sliced_cost(X, Y, reduce="min", ground_cost="euclidean", rng=0)       # lifted version
```

| Argument | Meaning | Default |
|---|---|---|
| `a`, `b` | weights of the points | uniform |
| `projection` | how a point becomes a number | `st.Linear()` |
| `n_projections` | number of projections $L$, or `"auto"` ({doc}`accuracy`) | 100 |
| `sampler`, `rng` | distribution and seed of the projection parameters ({doc}`qmc`) | independent and uniform |
| `theta` | your own projection parameters (directions for the linear projection) instead of `sampler` and `rng` | |
| `cost` | 1D cost: a number `p`, a convex function `h(z)`, or `st.Orlicz()` [^tran2026sliced] ({doc}`orlicz`) | 2.0 |
| `solver` | 1D solver, for example `st.UnbalancedLineSolver(1.0)` [^sejourne2022faster] ({doc}`unbalanced`) | from the projection |
| `quantile` | quantile estimator, for example `st.TrimmedQuantile(0.05)`, instead of `solver` ({doc}`line`) | none |
| `reduce` | how the projections are combined | `"mean"` |
| `ground_cost` | ground cost of the lifted version | none |
| `chunk_size` | number of projections computed at a time | all |
| `split_mean` | use the exact mean term [^nadjahi2021fast] with an estimated weight [^nguyen2024control] to reduce the error ({doc}`accuracy`) | `"auto"` |

`sliced_wasserstein(X, Y, p=p)` takes the same arguments, with `p` instead of `cost`, and returns
$\big(\operatorname{reduce}_l \mathrm{W}_p^p\big)^{1/p}$. `Y`, the weights and `theta` are cast to the dtype and device of `X`.

## The cost of every projection

{func}`sliced_transport.sliced_cost_details` takes the arguments of `sliced_cost` and returns a
{class}`~sliced_transport.SlicedResult` with `value` (as `sliced_cost`), the per-projection `costs` `(L,)`, the `theta` used
and the reducer's `slice_weights` `(L,)`, with `value = sum(slice_weights * costs)`. It can be returned from `jax.jit`,
`jax.vmap` and `torch.func.vmap`.

```python
res = st.sliced_cost_details(X, Y, cost=2, n_projections=200, rng=0)
res.value ** 0.5           # == st.sliced_wasserstein(X, Y, p=2, n_projections=200, rng=0)
res.costs                  # (200,) per-projection terms (split_mean=False: the 1D costs W_2^2)
res.slice_weights          # (200,) reducer weights, here 1 / 200
```

## Batches of point clouds

`X` `(..., n, d)` and `Y` `(..., m, d)` may carry leading batch axes that broadcast against each other, with weights
`(..., n)` / `(..., m)` or shared `(n,)` / `(m,)`. One `theta` is drawn (or given) for the whole call and shared by the batch.
The value has the batch shape `(...)`, and the per-projection costs of `sliced_cost_details` are `(..., L)`:

```python
Xs = rng.normal(size=(8, 500, 3))                                  # 8 clouds
st.sliced_wasserstein(Xs, Y, p=2, n_projections=200, rng=0)        # (8,): each cloud against Y
st.sliced_cost(Xs[:, None], Xs[None], n_projections=50, rng=0)     # (8, 8): all pairs
```

The result equals a loop over the batch (or `vmap`) with the same `theta`, up to rounding. Built-in projections accept the
batch axes; a custom projection must map `X` `(..., n, d)` to `(..., L, n)`. `sliced_plan` takes a single pair.

{func}`~sliced_transport.sliced_cost_from_projections` runs the 1D solves and the reduction on given coordinates `U`
`(..., L, n)`, `V` `(..., L, m)`. It lets one projection be reused, for example in a permutation test:

```python
n, Z = len(X), np.concatenate([X, Y])                              # Z: (n + m, d)
P = st.Linear()(Z, st.SphereIID().sample(200, Z.shape[1], rng=0, like=Z))   # (L, n + m)
perms = np.stack([rng.permutation(len(Z)) for _ in range(100)])
Pp = np.moveaxis(P[:, perms], 1, 0)                                # (100, L, n + m)
null = st.sliced_cost_from_projections(Pp[..., :n], Pp[..., n:])   # (100,)
observed = st.sliced_cost_from_projections(P[:, :n], P[:, n:])
p_value = (1 + (null >= observed).sum()) / (1 + len(null))
```

For circle coordinates pass `solver=st.CircleSolver(cost)`.

## Less memory with `chunk_size`

By default, all $L$ projections are computed at once, which needs at least $L (n + m)$ numbers per pair of clouds. The sorting
takes more: on a GPU in float32 we measured peaks of 5 to 8 times that, and 14 times with weights. With `chunk_size=c`, PST
computes $c$ projections at a time and gives the same result, up to rounding:

```python
st.sliced_wasserstein(X, Y, p=2, n_projections=4096, rng=0, chunk_size=256)
distance, plan = st.min_swgg(X, Y, n_projections=4096, rng=0, return_plan=True, chunk_size=256)
D = st.pairwise_sliced_wasserstein([X, Y], n_projections=4096, rng=0, chunk_size=256)
```

It works for the distances built with `Sliced` and `Lifted`, for `sliced_plan` and `sliced_barycentric`, and for the pairwise
distances, kernels and embeddings of many clouds. Timings and memory are in [Save time and memory](efficiency.md) and the
[benchmarks](../benchmarks.md#memory-with-chunk_size-pytorch-gpu).

- **Gradients** use less memory too, because PyTorch and JAX compute each chunk again in the backward pass. They take longer.
  Change the points in place only after `backward()`: before it, PyTorch raises an error.
- **Plans** keep only the projections with a positive weight. Min-SWGG keeps one of them. An average plan keeps them all, so use
  `sliced_plan(..., output="dense")` or `sliced_barycentric` if it is too large.
- **An automatic number of projections** (`n_projections="auto"`) can need many of them: pass `chunk_size` too for large clouds.
- **Under `jax.jit`**, `chunk_size` is a fixed Python integer, and a plan keeps the entries of all projections.

## Data on disk

If the points don't fit in memory together, project them in blocks. Only the projections are kept, $L$ numbers per point:

```python
def project(blocks, theta):
    return np.concatenate([theta @ block.T for block in blocks], axis=1)          # (L, n)

directions = st.SphereIID().sample(100, X.shape[1], rng=0, like=X)
U = project(np.array_split(X, 10), directions)                    # or blocks read from a np.memmap
V = project(np.array_split(Y, 10), directions)
st.sliced_cost_from_projections(U, V) ** 0.5
```

This is the plain average over the projections. `st.sliced_wasserstein` is more accurate for `p = 2`, because it uses the
[exact mean term](accuracy.md#the-mean-difference-is-computed-exactly). To do the same here, center the projections and add this term:

```python
mean_x, mean_y = X.mean(axis=0), Y.mean(axis=0)                   # or accumulated over the blocks
U, V = U - (directions @ mean_x)[:, None], V - (directions @ mean_y)[:, None]
mean_term = ((mean_x - mean_y) ** 2).sum() / X.shape[1]
(st.sliced_cost_from_projections(U, V) + mean_term) ** 0.5
```

If the projections don't fit either, use a [stream](streaming.md), which is approximate.

## Details

**Your own `theta`.** It is differentiable, so you can optimize the directions (the usual optimized distances already do:
{doc}`optimal`). In training with random projections, see
[new projections at every training step](backends.md#new-projections-at-every-training-step).

```python
import torch

x, y = torch.as_tensor(X), torch.as_tensor(Y)
theta = st.SphereIID().sample(64, 3, rng=0, like=x).requires_grad_()
loss = -st.sliced_cost(x, y, theta=theta)      # ascend over directions
loss.backward()
```

**Reducers.** Each reducer of [the list](workflow.md#2-pick-a-reducer) returns `sum(weights(costs) * costs)`, with nonnegative
weights that sum to one. `reduce=` also takes the names `"mean"`, `"max"`, `"min"`, `"softmax"` and `"softmin"` (with their
defaults), or any object with `__call__(costs)` and `weights(costs)`. With `Max()` [^deshpande2019max] and `Min()` [^mahey2023fast], the gradient flows to the selected
projection, the first one in a tie. It flows through the weights of `Softmax()` [^nguyen2023energy], and the weights of
`Softmin()` [^liu2025expected] carry no gradient. The softmax reducers depend on the scale of the costs: with temperature 1,
large costs put the weight on one extreme projection, and small costs give nearly uniform weights
([choose a temperature](workflow.md#2-pick-a-reducer)).

**Frames as directions.** {class}`~sliced_transport.Linear` also accepts orthonormal $k$-frames `theta` `(L, d, k)` (e.g. from
`StiefelIID(k)`): they are read as the $L k$ directions `theta[l, :, j]`, in the order `l * k + j`, so the
per-projection costs and projection weights have $L k$ entries. Orthogonal directions within a frame reduce the variance of the
estimate for some pairs of measures [^rowland2019orthogonal], and change little for others.

**Lifted costs.** With `ground_cost=c`, each projection contributes the cost in the original space of its 1D optimal plan,
so the value is an upper bound of the true OT cost [^mahey2023fast] [^liu2025expected]. `"euclidean"`
({class}`~sliced_transport.Euclidean`) is $\lVert x - y\rVert^p$ and `"sphere_geodesic"`
({class}`~sliced_transport.SphereGeodesic`) is $\arccos(\langle x, y\rangle)^p$, with $p$ from a numeric `cost`. A callable
`c(x, y)` is evaluated over pairs, `(..., K, d) x (..., K, d) -> (..., K)`, for example `lambda x, y: abs(x - y).sum(-1)` for L1.
Gradients flow to `X` and `Y` through the matched pairs only: the plan is piecewise constant, so the lifted cost has **no gradient
with respect to `a`, `b` or `theta`**. See {doc}`plans`.

## References

[^rabin2011wasserstein]: J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011.

[^bonneel2015sliced]: N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.

[^deshpande2019max]: I. Deshpande, Y.-T. Hu, R. Sun, A. Pyrros, N. Siddiqui, S. Koyejo, Z. Zhao, D. Forsyth, A. Schwing. [Max-Sliced Wasserstein Distance and Its Use for GANs](https://arxiv.org/abs/1904.05877). CVPR 2019.

[^tran2026sliced]: B. T. Tran, K. Nguyen. [Sliced Orlicz-Wasserstein](https://arxiv.org/abs/2609.32847). arXiv:2609.32847, 2026.

[^sejourne2022faster]: T. Séjourné, F.-X. Vialard, G. Peyré. [Faster Unbalanced Optimal Transport: Translation Invariant Sinkhorn and 1-D Frank-Wolfe](https://arxiv.org/abs/2201.00730). AISTATS 2022.

[^nguyen2024control]: K. Nguyen, N. Ho. [Sliced Wasserstein Estimation with Control Variates](https://arxiv.org/abs/2305.00402). ICLR 2024.

[^nadjahi2021fast]: K. Nadjahi, A. Durmus, P. E. Jacob, R. Badeau, U. Şimşekli. [Fast Approximation of the Sliced-Wasserstein Distance Using Concentration of Random Projections](https://arxiv.org/abs/2106.15427). NeurIPS 2021.

[^mahey2023fast]: G. Mahey, L. Chapel, G. Gasso, C. Bonet, N. Courty. [Fast Optimal Transport through Sliced Generalized Wasserstein Geodesics](https://arxiv.org/abs/2307.01770). NeurIPS 2023.

[^nguyen2023energy]: K. Nguyen, N. Ho. [Energy-Based Sliced Wasserstein Distance](https://arxiv.org/abs/2304.13586). NeurIPS 2023.

[^liu2025expected]: X. Liu, R. Díaz Martín, Y. Bai, A. Shahbazi, M. Thorpe, A. Aldroubi, S. Kolouri. [Expected Sliced Transport Plans](https://arxiv.org/abs/2410.12176). ICLR 2025.

[^rowland2019orthogonal]: M. Rowland, J. Hron, Y. Tang, K. Choromanski, T. Sarlos, A. Weller. [Orthogonal Estimation of Wasserstein Distances](https://arxiv.org/abs/1903.03784). AISTATS 2019.
