# Get a transport plan

A transport plan says how much mass goes from each point of `X` to each point of `Y`. When every point goes to one other
point, the plan is a *matching*. A *lifted* distance matches the points by sorting their projections, and returns these
matchings:

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(500, 3)), rng.normal(size=(500, 3)) + 2

distance, plan = st.min_swgg(X, Y, rng=0, return_plan=True)          # matching of the cheapest projection
plan.i, plan.j, plan.w           # point i goes to point j with mass w
plan.to_dense()                  # the (n, m) matrix
plan.barycentric(Y)              # (n, d): where each point of X goes, on average

distance, plan = st.expected_sliced_transport(X, Y, rng=0, return_plan=True)          # average of all projections
distance, plan = st.expected_sliced_transport(X, Y, tau=5.0, rng=0, return_plan=True) # favors the cheap projections
```

- **Min-SWGG** [^mahey2023fast] keeps one projection, so for equal sizes without weights the plan is a one-to-one matching.
  The plan is fast to get and sparse, but its cost can be well above the optimal one ([an example](../examples/matching_2d.md)).
  For small clouds, such as the words of two texts, use
  [sliced-regularized OT](regularized.md) with a small `eps`, or an exact solver.
- **EST** [^liu2025expected] averages the projections [^rowland2019orthogonal], with weights $e^{-\tau c}$ where $c$ is the cost in the original space. A larger `tau` gives more weight to the cheap ones, and tends to Min-SWGG.
- Both distances are upper bounds of the Wasserstein distance. For a plan closer to the optimal one, start
  sliced-regularized OT [^nguyen2026srot] from it: {doc}`regularized`.

## Sliced plans

{func}`sliced_transport.sliced_plan` averages the optimal plans $\pi^l$ of the projections, read as plans between the
original points:

$$
\pi = \sum_{l=1}^{L} \omega_l\, \pi^l, \qquad \omega = \text{reducer.weights(per-projection costs)}.
$$

The result is a transport plan between $a$ and $b$ [^rowland2019orthogonal] [^liu2025expected] [^tanguy2025sliced].

```python
plan = st.sliced_plan(X, Y, n_projections=100, rng=0)   # SlicedPlan; weights: st.sliced_plan(X, Y, a, b)
plan.i, plan.j, plan.w     # (L * K,) each; duplicates and zeros allowed
dense = plan.to_dense()    # (n, m), duplicates summed
```

## Barycentric maps

The barycentric map sends each point to the average of the points it is matched with:

$$
T(x_i) = \frac{1}{a_i} \sum_j \pi_{ij}\, y_j, \qquad
S(y_j) = \frac{1}{b_j} \sum_i \pi_{ij}\, x_i \quad (\text{transpose}).
$$

Here $a_i$ and $b_j$ are the row and column sums of $\pi$. In a partial or unbalanced plan, or a plan of an estimator or a stream,
they differ from the weights of the points.

```python
colors_Y = np.random.default_rng(1).random((500, 3))             # any values attached to the points of Y
plan.barycentric(Y)                      # SlicedPlan: (n, d), T(X)
plan.barycentric(X, transpose=True)      # (m, d), S(Y)
st.sliced_barycentric(X, Y, n_projections=100, rng=0)            # fused, O(n d) memory
st.sliced_barycentric(X, Y, values=colors_Y, rng=0)              # average other per-point values
```

```{warning}
The barycentric map of the averaged sliced plan is **not an optimal transport map**: it does not push $\mu$ to $\nu$.
Averaging over many directions **contracts $T(X)$ toward the mean of $Y$**, and in high dimension $T(x) \approx \bar y$
for every $x$, since the plan is close to the
independent coupling $a b^\top$. For two Gaussian clouds in $d = 10$ with $L = 200$, the variance of $T(X)$ is about 1.5% of that of $Y$.
```

To move $X$ onto the distribution of $Y$, use iterative distribution transfer [^pitie2007automated] instead: {doc}`transfer`.

## Other projections and ground costs

With another projection or ground cost, use {class}`~sliced_transport.Lifted`:

```python
unit = lambda Z: Z / np.linalg.norm(Z, axis=1, keepdims=True)
geodesic = st.Lifted(st.SphereToCircle(), st.Min(), "sphere_geodesic")
distance, plan = geodesic(unit(X), unit(Y), rng=0, return_plan=True)
```

## Search for a cheaper matching

Min-SWGG only draws its projections at random. With `n_steps`, it then improves the best direction by descent [^chapel2025differentiable]:

```python
distance, plan = st.min_swgg(X, Y, n_steps=50, rng=0, return_plan=True)

res = st.optimize_lifted_slice(X, Y, rng=0)          # the same search, with the details; values are squared
res.value, res.initial_value                         # after and before the descent
res.plan, res.theta, res.history
```

The result is an upper bound, never worse than that of the first projections. The search can stop at a local minimum. Each
step costs as much as 21 projections, and it does not run inside `jax.jit`. This search is experimental: its interface may change.
{func}`~sliced_transport.optimize_lifted_slice` also takes other ground costs, and the projections `Linear`, `Circular`,
`Stereographic(pole)` and those made for Gaussians. To train a neural network instead of a line, or one slicer for many pairs, see {doc}`learned`.

## Details

### Sparse format, memory and jax.jit

A plan is stored as triples `(i, j, w)` (COO format). A sliced plan has $L \cdot K$ entries ($K \le n + m$ for each of the $L$ projections), a static size, so the
plan works under `jax.jit`. `to_dense()` is also jit-safe. `plan.coalesce()` merges duplicates and drops zeros; its size
depends on the data, so it runs only outside `jax.jit`. Plan weights carry no gradient.

```python
plan.coalesce()            # merge duplicates, drop zeros (eager only)
st.sliced_plan(X, Y, output="dense")
```

Barycentric maps are computed from the COO entries, without building the dense $(n, m)$ plan.
{func}`~sliced_transport.sliced_barycentric` also never stores the $L \cdot K$ entries: it accumulates the map one chunk of
projections at a time (`chunk_size`, default about $2^{22} / (n + m)$ projections). With a reducer other than `"mean"` it
first runs a cost-only pass to get the projection weights. Gradients flow to the averaged values (`Y` by default), not to
the plan. Rows of zero mass map to 0, such as the unmatched points of a partial plan.

### Points with the same projection

PST matches points with the same projection in the order in which they are stored. The plan still has the weights a and b,
but another order can give a cheaper one. Such ties are rare with random directions, and occur with directions along the axes
or data on a grid. Sliced Transport Plans [^tanguy2025sliced] studies other rules, with the cheapest or the average matching
among tied points.

### Plans from estimated distribution functions

A plan needs only the distribution functions of the projections, and these can be estimated. PST gives plans with trimmed or
smoothed quantile functions, and between streams whose points are not stored:

```python
smooth = st.sliced_plan(X, Y, quantile=st.KernelQuantile(0.05), rng=0)

mu = st.SlicedStream(X.shape[1], rng=0).update(X)
nu = mu.twin().update(Y)
plan = st.stream_sliced_plan(mu, nu, X[:50], Y[:50])        # evaluated at the points you choose
```

Their marginals are the estimated weights of the points, not exactly the original ones. See
[how it works](line.md#plans-from-an-estimated-quantile-function) and [plans of streams](streaming.md#plans-of-streams).

### Per-projection access

The entry `l * K + k` of a sliced plan is entry `k` of the 1D plan of projection `l` ([layout](line.md#plans-the-coo-layout)),
with its mass multiplied by the weight $\omega_l$. The {class}`~sliced_transport.SlicedPlan` also records how it was built:

```python
plan = st.sliced_plan(X, Y, n_projections=100, rng=0, return_slices=True)
plan.theta           # (L, d) the projection parameters, sampled or given
plan.slice_weights   # (L,)   reducer weights omega, sum to 1
plan.costs           # (L,)   per-projection 1D costs
plan.slices          # Plan1D with batch shape (L,), unscaled masses
plan.slices.barycentric(Y)   # (L, n, d), one map per projection
plan.slices[7]       # the 1D optimal plan of projection 7 (between a and b)
P = sum(plan.slice_weights[l] * plan.slices[l].to_dense() for l in range(100))
```

`theta`, `slice_weights` and `costs` are always set; `slices` only with `return_slices=True` (it shares the index arrays of
the flat plan and adds one mass array). All of it works under `jax.jit`. Indices are int64 by default, so a plan takes
`L * K * (16 + itemsize of w)` bytes, or `L * K * (8 + itemsize of w)` with `index_dtype="int32"`. For large problems, use
{func}`~sliced_transport.sliced_barycentric`.

### Dual potentials

The dual problem gives a price $f_i$ to every point of `X` and $g_j$ to every point of `Y`, see [^peyre2019computational].
{func}`~sliced_transport.line_potentials` returns the optimal prices of a 1D problem, and
{func}`~sliced_transport.sliced_potentials` those of the projections, averaged [^truong2026amortized]:

```python
f, g = st.line_potentials(np.array([0.0, 1.0]), np.array([2.0, 3.0]))
f.mean() + g.mean()                      # 4.0, the optimal cost

f, g = st.sliced_potentials(X, Y, rng=0)
f.mean() + g.mean()                      # the same as st.sliced_cost(X, Y, rng=0, split_mean=False)
```

It takes any projection with its samplers, any cost, `n_projections="auto"` and batches of clouds. On a circle, {func}`~sliced_transport.circle_potentials` plays the role of `line_potentials`:

```python
S, T = (Z / np.linalg.norm(Z, axis=1, keepdims=True) for Z in (X, Y))
f, g = st.sliced_potentials(S, T, projection=st.SphereToCircle(), rng=0)                   # great circles
f, g = st.sliced_potentials(X, Y, projection=st.projections.Circular(2.0), rng=0)          # nonlinear projections
f, g = st.sliced_potentials(X, Y, sampler=st.GaussianQMC(), n_projections=128, rng=0)      # quasi-Monte Carlo
f, g = st.sliced_potentials(X, Y, n_projections="auto", rng=0)                             # target error of the cost
```

These averages are not the potentials of the original problem; {doc}`amortized` learns to predict those. `average=False`
returns the potentials of every projection. Potentials carry no gradient, and those of a line do not run inside `jax.jit`.

Examples: [Matchings and transport plans](../examples/matching_2d.md), [Partial and unbalanced
matching](../examples/partial_matching.md).

## References

[^mahey2023fast]: G. Mahey, L. Chapel, G. Gasso, C. Bonet, N. Courty. [Fast Optimal Transport through Sliced Generalized Wasserstein Geodesics](https://arxiv.org/abs/2307.01770). NeurIPS 2023.

[^liu2025expected]: X. Liu, R. Díaz Martín, Y. Bai, A. Shahbazi, M. Thorpe, A. Aldroubi, S. Kolouri. [Expected Sliced Transport Plans](https://arxiv.org/abs/2410.12176). ICLR 2025.

[^rowland2019orthogonal]: M. Rowland, J. Hron, Y. Tang, K. Choromanski, T. Sarlos, A. Weller. [Orthogonal Estimation of Wasserstein Distances](https://arxiv.org/abs/1903.03784). AISTATS 2019. The average cost of the plans of the projections.

[^nguyen2026srot]: K. Nguyen. [Sliced-Regularized Optimal Transport](https://arxiv.org/abs/2604.23944). arXiv:2604.23944, 2026.

[^chapel2025differentiable]: L. Chapel, R. Tavenard, S. Vaiter. [Differentiable Generalized Sliced Wasserstein Plans](https://arxiv.org/abs/2505.22049). NeurIPS 2025. The search over directions.

[^tanguy2025sliced]: E. Tanguy, L. Chapel, J. Delon. [Sliced Transport Plans](https://arxiv.org/abs/2508.01243). arXiv:2508.01243, 2025. Sliced plans for general measures.

[^pitie2007automated]: F. Pitié, A. C. Kokaram, R. Dahyot. [Automated Colour Grading Using Colour Distribution Transfer](https://doi.org/10.1016/j.cviu.2006.11.011). Computer Vision and Image Understanding 107(1-2), 2007.

[^truong2026amortized]: M.-P. Truong, K. Nguyen. [Amortized Optimal Transport from Sliced Potentials](https://arxiv.org/abs/2604.15114). NeurIPS 2026.


[^peyre2019computational]: G. Peyré, M. Cuturi. [Computational Optimal Transport](https://arxiv.org/abs/1803.00567). Foundations and Trends in Machine Learning 11(5-6), 2019.
