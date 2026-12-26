# 1D optimal transport on the line

```{index} ! histograms
```

{func}`~sliced_transport.solve_line` solves optimal transport between two sets of numbers exactly, with or without
weights. All the sliced distances on the line use it. A plan lists which mass moves from which point of `u` to which point
of `v`.

```python
import numpy as np
import sliced_transport as st

u, a = np.array([0.0, 1.0, 3.0]), np.array([0.2, 0.5, 0.3])      # points and weights
v, b = np.array([0.5, 2.0]), np.array([0.6, 0.4])

res = st.solve_line(u, v, a, b, cost=2.0, return_plan=True)
res.cost                 # 0.55, the cost W_2^2 (not its square root)
res.plan.to_dense()      # [[0.2, 0. ], [0.4, 0.1], [0. , 0.3]]
```

Without weights, `st.solve_line(u, v)` gives each point the same mass. To solve many problems in one call, put them in
the leading axes: `u` `(L, n)` and `v` `(L, m)` give `L` costs.

For two histograms, use the centers of the bins as points and the counts divided by their sum as weights:
`st.solve_line(centers, centers, a, b).cost`.

## Ground costs

Moving mass from $x$ to $y$ costs $h(x - y)$, with $h$ **convex**. Then matching the points in order is optimal
[^peyre2019computational]. `cost` accepts

- a number `p`, `p >= 1`: $h(z) = |z|^p$ ({class}`~sliced_transport.Power`), and the cost is $\mathrm{W}_p^p$;
- a callable `h(z)`, wrapped as {class}`~sliced_transport.Convex`, such as a Huber loss or
  `cost=lambda z: torch.log(torch.cosh(z))`.

`h` receives an array of differences and must use operations of that array's library; plain Python operators (`abs`, `**`,
`*`) work for every backend. On the CPU a function that is not convex is refused. On a GPU this is checked only after
`st.check_values(True)`, and never inside `jax.jit`. Without the check, the result would only be the cost of that matching.

The sliced functions and classes take the same `cost`. The value is then the average of the 1D costs, without a root:

```python
h = lambda z: abs(z) + z**2
rng = np.random.default_rng(0)
X, Y = rng.normal(size=(200, 3)), rng.normal(size=(300, 3))
st.sliced_cost(X, Y, cost=h, rng=0)
st.Sliced(st.Linear(), st.Mean(), cost=h)(X, Y, rng=0)            # the same
st.Sliced(st.Linear(), st.Mean(), cost=st.Orlicz(st.costs.HuberN(1.0)))(X, Y, rng=0)      # an Orlicz norm, see its guide
```

## Weights

`a` `(..., n)` and `b` `(..., m)` are nonnegative weights; `None` means uniform weights $1/n$ and $1/m$. Both must have the
same total mass, and they are not renormalized. With `check_mass=None` (the default) the masses are checked on the CPU. On a GPU the check would force a
synchronization, so it is done only with `check_mass=True` or after `st.check_values(True)`. Inside `jax.jit` it is skipped.

With `return_plan=True`, the mass `plan.w[k]` goes from `u[plan.i[k]]` to `v[plan.j[k]]`, and `plan.to_dense()` gives the
matrix ([details](#plans-the-coo-layout)).

## Quantiles

{func}`sliced_transport.quantile` evaluates the left-continuous quantile
$F^{-1}(t) = \inf\{x : F(x) \ge t\}$ of a weighted empirical measure for levels
$t \in [0, M]$:

```python
t = [0.1, 0.5, 0.9]
st.quantile(u, t, a)      # u: (..., n), t: (..., k), a: (..., n) or None -> (..., k)
```

### Other quantile estimators

One-dimensional OT compares two quantile functions. By default they are the empirical ones, and the result is exact for the
samples. In the sliced and lifted functions, `quantile=` replaces them by another estimate, on every projection and for both
clouds. For 1D data, pass `x[:, None]`:

```python
X, Y = rng.normal(size=(500, 3)), rng.normal(size=(400, 3))
st.sliced_wasserstein(X, Y, quantile=st.TrimmedQuantile(0.05))
st.sliced_wasserstein(X, Y, quantile=st.KernelQuantile(bandwidth=0.05))
```

| estimator | quantile function |
|---|---|
| `TrimmedQuantile(delta=0.05)` | the empirical one without the levels below `delta` and above `1 - delta`; the other weights are divided by `1 - 2 delta` [^munk1998nonparametric] [^manole2022minimax] |
| `GridQuantile(n_levels=512)` | the empirical one, read at `n_levels` equally spaced levels |
| `LinearQuantile(n_levels=512)` | linear interpolation between the sorted points, each at the middle of its interval of levels [^perez2024gaussian] |
| `KernelQuantile(bandwidth=0.05, n_levels=512)` | average of the empirical one within `bandwidth` of each level (Epanechnikov kernel, reflected at the levels 0 and 1) [^sheather1990kernel] [^jones1992estimating] |
| `SplineQuantile(n_levels=512)` | smooth increasing curve through the same points as `LinearQuantile` [^gregory1982piecewise] [^dai2021sliced] |
| `KMeansQuantile(n_atoms=16)` | the best `n_atoms` weighted points, by exact k-means on the line [^akbari2026sketches] |

- **Which one?** Keep the default for the exact distance between the samples. Use `TrimmedQuantile` when a few points far away
  should not count, `KMeansQuantile` to replace large clouds by a few points ([sketches](kernels.md#sketches-small-summaries-with-error-bounds)), and the
  others when a smooth or fixed-size quantile function is needed.
- **Example.** Two clouds of 500 points from $\mathcal{N}(0, I)$ in dimension 5 have SW distance 0.11. When 10 points of one cloud move
  far away (30 in every coordinate), it becomes 3.94. With `TrimmedQuantile(0.05)` the two values are 0.09 and 0.11 (averages over 100 seeds).
- **Scale the columns with the interquartile range**, not with the standard deviation, when there are outliers: a few absurd
  values make the standard deviation so large that the column no longer counts, also after the trimming.
- They accept weights, batches and gradients, on the three backends, for projections on the line. They also give
  [plans and lifted costs](#plans-from-an-estimated-quantile-function).
- `KMeansQuantile`, `LinearQuantile` and `SplineQuantile` leave out the points of weight 0: do not use their gradient in such a
  weight. `GridQuantile` has no useful gradient in the weights.
- [An Introduction to Sliced Optimal Transport](https://arxiv.org/abs/2508.12519) presents these estimators
  [^nguyen2025introduction]. For data that arrive in batches, see {doc}`streaming`; to write your own, see {doc}`extending`.

## Gradients

`torch.autograd` and `jax.grad` differentiate the cost with respect to `u`, `v`, `a` and `b`. Plan indices and weights carry
no gradient. Weight gradients are only meaningful for changes that keep the total mass: use for example
`a = softmax(logits)` ([details](#ties-and-weight-gradients)).

## Details

### Definition

For $\mu = \sum_{i=1}^n a_i \delta_{u_i}$ and $\nu = \sum_{j=1}^m b_j \delta_{v_j}$ on $\mathbb{R}$ with equal total mass
$\sum_i a_i = \sum_j b_j = M$, and $c(x, y) = h(x - y)$ with $h$ convex, the monotone (north-west corner) coupling is
optimal [^peyre2019computational], and

$$
\mathrm{OT}_h(\mu, \nu) = \int_0^M h\big(F_\mu^{-1}(t) - F_\nu^{-1}(t)\big)\,dt ,
$$

with the left-continuous quantile function $F^{-1}(t) = \inf\{x : F(x) \ge t\}$.

### Plans: the COO layout

{class}`~sliced_transport.Plan1D` stores the plan as triples (source, target, mass), the COO form, with a **static size**
(jit-friendly):

| field | shape | meaning |
|---|---|---|
| `i` | `(..., K)` | index into `u` (original, unsorted order) |
| `j` | `(..., K)` | index into `v` |
| `w` | `(..., K)` | transported mass |
| `n`, `m` | int | numbers of source / target points |

In general $K = n + m$: first the $n$ entries owned by `a`, then the $m$ entries owned by `b`, each group in the sorted order
of `u` (respectively `v`), so entry `k < n` belongs to the `k`-th smallest `u`. Entries with zero mass (ties, empty
intervals) are kept with valid indices, so scatter-adds over all `K` entries are safe, and the same pair may appear twice: do
not assume `nnz == K`. Without weights and with $n = m$, $K = n$ and the plan is a permutation with weights $1/n$.
`plan.to_dense()` gives an `(..., n, m)` array with marginals `a` and `b`. Plans are not unique when there are ties, so
compare costs and marginals, not plan entries.

Indices are **int64** by default (int32 on jax without `jax_enable_x64`), which torch ops such as `gather` and `scatter_add`
require. `index_dtype="int32"` (on `solve_line`, `solve_circle`, `LineSolver`, `CircleSolver` or `sliced_plan`) halves the
memory of the index arrays when $n, m < 2^{31}$. In NumPy and PyTorch, for uniform weights, `w` is a view of one row shared by
the batch (`K` floats, not `L * K`).

Leading axes are batch axes, and indexing a plan selects batch rows (the `K`
axis is kept):

```python
rng = np.random.default_rng(0)
U, V = rng.normal(size=(10, 50)), rng.normal(size=(10, 40))
idx = [0, 3]
plan = st.solve_line(U, V, return_plan=True).plan   # U (L, n), V (L, m)
plan.batch_shape        # (L,)
plan[3]                 # Plan1D of problem 3, arrays of shape (K,)
plan[2:5], plan[idx]    # sub-batches (slices, integer or boolean arrays)
for p in plan: ...      # iterate over the first batch axis
```

### Plans from an estimated quantile function

The plan needs only the estimated distribution functions. On each projection, they give every point an interval of levels
in $[0, 1]$, and the mass between $x_i$ and $y_j$ is the length of the overlap of their intervals.

```python
smooth = st.KernelQuantile(bandwidth=0.05)
plan = st.sliced_plan(X, Y, quantile=smooth, rng=0)
value, plan = st.lifted_sliced_ot(X, Y, ground_cost="euclidean", quantile=smooth, rng=0)
```

The interval of a point ends between it and its neighbors, in proportion to their weights (halfway with uniform weights).
With the empirical distribution functions, this is the ordinary plan. An estimator keeps some values with weights: its
distribution function is 0 before the first value, 1 after the last one, and a straight line between two values, each of
which stands at the middle of its interval of levels. With `TrimmedQuantile`, a point gets its new weight.

:::{important}
The marginals of this plan are the weights that the estimated distribution functions give to the points, not the original
weights such as $1/n$. The difference grows with the smoothing. In the plan of one projection, some points can get no mass
and others several times their weight, also with uniform weights; averaging many projections brings it closer. When the
marginals must hold exactly, use the ordinary plan, without an estimator.
:::

On the circle, quantile estimators of point clouds and plans of streams are not available. For streams on the line, see
[plans of streams](streaming.md#plans-of-streams).

### Ties and weight gradients

- **Positions.** $\partial\,\mathrm{cost}/\partial u_i = \sum_k w_k\, h'(u_i - v_{j_k})$ over the plan entries of $u_i$. At ties the
  cost is not differentiable and the value returned is one element of the subdifferential (it depends on the stable
  tie-breaking by index).
- **Weights.** The cost is only defined on $\sum a = \sum b$, and as a function of unconstrained weights it has a **kink**
  there: the derivatives in $a$ and $b$ are one-sided and defined only up to adding a constant vector. So only changes that
  keep the total mass are meaningful. Where cumulative weights of the two measures coincide (e.g. equal weights) the cost
  has a kink, and the gradient is a subgradient. One exception: if the last sorted atoms of **both** measures have weight
  exactly 0, the weight gradient is right for a change of $a$ or of $b$ alone, but not for a change of both at once.

### dtypes and precision

Integer inputs are promoted to the backend's default float type (float64 for
NumPy, `torch.get_default_dtype()` for torch, float32 for jax unless x64 is
enabled). Weights are cast to the dtype of the points. Cumulative weights are
accumulated in float64 (float32 on Apple MPS and in jax without x64), because
interval masses are differences of cumulative sums, which cancel badly in
float32 for large $n$.

### Algorithm

Batched over all leading axes, with the points on the last axis:

1. stable-sort `u` and `v`, carrying the weights along;
2. cumulative weights $A_i = a_1 + \dots + a_i$ (length $n$) and $B_j$ (length $m$), accumulated in
   float64 (uniform weights use $k/n$ exactly, so mathematically equal levels
   compare equal on every backend);
3. the merged levels cut $[0, M]$ into $K = n + m$ intervals; each entry owns
   the interval from the previous merged level to its own level. The merge
   ranks come from two `searchsorted` calls (no sort of the $n + m$ levels);
4. on each interval the quantile indices are known, so
   $\mathrm{cost} = \sum_k w_k\, h(u_{(i_k)} - v_{(j_k)})$.

Uniform weights with $n = m$ take a fast path,
$\mathrm{cost} = \frac1n \sum_i h(u_{(i)} - v_{(i)})$, with $K = n$.
Uniform weights with $n \ne m$ skip steps 2 and 3: in units of $1/(nm)$ the
levels are the integers $(i+1)m$ and $(j+1)n$, so the merge ranks
($\lfloor((i+1)m - 1)/n\rfloor$ and $\lfloor (j+1)n/m \rfloor$) and the
interval masses are computed once from integers, exactly, and shared by all
batch rows (no float cumulative sums, no `searchsorted`, identical plans on
every backend and device).

The cost is $O((n + m)\log(n + m))$ per problem, dominated by the two sorts.

Example: [Robust quantile estimators](../examples/robust_quantiles.md). Notebook: [Optimal transport on the real
line](../tutorials/02_one_dimensional_ot.ipynb).

## References

[^munk1998nonparametric]: A. Munk, C. Czado. [Nonparametric Validation of Similar Distributions and Assessment of Goodness of Fit](https://doi.org/10.1111/1467-9868.00121). Journal of the Royal Statistical Society B 60, 1998.

[^manole2022minimax]: T. Manole, S. Balakrishnan, L. Wasserman. [Minimax Confidence Intervals for the Sliced Wasserstein Distance](https://arxiv.org/abs/1909.07862). Electronic Journal of Statistics 16, 2022.

[^perez2024gaussian]: R. Carpintero Perez, S. da Veiga, J. Garnier, B. Staber. [Gaussian Process Regression with Sliced Wasserstein Weisfeiler-Lehman Graph Kernels](https://arxiv.org/abs/2402.03838). AISTATS 2024.

[^sheather1990kernel]: S. J. Sheather, J. S. Marron. [Kernel Quantile Estimators](https://doi.org/10.1080/01621459.1990.10476214). Journal of the American Statistical Association 85, 1990.

[^jones1992estimating]: M. C. Jones. [Estimating Densities, Quantiles, Quantile Densities and Density Quantiles](https://doi.org/10.1007/bf00053400). Annals of the Institute of Statistical Mathematics 44, 1992.

[^gregory1982piecewise]: J. A. Gregory, R. Delbourgo. [Piecewise Rational Quadratic Interpolation to Monotonic Data](https://doi.org/10.1093/imanum/2.2.123). IMA Journal of Numerical Analysis 2, 1982.

[^dai2021sliced]: B. Dai, U. Seljak. [Sliced Iterative Normalizing Flows](https://arxiv.org/abs/2007.00674). ICML 2021.

[^nguyen2025introduction]: K. Nguyen. [An Introduction to Sliced Optimal Transport: Foundations, Advances, Extensions, and Applications](https://www.emerald.com/ftcgv/article/17/3-4/171/1338199/An-introduction-to-sliced-optimal-transport). Foundations and Trends in Computer Graphics and Vision 17(3-4), 2025.

[^peyre2019computational]: G. Peyré, M. Cuturi. [Computational Optimal Transport](https://arxiv.org/abs/1803.00567). Foundations and Trends in Machine Learning 11(5-6), 2019.

[^akbari2026sketches]: E. Akbari, J. Liu, K. Hamm, S. Kolouri. [Sliced Wasserstein Sketches with Error Certificates](https://arxiv.org/abs/2610.20788). arXiv:2610.20788, 2026.
