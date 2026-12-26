# Design

This page is for contributors and for readers who want to know how PST works inside. To use the library, start with the
[quickstart](quickstart.md). To find the file of a feature, see the [code map](code_map.md).

## Goals

- One sliced optimal transport library for NumPy, PyTorch and JAX, with
  autodiff, GPU, `jit` / `vmap` / `torch.compile` support.
- The 1D solver is the core primitive; projections, samplers, sliced metrics
  and sliced plans are built by composing it.
- Adding a new domain (e.g. a manifold) takes a projection, a sampler and the
  choice of a 1D solver (line or circle).
- The same numbers from every backend, up to floating-point rounding, for the
  same inputs and projection parameters.

Non-goals: general (non-sliced) OT solvers such as network simplex or plain
entropic OT (use POT [^flamary2021pot] or OTT-JAX [^cuturi2022ott]; the Sinkhorn iterations [^cuturi2013sinkhorn] here exist for the
sliced reference of SROT [^nguyen2026srot]); kernels in CUDA.

## Layers

```text
 L4  Built on L3          optimize_slices (Max-SW, OSW)   sliced-regularized OT (dense, sparse)   nonlinear OSW (torch)
                          optimize_lifted_slice   sliced_wasserstein_barycenter   SliceMatchingMap   sliced_potentials
 L3  Sliced composition   sliced_cost, sliced_wasserstein, sliced_plan   [sample -> project -> solve -> reduce]
 L2  Components           samplers (IID, QMC)   projections   reducers   lifted costs   costs (Power, Convex, Orlicz)
 L1  1D solvers           solve_line / LineSolver   solve_circle / CircleSolver   quantile   Plan1D
                          PartialLineSolver   UnbalancedLineSolver   line_potentials   circle_potentials
 L0  Backend ops          backends/_numpy.py   backends/_torch.py   backends/_jax.py
```

Everything above L0 is shared Python, written once. L0 is a small op set
(about 70 functions) implemented per backend with native calls.

## Shared Python over backend ops

`get_backend(*arrays)` returns the backend owning the inputs (`nx`), and
algorithms call `nx.sort`, `nx.cumsum`, `nx.searchsorted`, `nx.take`,
`nx.merge_ranks`, `nx.scatter_add_2d`, `nx.fori_loop`, `nx.stop_gradient`,
`nx.rng_normal`, ... together with array operators. Conventions shared by all
ops:

- the points axis is the last axis; leading axes are batch axes;
- sorts are stable (ties broken by index, deterministic plans);
- no in-place mutation, no host synchronization, static shapes;
- `stop_gradient` marks the combinatorial parts (indices, plan weights, the
  circle cut search).

Why not the Python array API standard directly: the algorithms need ops that
the standard does not provide or does not specify tightly enough (stable sort
with indices, `searchsorted` sides, scatter-add, `fori_loop`, stop-gradient,
RNG, QR with a sign convention, pytree registration). A thin, explicit op set
is simpler to test than a compatibility layer plus overrides.

## Gradients: differentiate a closed form

1D OT is "sort + cumsum + searchsorted + gather". The cost is written as a
differentiable expression of sorted values, cumulative weights and gathers, so
every framework differentiates, jits and vmaps it natively. **No backend needs
a custom VJP.**

- Positions: gradients flow through the sorted values (fixed matching
  argument where the plan is unique).
- Weights: gradients flow through the cumulative sums; they are one-sided at
  $\sum a = \sum b$ and defined up to a constant (see the [line](user_guide/line.md)
  page).
- Circle: the optimal cut is searched on detached inputs, and the
  weight gradient is built from the optimal dual potentials (see the
  [circle](user_guide/circle.md) page).
- Lifted costs and plans: plan weights are detached; lifted costs are
  differentiable in the points through gathers only.

## Data model

- Measures: points `(n, d)` (sliced) or `(..., n)` (1D), weights `(..., n)` or
  `None` (uniform). Equal total masses are required; weights are not
  renormalized, except by the functions that need probabilities, which are listed in the
  [details](user_guide/workflow.md#details).
- Projected data: `(L, n)`, projections first, so each row is one 1D problem.
- 1D plans: {class}`~sliced_transport.Plan1D`, COO with static size
  $K = n + m$ ($K = n$ without weights and with $n = m$), zero-mass entries
  allowed.
- Sliced plans: {class}`~sliced_transport.SlicedPlan`, concatenation of the $L$
  projection plans weighted by the reducer, size $L \cdot K$; `to_dense()` and
  `coalesce()`.
- jax: the result containers are registered as pytrees, so they pass through
  `jit` and `vmap`.

## Testing strategy

1. Reference correctness against POT (`ot.wasserstein_1d`, `ot.emd2` on small
   problems as LP ground truth, `ot.wasserstein_circle`,
   `ot.binary_search_circle`, `ot.semidiscrete_wasserstein2_unif_circle`,
   `ot.sliced_wasserstein_distance`, `ot.max_sliced_wasserstein_distance`,
   `ot.sliced_wasserstein_sphere`) with the same explicit projections. Costs and
   marginals are compared, not plan entries.
2. Cross-backend consistency: the same inputs and `theta` on NumPy, torch
   and jax, float32 and float64; each backend op is tested against the NumPy
   implementation.
3. Gradients: finite differences in float64 (`torch.autograd.gradcheck`,
   `jax.test_util.check_grads`) and torch/jax agreement.
4. Transformations: `jax.jit`, `jax.vmap`, `torch.compile`, `torch.func`
   smoke tests; no host synchronization on CUDA
   (`torch.cuda.set_sync_debug_mode("error")`).

## Extending

A new domain needs a projection, a sampler for its parameters and, for the lifted version, a ground cost. The sliced
functions, plans and gradients then work without further changes. {doc}`user_guide/extending` says where a new method
fits and has tested examples. A new backend op must be implemented for all three backends with a cross-backend test.

## Numerical details

The reasons behind the lines of the code that look unusual, by topic.

**Precision**

- Cumulative weights are added in float64 when it exists: the mass of an interval is a difference of cumulative sums, which
  loses digits in float32 for many points.
- float16 inputs are computed in float32, because float16 overflows early and has three digits.
- XLA and GPUs replace a division by a constant `n` with a product by `1 / n`, which rounds differently. Uniform weights are
  therefore divided by an array, or computed by NumPy.
- A product `X^T X` squares the condition number, so covariances, Mahalanobis costs and maps between Gaussians use the
  accumulation precision.
- Hyperbolic distances go through the Poincare ball and `log1p`: the difference of the squared coordinates loses the digits.
- The costs of sliced Gromov-Wasserstein have degree 4. The points are divided by one common number, so that they fit in
  float32.
- NumPy sorts with quicksort and gathers the values again, because `-0.0` and `0.0` are equal but not the same number.

**Gradients**

- An entry of weight 0 is replaced inside the function, not only in the result: `0 * inf` is NaN, also in the backward pass.
- When two merged levels are equal, the later one in the merge order is used. A maximum would split the gradient between
  them, which is not a derivative of the cost in the weights.
- On the circle, every level equal to the total mass is set to exactly the total mass. A gap of rounding size would misplace
  the last quantile. The weights are detached, and their gradient comes from the dual potentials.
- Quotients of weights in SROT are computed with logarithms, because the gradient of a quotient overflows for tiny weights.
  Rows and columns without mass are set to 0, because the gradient of a log-sum-exp of `-inf` is NaN.
- The Orlicz norm is found by bisection without gradients, and one Newton step then gives the gradient of the implicit
  function theorem.
- Nonlinear OSW computes the distances to its anchors directly. The matrix form of `cdist` loses half of the digits for
  close points.

**Random numbers**

- An integer `rng` is combined with a constant of PST. Otherwise the directions would repeat the numbers of data made with
  the same integer. Without 64-bit integers, JAX reads only the lower half of a seed, so both halves are passed.
- The normal QSW points follow the official code: the points of the unit cube are clipped to `[eps, 1 - eps]`, and `eps` is
  added after the inverse of the normal distribution function, so that the center of the cube is not the zero vector.
- Sobol points are drawn as one point and then the others. SciPy warns if the first request is not a power of 2, and filters
  of warnings are not safe with threads.
- The networks of the learned slicers use their own generator, because the global one of PyTorch is not safe with threads.
- With `n_projections="auto"`, the counts are in blocks: the projections of one frame are dependent, and the means over the
  frames are the independent draws.

**Compilation**

- `jax.jit` and `torch.compile` cannot read values, so the checks of the values are skipped there (`can_check`), and pieces
  that need values (`needs_values`) raise an error.
- `torch.compile` of PyTorch 2.1 refuses some short forms, such as `() in shapes` or `NamedTuple._replace`. Longer forms are
  used in these places.
- `torch.compile` keeps a limited number of versions per function, so every public function gets its own wrapper.
- `jax.lax.map` hides the values from the pieces. Pieces that need values are computed chunk by chunk in Python.
- Flat indices of pairs are 64-bit: 32 bits overflow when `n * m` reaches 2^31.

**Speed and memory**

- On the CPU, PyTorch tensors are sorted by NumPy, which uses vector instructions and is several times faster.
- A GPU factors the matrices of a batch one after another, so a few small ones are factored on the CPU.
- Loops over pairs of points work in blocks that fit in the cache of the CPU, or in a fixed number of gathered numbers.

**Copies**

- Streams, sketches and their results copy their arrays, because the caller can change them in place later. Updates replace
  all the fields at once, so that an interrupted update leaves a valid stream.

## Design choices

| choice | why |
|---|---|
| Shared Python over a small set of operations per backend | GPU, autodiff, `jit`/`vmap` for free; one implementation to maintain; the sort-dominated workload is already fast in NumPy/ATen/XLA |
| No custom VJPs; differentiate the closed-form cost with `stop_gradient` on combinatorial parts; on the circle the weight gradient is built from the dual potentials | first derivatives work natively, also inside transformations |
| General convex ground cost `h` as a callable | any Python function works |
| Plans as static-size COO with zero padding | jit-safe; `coalesce()` for compact output, eager only |
| Circle: Delon-Salomon-Sobolevski cut search [^delon2010fast] with fixed-step bisection; level median for W1 [^hundrieser2022statistics]; exact integer shift for uniform weights | exact, jit-safe (see [benchmarks](benchmarks.md)) |
| Cumulative weights accumulated in float64 (when available) | interval masses are differences of cumulative sums |
| Randomness through the backend (`numpy.random`, `torch.Generator`, jax keys); no cross-backend RNG streams | explicit `theta` gives cross-backend reproducibility |
| Outer optimization over projections (OSW [^nguyen2026optimal], Max-SW [^deshpande2019max]): closed-form gradient from the 1D plans, small (L, d) linear algebra in numpy on the host | no autodiff needed, so numpy is supported; the SVDs are tiny and faster on the CPU |
| Orlicz norm [^tran2026sliced] as a functional of the monotone coupling inside the line solver, not a new solver | every sliced function, sampler and reducer applies unchanged |
| Sparse SROT on the uncoalesced COO sliced plan | static size, so jit-safe; duplicates give the same plan |
| One collection of projections; sliced and lifted versions are the two generic functions `sliced_cost` and `lifted_sliced_ot`, not per-space functions | structured points (matrices, Gaussians) are encoded as flat rows, so batching, chunking and jit apply |
| `split_mean` [^nadjahi2021fast] [^nguyen2024control] on by default for sampled directions and `p = 2`, off for an explicit `theta` | large variance reduction under mean shifts, with an estimated weight because the full split can increase the variance; `theta` keeps the literal definition |

## References

[^flamary2021pot]: R. Flamary et al. [POT: Python Optimal Transport](https://www.jmlr.org/papers/v22/20-451.html). Journal of Machine Learning Research 22(78), 2021.

[^cuturi2022ott]: M. Cuturi, L. Meng-Papaxanthos, Y. Tian, C. Bunne, G. Davis, O. Teboul. [Optimal Transport Tools (OTT): A JAX Toolbox for all things Wasserstein](https://arxiv.org/abs/2201.12324). arXiv:2201.12324, 2022.

[^cuturi2013sinkhorn]: M. Cuturi. [Sinkhorn Distances: Lightspeed Computation of Optimal Transport](https://arxiv.org/abs/1306.0895). NeurIPS 2013.

[^nguyen2026srot]: K. Nguyen. [Sliced-Regularized Optimal Transport](https://arxiv.org/abs/2604.23944). arXiv:2604.23944, 2026.

[^delon2010fast]: J. Delon, J. Salomon, A. Sobolevski. [Fast Transport Optimization for Monge Costs on the Circle](https://arxiv.org/abs/0902.3527). SIAM Journal on Applied Mathematics 70(7), 2010.

[^hundrieser2022statistics]: S. Hundrieser, M. Klatt, A. Munk. [The Statistics of Circular Optimal Transport](https://arxiv.org/abs/2103.15426). Directional Statistics for Innovative Applications, pages 57-82, Springer, 2022.

[^nguyen2026optimal]: K. Nguyen. [Optimal Sliced Wasserstein via Slicing Measures](https://arxiv.org/abs/2612.38371). arXiv:2612.38371, 2026.

[^deshpande2019max]: I. Deshpande, Y.-T. Hu, R. Sun, A. Pyrros, N. Siddiqui, S. Koyejo, Z. Zhao, D. Forsyth, A. Schwing. [Max-Sliced Wasserstein Distance and Its Use for GANs](https://arxiv.org/abs/1904.05877). CVPR 2019.

[^tran2026sliced]: B. T. Tran, K. Nguyen. [Sliced Orlicz-Wasserstein](https://arxiv.org/abs/2609.32847). arXiv:2609.32847, 2026.

[^nguyen2024control]: K. Nguyen, N. Ho. [Sliced Wasserstein Estimation with Control Variates](https://arxiv.org/abs/2305.00402). ICLR 2024.

[^nadjahi2021fast]: K. Nadjahi, A. Durmus, P. E. Jacob, R. Badeau, U. Şimşekli. [Fast Approximation of the Sliced-Wasserstein Distance Using Concentration of Random Projections](https://arxiv.org/abs/2106.15427). NeurIPS 2021.
