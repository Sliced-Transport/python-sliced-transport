# Use PyTorch, JAX and GPU

```{index} ! gradient, ! autograd
```

The same functions work with NumPy, PyTorch and JAX. The arrays you pass decide: a tensor on the GPU is computed on the GPU
and gives a tensor on the GPU.

| You pass | Runs on | Gradients | Also works inside |
|---|---|---|---|
| NumPy arrays, lists | CPU | none | |
| PyTorch tensors | CPU, NVIDIA GPU (CUDA), Apple GPU (MPS, single precision) | autograd | `torch.compile`, `torch.func.vmap`, `torch.func.grad` |
| JAX arrays | CPU, NVIDIA GPU (Linux) | `jax.grad` | `jax.jit`, `jax.vmap` |

NumPy arrays, lists or numbers mixed with torch or jax inputs are converted and moved to their device. Mixing torch and
jax arrays is an error.

## Use a distance as a loss

The distances are differentiable in the points, and in the weights: optimize `logits` and pass `a = softmax(logits)` (see
[gradients](line.md#gradients)). `st.sliced_cost` is SW without its root, a good default for training. Here points move
towards a target:

```python
import torch
import sliced_transport as st

Y = torch.randn(400, 3) + 2.0
X = torch.randn(500, 3, requires_grad=True)
optimizer = torch.optim.Adam([X], lr=0.1)

for step in range(20):
    optimizer.zero_grad()
    loss = st.sliced_cost(X, Y, n_projections=50)             # new projections at every step
    loss.backward()
    optimizer.step()
```

## New projections at every training step

**An integer seed gives the same projections at every call.** That suits an evaluation, but in training it biases the optimization
towards these projections, and the value of the loss does not show it. For new projections at every step and a reproducible run, create a generator once and pass the
**same object** at every call:

**PyTorch**

```python
generator = torch.Generator().manual_seed(0)                  # on a GPU: torch.Generator(device="cuda")
for step in range(3):
    loss = st.sliced_cost(X, Y, rng=generator)
```

Without `rng`, the global generator of torch is used, so `torch.manual_seed(0)` also makes the run reproducible.

(same-numbers)=
**For the same numbers after an update**, save `theta` and pass it, with an explicit `split_mean=`. The numbers drawn from a seed, the
rules of `"auto"`, and the default iterations and tolerances can change between versions of PST and of the array library.

**Don't pass a generator with the seed that made the data.** The directions would then repeat the random numbers of the points,
and the distance would be too large in high dimension. An integer is safe: PST never uses it for the same numbers as
`np.random.default_rng`, `torch.manual_seed` or `jax.random.key`.

**JAX** needs a key, split at every step:

```python
import jax
import jax.numpy as jnp

x, y = jnp.ones((500, 3)), jnp.zeros((400, 3))
step_fn = jax.jit(jax.value_and_grad(lambda x, key: st.sliced_cost(x, y, rng=key)))

key = jax.random.key(0)
for step in range(3):
    key, sub = jax.random.split(key)
    loss, grads = step_fn(x, sub)
```

Under `jax.jit`, pass the key as an argument of the jitted function. A key written inside it as a constant gives the same
projections at every call.

**NumPy**

```python
import numpy as np

generator = np.random.default_rng(0)
for step in range(3):
    loss = st.sliced_wasserstein(np.ones((500, 3)), np.zeros((400, 3)), rng=generator)
```

Without `rng`, NumPy draws new projections that are not reproducible.

## If the loss does not go down

- Use `st.sliced_cost`, which has no root, with new projections at every step.
- With plain gradient descent on the points, try a larger learning rate. The gradient of each point is divided by the number
  of points n, and by about the dimension, since the projections are averaged. Start with n / 2
  ([example](../examples/gradient_flow.md)) and increase it. Adam adapts to this scale.
- With new batches at every step, the loss does not reach 0. Compare it with the loss between two batches of the target.
- Use large batches. A model learned the standard deviation of a normal law in dimension 8 as 0.74 with batches of 8 points,
  0.92 with 32 and 0.99 with 256, instead of 1.
- If the clouds differ in a few directions only, try `reduce=st.Softmax(t)` (energy-based SW), with the
  [mean cost of a projection](workflow.md#2-pick-a-reducer) as `t`. The default, 1, changes little when the costs are small.
- If the columns have different units, divide each one by its spread.

## Different results between runs or libraries

```{index} ! seed, ! reproducible results
```

- Without `rng`, every call draws new projections, so the value changes a little. Pass an integer to repeat it.
- The same inputs and `theta` give the same result on every backend, up to rounding. The two Gromov functions also start
  from random maps, so give them an integer `rng` too. `cdf_sliced_wasserstein` also draws random places, which differ
  between backends.
- A seed does not give the same projections on different backends, which use different generators. To compare them, sample
  `theta` once and pass it. With torch, an integer seed gives the same projections on every device, but other ones in
  `float32` than in `float64`.
- Sorting is stable, so ties are broken by index and results are deterministic.
- Plans are the same coupling, but their entries can differ slightly. Backends whose `cumsum` rounds differently (CUDA, XLA)
  may place about 1e-16 of mass on a different entry at near-tied levels. Circle plans found by the DSS shift search may have
  other entries while the dense plans agree.

(check-the-values-on-a-gpu)=
## Invalid values on a GPU

On the CPU, PST refuses negative or unequal weights, NaN and points off the sphere. On a GPU it doesn't check them by
default, because reading the values makes every call wait for the device, so you get a wrong number without a warning. While you
write or debug a program, turn the checks on:

```python
st.check_values(True)                                         # the same errors on a GPU as on the CPU
st.check_values(False)                                        # the default
with st.check_values(True):                                   # only for this block
    st.sliced_wasserstein(X, Y, rng=0)
```

With 100 projections in dimension 50 on an NVIDIA RTX 3060, a loss with its gradient took 4.9 ms instead of 4.1 ms for 256 points, and 10 ms
instead of 5.3 ms for 20,000 points.

Inside `jax.jit`, `jax.vmap`, `torch.func` and `torch.compile`, the values cannot be read, also with this option. Check the
inputs before, and divide the weights by their sum.

## Many pairs, or large clouds

- **Many pairs of clouds**: pass [batches](sliced.md#batches-of-point-clouds), `X` `(..., n, d)` and `Y` `(..., m, d)`.
- **Out of memory**: [`chunk_size=32`](sliced.md#less-memory-with-chunk_size) computes 32 projections at a time and gives the
  same value. On a CPU, or for many pairs of clouds of different sizes on a GPU, small chunks can be several times slower.
- **Point clouds of shape `(batch, 3, n)`**, as in some networks: use `x.transpose(1, 2)` first, since points are rows.
- **Images as points**: an array `(n, channels, height, width)` is read as batches of clouds. Pass `x.flatten(1)`, or use
  {func}`~sliced_transport.convolution_sliced_wasserstein`.
- **Padded batches**: give the padding the weight 0, with weights of sum 1 for every cloud: `mask / mask.sum(-1, keepdim=True)`.
  Fill the padding with numbers, not with NaN.
- **Points with weight 0 on a GPU**: remove them if they are extremely far from the others, such as $10^6$ times the spread of the
  cloud. Rounding in the parallel sums of the weights can give them a tiny mass.
- **Gradient accumulation**: accumulate over whole clouds, with `chunk_size` if a cloud is too large. The mean distance of the
  parts of a cloud is larger than the distance of the whole cloud, because small samples are farther apart.
- **Several processes (`DistributedDataParallel`)**: seed the generator of each process differently, for example with
  `manual_seed(seed + rank)`, so that the processes draw different projections. Each process compares only its part of the
  batch. For the distance of the whole batch, first collect both clouds with `torch.distributed.nn.functional.all_gather`, which
  keeps the gradients.
- **Workers of a `DataLoader`**: use `rng=None`. A generator stored in the dataset is copied to every worker, so each epoch would
  repeat the same projections.
- **Processes with NumPy (joblib, `multiprocessing`)**: a generator passed to the tasks is copied too, so they draw the same
  projections. Use `rng=None`, or one generator per task from `np.random.SeedSequence(seed).spawn(k)`. An integer `rng` gives the
  same results as a loop.
- **`torch.use_deterministic_algorithms(True)`**: on a GPU, set the environment variable `CUBLAS_WORKSPACE_CONFIG=:4096:8` first, as
  PyTorch asks. Calls with weights become slower, because PyTorch has no such cumulative sum on the GPU and PST uses the CPU.
- **`torch.utils.checkpoint` around a PST call**: it runs the call twice, and a generator moves on in between. Draw the
  projection parameters first and pass them as `theta`, or use `chunk_size` instead of the checkpoint.

## Details

### jit, vmap and compile

The sliced and lifted distances, their plans, the sliced-regularized functions and the solvers `solve_line` and
`solve_circle` can be compiled and vectorized:

```python
theta = st.SphereIID().sample(64, 3, rng=0, like=Y)           # fixed projection parameters
batched = torch.func.vmap(lambda y: st.sliced_cost(X, y, theta=theta))
batched(torch.randn(8, 400, 3))                               # (8,)
compiled = torch.compile(lambda u, v: st.solve_line(u, v).cost)
```

- With `torch.func.vmap`, draw `theta` before and pass it. Drawing projections inside raises an error, also with an integer
  `rng`, unless you set the `randomness` option of `vmap`.
- In a JAX loop, wrap the call in `jax.jit`. Outside it, JAX compiles these calls again each time, and keeps the compiled code
  in memory: calls with `chunk_size`, of sliced-regularized OT, and `plan.coalesce()`.
- In JAX, `rng` can also be a traced integer, such as the step of `jax.lax.scan`. From 0 to
  $2^{32} - 1$ it gives the numbers of the same Python integer.
- `jax.vmap` over pairs of clouds gives the plans of all pairs in one object. `plan.to_dense()` is then `(..., n, m)`; before
  `plan.coalesce()`, select one plan with `jax.tree_util.tree_map(lambda z: z[0], plan)`.
- Options such as `p`, `tau` or `temperature` are fixed Python numbers inside `jit` and `vmap`; `eps` can be traced.
- Create a reducer or projection once and reuse it, because a new object makes JAX compile again.
- A `GaussianMixture` cannot be an argument of a compiled function: pass its arrays and build it inside.
- After loading a plan with `pickle` in a new program, call a PST function with JAX arrays once before passing the plan to
  `jax.jit`.

`torch.jit.trace` and `torch.jit.script` don't work: use `torch.compile` or `torch.export`.
The default backend of `torch.compile` needs a C++ compiler on the computer, and Triton on a GPU. The option `fullgraph=True` needs a
PyTorch newer than 2.1, and `theta` instead of an integer `rng`.

### Functions that need the values

These need the values of the arrays, so they raise an error inside `jax.jit` and `jax.vmap`, and `tol` also inside
`jax.grad`. In PyTorch, all but `coalesce()` raise an error inside `torch.func.grad` and `torch.func.vmap`: use
`torch.autograd` for gradients.

- `n_projections="auto"` (use {func}`~sliced_transport.estimate_n_projections` before);
- `check_mass=True`, unless the weights are JAX arrays created outside the compiled function with the dtype of the points, such as `jnp.full(n, 1 / n, x.dtype)` (an option of `solve_line` and `solve_circle` only);
- `SlicedPlan.coalesce()`, whose size depends on the data;
- `tol` of the sliced-regularized functions [^nguyen2026srot] (use a fixed `n_iter`);
- the optimized distances of {doc}`optimal`, and the search of `min_swgg(n_steps=...)` and `optimize_lifted_slice` [^chapel2025differentiable];
- partial [^bonneel2019spot], unbalanced [^bonet2025slicing] and Gromov-Wasserstein [^gong2026sliced] OT ({doc}`unbalanced`, {doc}`gromov`);
- `sliced_wasserstein_barycenter` [^bonneel2015sliced], `SliceMatchingMap.fit` [^pitie2007automated] and `SlicedStream.update` [^nguyen2026streaming];
- `sliced_sketch`, `KMeansQuantile` and `AmortizedOT`;
- `line_potentials`, and `sliced_potentials` [^truong2026amortized] with a projection to the line.

### Gradients of higher order and in JAX

**Second derivatives** are not supported in general: only the first ones are tested. Those of Orlicz norms, unbalanced OT,
sliced Gromov-Wasserstein, OSW, Max-SW and the functions of covariance matrices, for example, are wrong. For $p = 2$ with drawn
directions, pass `split_mean=False`: gradients treat the weight of the exact mean term as a constant.

`jax.grad` alone, without `jax.jit`, works for the partial, unbalanced and Gromov-Wasserstein functions and for
`min_swgg(n_steps=...)`. For OSW [^nguyen2026optimal] and Max-SW [^deshpande2019max], see [their gradients](optimal.md#gradients).

### Devices and dtypes

- Results are on the device of the inputs and have the dtype of the points. Integer points become the default float type:
  float64 for NumPy, `torch.get_default_dtype()` for torch, float32 for jax without x64. With NumPy older than 2.0, a
  distance between float32 points can be a float64 number.
- float16 and bfloat16 points are computed in float32, and so is the result. PST keeps the precision of the points inside
  `torch.autocast`. Call `backward()` outside the `autocast` block, as PyTorch recommends: inside it, the gradients are less
  precise. Call a loss compiled with `torch.compile` outside it too.
- On GPUs, JAX by default multiplies float32 matrices with only about three correct digits. PST asks for full precision,
  unless you set `jax_default_matmul_precision` yourself.
- With a fixed number of projections, the sliced functions and the 1D solvers do not read values back to the CPU, except to draw
  small orthogonal directions (`st.SphereOrthogonal()`, and `st.StiefelIID(k)` with k other than 2) and to merge the pairs of
  a plan. An integer `rng`, a CPU generator, NumPy arrays and the quantile estimators copy a small array to the GPU at each
  call, which waits for its earlier work. In a training loop, use a generator on the GPU.
- Cumulative weights are accumulated in float64 where available: not on MPS, and in jax only with
  `jax.config.update("jax_enable_x64", True)`.
- In float32, with weights, points that are extremely far from the others, such as missing values coded as -999, can make the
  results wrong in jax and on MPS. Remove these points, or enable x64 in jax.
- In float32, jax and MPS are less exact for distances on the circle and the sphere with weights when the two clouds are
  very close, and for covariance matrices that are nearly singular. In jax, enable x64 for such data.
- torch and jax are imported only when you use them, so `import sliced_transport` needs NumPy only.

How this works inside: {doc}`../design`.

Example: [Generative models of digits](../examples/sw_generative.md). Notebook: [Backends and autodiff: NumPy, PyTorch and
JAX](../tutorials/05_backends_and_autodiff.ipynb).

## References

[^nguyen2026srot]: K. Nguyen. [Sliced-Regularized Optimal Transport](https://arxiv.org/abs/2604.23944). arXiv:2604.23944, 2026.

[^chapel2025differentiable]: L. Chapel, R. Tavenard, S. Vaiter. [Differentiable Generalized Sliced Wasserstein Plans](https://arxiv.org/abs/2505.22049). NeurIPS 2025.

[^bonneel2019spot]: N. Bonneel, D. Coeurjolly. [SPOT: Sliced Partial Optimal Transport](https://doi.org/10.1145/3306346.3323021). ACM Transactions on Graphics 38(4), 2019.

[^bonet2025slicing]: C. Bonet, K. Nadjahi, T. Séjourné, K. Fatras, N. Courty. [Slicing Unbalanced Optimal Transport](https://arxiv.org/abs/2306.07176). Transactions on Machine Learning Research, 2025.

[^gong2026sliced]: X. Gong, G. Rioux, Z. Goldfeld. [Sliced Inner Product Gromov-Wasserstein Distances](https://arxiv.org/abs/2605.08546). NeurIPS 2026.

[^bonneel2015sliced]: N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.

[^pitie2007automated]: F. Pitié, A. C. Kokaram, R. Dahyot. [Automated Colour Grading Using Colour Distribution Transfer](https://doi.org/10.1016/j.cviu.2006.11.011). Computer Vision and Image Understanding 107(1-2), 2007.

[^nguyen2026streaming]: K. Nguyen. [Streaming Sliced Optimal Transport](https://arxiv.org/abs/2505.06835). ICML 2026.

[^truong2026amortized]: M.-P. Truong, K. Nguyen. [Amortized Optimal Transport from Sliced Potentials](https://arxiv.org/abs/2604.15114). NeurIPS 2026.

[^nguyen2026optimal]: K. Nguyen. [Optimal Sliced Wasserstein via Slicing Measures](https://arxiv.org/abs/2612.38371). arXiv:2612.38371, 2026.

[^deshpande2019max]: I. Deshpande, Y.-T. Hu, R. Sun, A. Pyrros, N. Siddiqui, S. Koyejo, Z. Zhao, D. Forsyth, A. Schwing. [Max-Sliced Wasserstein Distance and Its Use for GANs](https://arxiv.org/abs/1904.05877). CVPR 2019.
