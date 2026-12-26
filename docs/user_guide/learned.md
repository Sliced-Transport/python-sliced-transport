# Learned slicers

Min-SWGG looks for the straight line whose order of the points gives the cheapest transport plan. Some clouds have no good line.
`st.LearnedSlicer` learns a function instead, linear or a neural network [^chapel2025differentiable]. It can be fitted on one
pair of clouds, or on many similar pairs and then used for new ones without training [^liu2025transferable]. It needs PyTorch,
and it is experimental: its interface may change.

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
cloud = lambda n: rng.normal(size=(n, 2)) + 3 * rng.integers(0, 2, size=(n, 1))
pairs = [(cloud(100), cloud(100)) for _ in range(5)]      # also (X, Y, a, b) with weights; [(X, Y)] for one pair

slicer = st.LearnedSlicer().fit(pairs, n_steps=200)
X, Y = cloud(1000), cloud(800)                            # a new pair, of any size
plan = slicer.plan(X, Y)                                  # a SlicedPlan with the exact marginals
cost = slicer.transport_cost(X, Y)                        # its cost, an upper bound of the OT cost
```

The clouds can come from NumPy, PyTorch or JAX. The cost has a gradient in the points in PyTorch and JAX, with the plan held
fixed. For these two blobs a straight line is as good; {doc}`the example <../examples/learned_slicer>` has clouds where the
network finds much cheaper plans.

## Choose the slicer

| `st.LearnedSlicer(...)` | the function |
|---|---|
| `"mlp"` (default) | a linear function plus a network with ReLU units, of widths `hidden=(64, 64)` |
| `"linear"` | one direction, shared by all the pairs |
| your `torch.nn.Module` | takes the points `(n, d)`, centered and scaled, and returns `(n,)` or `(n, 1)` values |

`ground_cost=` is that of {class}`~sliced_transport.Lifted`: `"euclidean"` (cost $\lvert x - y\rvert^p$, with $p = 2$ by default), `"sphere_geodesic"`, or your function.

## How it is trained

The cost of the plan depends only on the order of the values, so it has no useful gradient. Each step adds Gaussian noise to the
values, with both signs, and estimates the gradient of the average cost from the costs alone. The noise decreases during the
training, and the best parameters are kept. Chapel et al. [^chapel2025differentiable] use this estimate with noise on the
parameters, and Liu et al. [^liu2025transferable] put noise on the values and use a smoothed sort. One step solves
`2 * n_samples` problems in one dimension.

| option of `fit` | use |
|---|---|
| `n_steps=1000` | more steps for many pairs, or for a harder shape |
| `batch_size=None` | all the points; a number, such as 256, takes random points of each cloud at every step, for large clouds |
| `noise=(0.5, 0.05)` | first and last size of the noise |

`slicer.history` holds the mean cost of the training pairs, at about 20 steps. A second call of `fit` continues from the current slicer. A slicer
saved with `torch.save` needs `torch.load(file, weights_only=False)`, only for files you trust, and the version of PST that
saved it. Save the whole slicer: the weights of `slicer.network` alone lack the center and scale of the points.

## When to use it

- **Many similar pairs, or large clouds.** In {doc}`our example <../examples/learned_slicer>`, a network trained on 30 pairs of 256 points was
  used for new pairs of 4,000 points. Its cost was 8% above exact OT, in 2.4 ms instead of 1.8 s.
- **For one small pair**, exact OT is faster than the training.
- **For the entropic plan** of many pairs, see {doc}`amortized`.

## References

[^chapel2025differentiable]: L. Chapel, R. Tavenard, S. Vaiter. [Differentiable Generalized Sliced Wasserstein Plans](https://arxiv.org/abs/2505.22049). NeurIPS 2025.
[^liu2025transferable]: X. Liu, E. Akbari, R. Diaz Martin, N. NaderiAlizadeh, S. Kolouri. [Efficient Transferable Optimal Transport via Min-Sliced Transport Plans](https://arxiv.org/abs/2511.19741). NeurIPS 2026.
