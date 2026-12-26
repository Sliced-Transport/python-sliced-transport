# Save time and memory

```{index} ! out of memory, ! GPU memory
```

PST does some of this by itself, and the rest is an option. The times and memory below are from the [benchmarks](../benchmarks.md), on an
NVIDIA RTX 3060.

## What PST does by itself

- **It only sorts when that is enough.** For clouds of the same size without weights, the 1D problem needs no other step.
- **It sorts every cloud once.** With weights or different sizes, PyTorch merges the two sorted lists of cumulative weights instead of sorting
  again. The [pairwise distances, kernels and embeddings](kernels.md) of many clouds sort each cloud once, not once per pair,
  and PyTorch and JAX compute many pairs in one call.
- **It uses what is known exactly.** For $p = 2$ and uniform directions, the part of the distance that comes from the means needs
  no projections [^nadjahi2021fast]. PST uses it as a control variate with an estimated weight (LCV-SW [^nguyen2024control]), so fewer projections
  give the same precision when the means differ. This is the default, `split_mean="auto"`. See
  [the exact mean term](accuracy.md#the-exact-mean-term).
- **It keeps plans sparse.** The plan of one projection has at most $n + m$ entries instead of $nm$.

## Compute the projections in chunks

By default all projections are computed at once, which is fast but needs memory for all of them. With `chunk_size`, PST computes a
few at a time and gives the same result, up to rounding:

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(2000, 10)), rng.normal(size=(2000, 10)) + 1

distance = st.sliced_wasserstein(X, Y, n_projections=2000, rng=0, chunk_size=100)
distance, plan = st.min_swgg(X, Y, n_projections=2000, rng=0, return_plan=True, chunk_size=100)
```

With 2,000 projections of 20,000 points in dimension 50, on a GPU:

| | all at once | `chunk_size=100` |
|---|---|---|
| SW | 1.77 GB, 0.05 s | **0.12 GB**, 0.06 s |
| SW and its gradient | 2.09 GB, 0.06 s | **0.16 GB**, 0.12 s |
| Min-SWGG with its plan | 2.08 GB, 0.38 s | **0.13 GB**, 0.40 s |

**In training**, chunks give the same value and the same gradient, up to rounding. The gradient itself has only the
size of the points. The memory goes to the projected values and sort orders of every projection, which the backward pass needs.
With chunks, PyTorch and JAX compute them again instead of keeping them, so a step takes about twice as long for large clouds, and
several times longer for small ones. Use `chunk_size` when the memory is not enough, and leave it out otherwise:

```python
import torch

x = torch.randn(500, 10, requires_grad=True)
target = torch.randn(500, 10) + 1
loss = st.sliced_cost(x, target, n_projections=1000, chunk_size=100)
loss.backward()
```

[Less memory with `chunk_size`](sliced.md#less-memory-with-chunk_size) lists the functions that accept it, and its limits.

## Other ways to save

| You have | Use |
|---|---|
| too many projections for the precision you need | `n_projections="auto"`, which stops at a [target error](accuracy.md) |
| time for only a few projections | `sampler=st.SphereOrthogonal()`, or [quasi-Monte Carlo directions](qmc.md) in dimension 3 |
| an average plan with too many entries | `st.sliced_barycentric(X, Y)`, which keeps only the matched mean of each point |
| data that don't fit in memory | [streams](streaming.md), which keep a summary of bounded size per projection |
| the same large clouds in many comparisons | [sketches](kernels.md), with bounds of the error |
| a loop with JAX | `jax.jit`, see [PyTorch, JAX and GPU](backends.md) |

## References

[^nadjahi2021fast]: K. Nadjahi, A. Durmus, P. E. Jacob, R. Badeau, U. Şimşekli. [Fast Approximation of the Sliced-Wasserstein Distance Using Concentration of Random Projections](https://arxiv.org/abs/2106.15427). NeurIPS 2021.

[^nguyen2024control]: K. Nguyen, N. Ho. [Sliced Wasserstein Estimation with Control Variates](https://arxiv.org/abs/2305.00402). ICLR 2024.
