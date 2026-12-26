# Streaming sliced OT with quantile sketches (Stream-SW)

When the points arrive in batches and cannot be stored, `SlicedStream` keeps a summary of bounded size: one quantile sketch
(a small approximate summary of the values) per projection. This is Stream-SW [^nguyen2026streaming]. The other version, for
data on several machines, keeps [distribution functions](streaming_cdf.md). [Which one?](#which-version)

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
mu = st.SlicedStream(3, n_projections=100, rng=0)
nu = mu.twin()                                  # same projections, empty
for _ in range(50):
    mu.update(rng.normal(size=(1000, 3)))
    nu.update(rng.normal(size=(1000, 3)) + 1.0)
X = rng.normal(size=(500, 3))
st.stream_sliced_wasserstein(mu, nu)            # two streams
st.stream_sliced_wasserstein(X, mu)             # a point cloud against a stream
```

- `stream_sliced_cost` accepts the 1D costs, solvers and reducers of `sliced_cost`. With a point cloud it is differentiable in
  the points, so a stream can be the target of a flow or of a training loss.
- `mu.merge(other)` adds to `mu` the points seen by another stream with the same projections, for example on another worker.
- With several threads, give each thread its own `twin()` and merge them at the end.
- `mu.quantile(t)` returns the estimated quantiles of every projection, and `mu.mean` the exact mean of the points. For p = 2 and the linear
  projection, the exact means are used in the distance.
- Any projection works, including those of manifolds and the circle.

To detect changes against a reference that is not stored, compare `reference.twin().update(batch)` with `reference`, and take
the threshold from batches of the same size without a change: see [the example](../examples/streaming.md). Compute the
threshold again when the reference changes.

## Plans of streams

The estimated distribution functions of two streams give a plan between points that you choose, for example the last batches:

```python
Y = rng.normal(size=(400, 3)) + 1.0
plan = st.stream_sliced_plan(mu, nu, X, Y)                              # between X and Y, for the laws of the streams
moved = plan.barycentric(Y)                                             # where the points of X go, on average
best = st.stream_sliced_plan(mu, nu, X, Y, reduce="min", ground_cost="euclidean")      # lifted: the cheapest projection
```

On each projection, a point gets the levels of the stream between its two boundaries, halfway to its neighbors, and the points
of the two sides are coupled by their levels, as in [plans from an estimated quantile function](line.md#plans-from-an-estimated-quantile-function).

:::{important}
The marginals of the plan are the weights that the streams give to the chosen points, not $1/n$. They approximate the streams
well only if the points cover the same region. Points with a mass of 0 get no partner.
:::

## Estimators

| Estimator | Numbers kept per projection |
|---|---|
| `KLL(k=200)`, default [^karnin2016optimal] | about `3 k` |
| `Reservoir(k=600)`, a random sample [^vitter1985random] | `k` |
| `StoreAll()` | all the points (exact) |

```python
st.SlicedStream(3, st.KLL(400), rng=0)
```

The summaries are approximate, so two streams of the same data are at a small distance, not at 0. To detect smaller changes,
take a larger `k`. With `KLL`, the updates are usually faster on the CPU than on a GPU.

To add an estimator, write an object whose `start(n_streams, rng)` returns a summary with `update(u)` (`u` is
`(n_streams, n)`), `merge(other)` and `distribution()` (atoms `(n_streams, K)`, and weights or `None`): see `QuantileEstimator`
and `QuantileSketch` in `sliced_transport.protocols`, and {doc}`extending`. The quantile function of a summary can also be
trimmed or smoothed, for example with `quantile=st.TrimmedQuantile(0.05)`: see
[quantile estimators](line.md#other-quantile-estimators).

## With PyTorch or JAX

A stream holds NumPy arrays by default. Pass `like=` an array of the library and device you use. Points can then be compared
with the stream, with gradients:

```python
import torch

target = torch.randn(5000, 3) + 1
nu = st.SlicedStream(3, rng=0, like=target)
for batch in target.split(1000):
    nu.update(batch)

x = torch.randn(200, 3, requires_grad=True)
st.stream_sliced_wasserstein(x, nu).backward()                # x.grad
```

## Save and restore

Streams can be pickled, and a restored stream continues like the original:

```python
import pickle

saved = pickle.dumps(mu)
restored = pickle.loads(saved)
```

Load it with the version of PST that saved it, and only from files you trust, as with every pickle. A stream saved with
`torch.save` needs `torch.load(file, weights_only=False)`.

## Good to know

- The projections are fixed when the stream is created, and the points have equal weights.
- A batch with NaN or infinite values is refused (on a GPU only after `st.check_values(True)`), and the stream stays as it was.
- Streams are not differentiated, and `update` does not run inside `jax.jit`.
- A sketch smooths the extreme quantiles: `reduce="max"`, costs that grow fast, and data with a few very far points need a
  larger `k`.

## Which version?

| | Stream-SW [^nguyen2026streaming] | Distribution functions [^vauthier2026highly] |
|---|---|---|
| Class | `st.SlicedStream(d)` | `st.CDFStream(d, radius)` |
| Distance | `st.stream_sliced_wasserstein(mu, nu)` | `st.cdf_sliced_wasserstein(mu, nu)` |
| Kept for each projection | a sketch of the quantiles, some hundreds of numbers | 1 or 2 values of the distribution function |
| Needed in advance | nothing | a ball that contains the data |
| Orders and costs | any `p`, and the other 1D costs | `p = 1` and `p = 2` |
| Transport plans | yes, `st.stream_sliced_plan` | no |
| Projections | any | linear |
| Usual `n_projections` | 100 | 1000 or more |
| Merging streams | approximate | exact, in any order |

Start with Stream-SW. Use the distribution functions when each machine can only send a few numbers, or when the result must not
depend on how the data were split.

Example: [Distances and plans between streams](../examples/streaming.md). Notebook: [Quantile estimators and
streams](../tutorials/10_quantiles_and_streams.ipynb).

## References

[^nguyen2026streaming]: K. Nguyen. [Streaming Sliced Optimal Transport](https://arxiv.org/abs/2505.06835). ICML 2026.

[^karnin2016optimal]: Z. Karnin, K. Lang, E. Liberty. [Optimal Quantile Approximation in Streams](https://arxiv.org/abs/1603.05346). FOCS 2016.

[^vitter1985random]: J. S. Vitter. [Random Sampling with a Reservoir](https://doi.org/10.1145/3147.3165). ACM Transactions on Mathematical Software 11(1), 1985.

[^vauthier2026highly]: C. Vauthier, Q. Mérigot, A. Korba. [Highly Data Parallelizable Estimation of the Sliced-Wasserstein Distance Using Cumulative Distribution Functions](https://arxiv.org/abs/2606.30310). arXiv:2606.30310, 2026.
