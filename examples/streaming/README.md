# Distances and plans between streams

How to compare streams that are too long to store? `SlicedStream` keeps a small summary of each stream, and two summaries are
enough for a sliced Wasserstein distance and for a transport plan.

![Memory of a stream, and error of the distance between two streams](outputs/streaming.png)

Left: the summary stops growing, while a table of the points does not. Right: the error of the distance falls quickly when the
summary grows. With the same memory, the KLL sketch has the smallest error once
it keeps about 300 numbers per projection.

## The key code

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
mu = st.SlicedStream(3, st.KLL(200), n_projections=50, rng=0)
nu = mu.twin()                                                      # the second stream uses the same projections
for _ in range(100):
    X, Y = rng.standard_normal((1000, 3)), rng.standard_normal((800, 3)) + 1
    mu.update(X)                                                    # the points are not stored
    nu.update(Y)

print(st.stream_sliced_wasserstein(mu, nu))                         # distance between the two streams

plan = st.stream_sliced_plan(mu, nu, X, Y)                          # plan of the streams, at the last batches
print(plan.to_dense().shape, plan.barycentric(Y).shape)             # who goes with whom, and where X goes
```

The plan needs some points to work with, here the last batches. Its marginals are the weights that the summaries give to these
points, so they are approximate. See [plans of streams](https://sliced-transport.github.io/python-sliced-transport/user_guide/streaming.html#plans-of-streams).

## What we see

- **The memory is bounded.** After one million points in dimension 5, a stream is 30,600 numbers for 50 projections, instead of
  5,000,000. For short streams there is nothing to gain: 3,000 points are 15,000 numbers, and the summary has 24,100.
- **The distance is close to the one of all the points** (right panel above). A random sample of the points, with the same
  memory, is a good choice when memory is small; with more, the sketch is more accurate.

### A plan between two streams

Two streams of 100,000 points in the plane change with time. At the end, 80% of the source points come from the upper blob,
but only half of all points do, so the last batches alone mislead.

![The last batches, and where three plans send the same points](outputs/stream_plan.png)

Blue: source. Vermillion: target. Green: where each plan sends the blue points, on average.

| from | numbers kept | error of the SW distance | transport cost of the plan | distance to the map of all the points | mass of the upper blob |
|---|---|---|---|---|---|
| all the points | 400,000 | 0 | 18.98 | 0 | 0.50 |
| the two streams, with the plan at the last batches | 62,800 | **0.003%** | 19.14 | 0.28 | 0.56 |
| the last batches alone | 4,000 | 4.1% | 20.62 | 0.98 | 0.80 |
| a random sample of the points | 58,800 | 0.076% | 18.99 | 0.13 | 0.50 |

- **The streams give the distance almost exactly**, with an error about 20 times smaller than a random sample of the same size.
- **They correct the plan of the last batches**: the mass of the upper blob goes from 0.80 to 0.56 (true value 0.50).
- **The marginals are not uniform**: the weights of the 1,000 source points go from 0.35 to 3.5 times 1/1,000.
- If the streams do not change, the plan of the last batches is already good. If points may be stored, a random sample of them
  gives a plan closer to the one of all the points.

## Run it

```bash
pip install matplotlib
cd examples/streaming
python streaming.py            # about 2 min
```

## Details

- Distance errors are means of 10 repetitions. The random sample per projection is `st.Reservoir`.
- The streams of the plan arrive in 100 batches of 1,000 points. The share of the upper blob goes from 20% to 80%. All plans
  average the same 50 projections, with `st.KLL(200)`. The table shows means of 10 repetitions; "numbers kept" counts both
  streams.

### One stream as a reference

![Distance of each batch to a reference stream](outputs/monitoring.png)

The reference has 200,000 points, kept as 599 numbers per projection. The data were changed in the two gray zones. With a threshold
set to the 99% quantile of normal batches, all 20 changed batches are detected, and none of the 40 normal ones is flagged. With ten
other seeds, all changed batches are detected, and at most two normal batches are flagged.
See [drift in a table](../tabular_drift/README.md) for thresholds and causes, and
[small summaries](../cloud_summaries/README.md) for data on several machines.

## Methods and papers

- **Streaming sliced Wasserstein (Stream-SW)** (`st.SlicedStream`, `st.stream_sliced_wasserstein`, `st.stream_sliced_plan`): K. Nguyen. [Streaming Sliced Optimal Transport](https://arxiv.org/abs/2505.06835). ICML 2026.
- **KLL sketch** (`st.KLL`): Z. Karnin, K. Lang, E. Liberty. [Optimal Quantile Approximation in Streams](https://arxiv.org/abs/1603.05346). FOCS 2016.
- **Reservoir sampling** (`st.Reservoir`): J. S. Vitter. [Random Sampling with a Reservoir](https://doi.org/10.1145/3147.3165). ACM Transactions on Mathematical Software 11(1), 1985.
