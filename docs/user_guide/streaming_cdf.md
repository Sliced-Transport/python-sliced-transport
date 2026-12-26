# Streaming sliced OT with distribution functions

`CDFStream` keeps, for each projection, the value of the distribution function (the share of points below a place) at one or
two random places [^vauthier2026highly]. These values are averages over the points, so the summaries of several batches,
machines or hospitals combine exactly, and the points are not sorted. The other version is [Stream-SW](streaming.md): this table
[compares them](streaming.md#which-version).

The estimator uses the formulas on the line, with $F$ and $G$ the distribution functions of the two projected clouds:

$$
\mathrm{W}_1 = \int |F(u) - G(u)|\, du, \qquad
\mathrm{W}_2^2 = 2 \iint_{u \le v} \big[(F(u) - G(v))_+ + (G(u) - F(v))_+\big]\, du\, dv.
$$

Each projection takes one random place $u$, or one random pair $(u, v)$, in the interval covered by the ball, and divides the value
of the integrand by the density of the place.

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
site1 = st.CDFStream(3, radius=8.0, n_projections=20000, rng=0)         # all the points are in a ball of radius 8
site2, target = site1.twin(), site1.twin()                              # the same projections and places
site1.update(rng.normal(size=(1000, 3)))
site2.update(rng.normal(size=(500, 3)))
target.update(rng.normal(size=(800, 3)) + 1)

site1.merge(site2)                                                      # adds the points of site 2 to site 1
st.cdf_sliced_wasserstein(site1, target)                                # SW_2
```

- **Give a ball that contains the data** (`radius`, `center`), before seeing it. A ball much larger than the data makes the
  value noisy, or even 0. So give the `center` too when the data are far from 0: it is 0 by default. A warning tells you when points are outside (on a GPU only after `st.check_values(True)`): the part of the distance outside the ball is not counted.
- **`merge` changes the first stream** and returns it, so merge each site once.
- With several threads, give each thread its own `twin()` and merge them at the end.
- **Use many projections**: each one uses only one or two places. For two Gaussian clouds, the error was about 7% with 1,000 projections and 2%
  with 20,000. It falls like $1/\sqrt{L}$.
- **The order is 1 or 2**, chosen when the stream is created: `st.CDFStream(3, radius=8.0, p=1)`. There is no plan. For the
  rest, use [Stream-SW](streaming.md).
- Sending these values instead of the points does not by itself guarantee privacy. The paper [^vauthier2026highly] studies how
  to add noise.

## Batches and weights

Each `update` adds a batch, with optional weights. A point cloud can also be compared with a stream:

```python
for _ in range(10):
    target.update(rng.normal(size=(100, 3)) + 1, np.full(100, 2.0))             # each point counts twice
st.cdf_sliced_wasserstein(rng.normal(size=(300, 3)), target)
```

The projections, the places, the ball and `p` are fixed when the first stream is created. Use `like=` for PyTorch or JAX
arrays. Streams can be pickled, with the [usual cautions](streaming.md#save-and-restore).

## Clouds and Gaussian mixtures

`cdf_sliced_wasserstein` also compares two clouds, or [Gaussian mixtures](mixtures.md), whose distribution
functions have a formula. It is the distance between the mixtures themselves, not between their components:

```python
g = st.GaussianMixture([0.5, 0.5], [[0.0, 0.0], [3.0, 0.0]], [np.eye(2), np.eye(2)])
h = st.GaussianMixture([1.0], [[1.0, 1.0]], [np.eye(2)])
st.cdf_sliced_wasserstein(g, h, n_projections=10000, rng=0)             # differentiable in the mixtures
```

For gradients in the points of a cloud, pass `smoothing=0.01`: the steps of the distribution function have no gradient. The
places and the width of the smoothing are held fixed.

Example: [Small summaries of large clouds](../examples/cloud_summaries.md). Notebook: [Quantile estimators and
streams](../tutorials/10_quantiles_and_streams.ipynb).

## References

[^vauthier2026highly]: C. Vauthier, Q. Mérigot, A. Korba. [Highly Data Parallelizable Estimation of the Sliced-Wasserstein Distance Using Cumulative Distribution Functions](https://arxiv.org/abs/2606.30310). arXiv:2606.30310, 2026.
