# Sliced Wasserstein distances

```{index} ! earth mover's distance, ! EMD
```

A sliced distance compares two point clouds, arrays with one point per row: `X` `(n, d)` and `Y` `(m, d)`. It projects both to one
dimension, computes the Wasserstein distance there by sorting, and combines the results of many projections.

## The usual one: sliced Wasserstein

Start with this one. It averages over random directions [^rabin2011wasserstein] [^bonneel2015sliced]:

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(500, 3)), rng.normal(size=(400, 3)) + 1

st.sliced_wasserstein(X, Y, rng=0)                           # SW_2, 100 random directions
st.sliced_wasserstein(X, Y, p=1, n_projections=500, rng=0)   # another order, more projections
st.sliced_wasserstein(X, Y, a=np.full(500, 1 / 500), b=np.full(400, 1 / 400), rng=0)        # with weights
```

$$
\mathrm{SW}_p(\mu, \nu) = \Big(\frac{1}{L}\sum_{l=1}^{L} \mathrm{W}_p^p\big(P_{\theta_l}\sharp\mu,\ P_{\theta_l}\sharp\nu\big)\Big)^{1/p}
$$

The symbols are explained in [Notation](notation.md). For `p = 2`, PST estimates this quantity with less noise by default, because the part
that comes from the means is known. `split_mean=False` gives exactly the average above: see [accuracy](accuracy.md). The value is a random approximation, and more projections make it more accurate:
[choose their number](accuracy.md). As a training loss, `st.sliced_cost(X, Y)` is a good default: it has no root, so its gradient stays smooth near 0. See [PyTorch, JAX and GPU](backends.md).

## Give more weight to the projections that differ

The average can hide a difference that is visible in a few directions only. These distances look for it:

```python
st.max_sliced_wasserstein(X, Y)                              # the direction with the largest distance
st.max_k_sliced_wasserstein(X, Y, k=2)                       # average over the k best orthogonal directions
st.energy_based_sliced_wasserstein(X, Y, rng=0)              # random directions, larger distances weigh more
```

The energy-based distance compares the costs with its `temperature`, 1 by default. For data in large or small units, use
`temperature=float(st.sliced_cost(X, Y))`, so that the unit doesn't change the result.

They are Max-SW [^deshpande2019max], Max-K-SW [^dai2021sliced] and energy-based SW [^nguyen2023energy].
[Optimizing the slicing measure](optimal.md) has more on the search of directions.

## Without random projections, in high dimension

```python
A, B = rng.exponential(size=(1000, 200)), 1.5 * rng.exponential(size=(800, 200))
st.fast_sliced_wasserstein(A, B)                             # a formula in the means and the spreads
st.sliced_wasserstein(A, B, rng=0)                           # close to it here
```

In high dimension, the projections of many datasets look like a normal law. The approximation of Nadjahi et al. [^nadjahi2021fast] uses
this: no projections, no sorting, and the same value at every call,

$$
\mathrm{SW}_2^2 \approx \frac{1}{d} \Big( \lVert m_X - m_Y\rVert^2 + \big(\sqrt{V_X} - \sqrt{V_Y}\big)^2 \Big),
$$

with the means $m$ and the total variances $V$ (sums of the variances of the coordinates). It is made for coordinates that are not strongly dependent. It sees
only the mean and the total variance of each cloud, so it does not detect other differences.

## Points that are not plain vectors

```python
unit = lambda Z: Z / np.linalg.norm(Z, axis=1, keepdims=True)
st.spherical_sliced_wasserstein(unit(X), unit(Y), rng=0)     # points on the sphere

images1, images2 = rng.random((20, 3, 16, 16)), rng.random((20, 3, 16, 16))
st.convolution_sliced_wasserstein(images1, images2, activation=np.tanh, rng=0)       # images in [0, 1]
```

These are spherical SW [^bonet2023spherical] and convolution SW [^nguyen2022revisiting]. For covariance matrices, hyperbolic points,
Gaussians, or several kinds of data together, see [Choose a projection](projections.md).

## Distances that also give a plan

These are *lifted*: they match the points with their 1D order, then pay the cost in the original space.

```python
distance, plan = st.min_swgg(X, Y, rng=0, return_plan=True)
distance, plan = st.expected_sliced_transport(X, Y, rng=0, return_plan=True)
```

Min-SWGG [^mahey2023fast] and expected sliced transport [^liu2025expected] are never below the
Wasserstein distance. See [Transport plans](plans.md).

## Other needs

| You have | Page |
|---|---|
| outliers, or clouds that match only in part | [Sliced partial and unbalanced OT](unbalanced.md), or [trimmed quantiles](line.md) |
| clouds in different dimensions | [Sliced Gromov-Wasserstein](gromov.md) |
| another cost of the displacement, such as Huber | [Sliced Orlicz-Wasserstein](orlicz.md) |
| many clouds to compare with each other | [Sliced kernels and embeddings](kernels.md) |
| data that arrive in batches, or on several machines | [Stream-SW](streaming.md) or [distribution functions](streaming_cdf.md) |
| a combination that has no name | [Build a distance or a plan](workflow.md) |

The [full list of ready-made distances](choose.md#ready-made-distances) shows each one as a projection, a reducer and a version. All the
options of the functions are in [All the options of `sliced_cost`](sliced.md).

Values of different distances are on different scales. To compare clouds, use the same distance and the same seed.

## References

[^rabin2011wasserstein]: J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011.

[^bonneel2015sliced]: N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.

[^deshpande2019max]: I. Deshpande, Y.-T. Hu, R. Sun, A. Pyrros, N. Siddiqui, S. Koyejo, Z. Zhao, D. Forsyth, A. Schwing. [Max-Sliced Wasserstein Distance and Its Use for GANs](https://arxiv.org/abs/1904.05877). CVPR 2019.

[^dai2021sliced]: B. Dai, U. Seljak. [Sliced Iterative Normalizing Flows](https://arxiv.org/abs/2007.00674). ICML 2021.

[^nguyen2023energy]: K. Nguyen, N. Ho. [Energy-Based Sliced Wasserstein Distance](https://arxiv.org/abs/2304.13586). NeurIPS 2023.

[^bonet2023spherical]: C. Bonet, P. Berg, N. Courty, F. Septier, L. Drumetz, M.-T. Pham. [Spherical Sliced-Wasserstein](https://arxiv.org/abs/2206.08780). ICLR 2023.

[^nguyen2022revisiting]: K. Nguyen, N. Ho. [Revisiting Sliced Wasserstein on Images: From Vectorization to Convolution](https://arxiv.org/abs/2204.01188). NeurIPS 2022.

[^mahey2023fast]: G. Mahey, L. Chapel, G. Gasso, C. Bonet, N. Courty. [Fast Optimal Transport through Sliced Generalized Wasserstein Geodesics](https://arxiv.org/abs/2307.01770). NeurIPS 2023.

[^liu2025expected]: X. Liu, R. Díaz Martín, Y. Bai, A. Shahbazi, M. Thorpe, A. Aldroubi, S. Kolouri. [Expected Sliced Transport Plans](https://arxiv.org/abs/2410.12176). ICLR 2025.

[^nadjahi2021fast]: K. Nadjahi, A. Durmus, P. E. Jacob, R. Badeau, U. Şimşekli. [Fast Approximation of the Sliced-Wasserstein Distance Using Concentration of Random Projections](https://arxiv.org/abs/2106.15427). NeurIPS 2021.
