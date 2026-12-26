# Which projections should be used?

Optimized directions give larger lower bounds of the exact cost than random ones, when two clouds in high dimension differ in
a few directions. Max-SW and Optimal Sliced Wasserstein (OSW) search for the directions, and weights, that make the distance
largest.

![Lower bounds as shares of the exact cost, for three pairs of clouds](outputs/lower_bounds.png)

Every bar is a lower bound of the exact squared distance between two samples in dimension 30. Longer is tighter.

## The key code

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.standard_normal((2, 500, 30))
Y[:, 0] += 2                                             # the clouds differ along one axis only

print(st.optimal_sliced_wasserstein(X, Y))               # OSW, 30 optimized projections: 2.41
print(30 ** 0.5 * st.sliced_wasserstein(X, Y, rng=0))    # random projections on the same scale: 2.09
print(st.max_sliced_wasserstein(X, Y))                   # one optimized direction: 2.03

result = st.optimize_slices(X, Y)                        # OSW with its details
print(result.theta.shape, result.costs.shape)            # the projections, and the squared distance along each one
other = st.optimal_sliced_wasserstein(X, Y, init="random", rng=0)    # another start: keep the larger value
```

## What we see

Share of the exact squared distance between the samples:

| | shift and scale | two circles | same mean and covariance |
|---|---|---|---|
| OSW, 30 projections | 0.62 | 0.57 | 0.16 |
| OSW, 30 projections, random start | 0.61 | 0.57 | 0.40 |
| Max-SW | 0.51 | 0.29 | 0.08 |
| nonlinear OSW | 0.62 | 0.57 | 0.40 |
| Gaussian bound, closed formula | 0.61 | 0.55 | 0 |
| d x SW, random projections | 0.51 | 0.39 | 0.07 |
| SW, random projections | 0.02 | 0.01 | 0.002 |

- **OSW nearly reaches the cost of the coordinates that differ** (0.62, 0.57 and 0.41 of the total; on the third pair, from a
  random start). The rest is sampling noise in the other coordinates.
- **Means and covariances often suffice.** The closed Gaussian formula almost ties OSW on two pairs, and is zero on the third.
- **The start matters.** On the third pair the default start stops at 0.16, and a random start reaches 0.40.
- One optimized direction is not enough when the difference lives in two or three.

![Lower bounds for growing dimension, for two pairs of clouds](outputs/dimension.png)

The same lower bounds from dimension 3 to 100, average of 3 runs: OSW is the largest of the three at every dimension.

## Run it

```bash
pip install torch pot matplotlib
cd examples/optimized_slicing
python optimized.py            # lower bounds, about 2 min
python small_pairs.py          # four small pairs, a few seconds
python nonlinear.py            # linear against nonlinear projections, about 90 s on a GPU
python held_out.py             # new samples, about 30 s
```

## Details

- Lower bounds: 1,000 points, randomly rotated. "Shift and scale" changes three coordinates. "Two circles" have radius 1 and
  3 and the same mean. In the third pair, two coordinates of one cloud have two clusters each, and the other cloud is
  Gaussian with the same sample mean and covariance.
- OSW maximizes the sum of squared 1D distances over direction matrices with operator norm at most 1, which keeps it below the
  exact cost. It finds a local maximum.
- SW is at most 1/30 of the exact cost. d x SW, with d = 30, is still a lower bound and is the fair comparison.

### Four small pairs

![Four pairs of clouds in the plane, the distance along every direction, and the projections of OSW](outputs/small_pairs.png)

The curves show the squared 1D distance along every direction, and the orange dots the 12 projections of OSW, sized by
weight, from the best of 5 random starts. Squared distances:

- **Gaussian**, stretched along one axis and squeezed along the other: Max-SW 1.36, OSW 1.51, exact 1.54.
- **Triangle**: OSW reaches the exact value 1.0.
- **Crossing**: one direction gives 144, two are exact (160).
- **Circle and center**: directions hardly see the difference (OSW 0.013, exact 0.1). Nonlinear OSW does, see below.

### When do nonlinear projections help?

![Level lines of a learned nonlinear projection on two pairs, and shares of the exact cost on five pairs](outputs/nonlinear.png)

Gray lines are level lines of one learned function. Shares of the exact squared distance for 1,000 points, as the mean over 5 random starts
(the smallest and largest value in parentheses when they differ):

| | circle and center | rings | mixture | rotation | heavy tails |
|---|---|---|---|---|---|
| OSW | 0.13 | 0.49 | 0.71 | 0.61 | 0.48 |
| nonlinear OSW, dist | 0.71 (0.51–0.98) | 0.73 (0.65–0.84) | 0.71 | 0.61 | 0.48 |
| nonlinear OSW, net | 0.93 (0.92–0.95) | 0.73 (0.66–0.84) | 0.72 (0.72–0.73) | 0.61 | 0.48 |

- **They help most when the difference is not linear**, as with circles or rings.
- **They do not lose elsewhere**: one training starts at the linear solution, and the larger value is kept.
- **The start matters** on circles and rings. `n_starts=5` trains from five random starts and keeps the best.
- **They cost more**: 10 to 15 s per pair with the network on an RTX 3060, against less than 1 s for linear OSW. Use
  `sliced_transport.nonlinear.nonlinear_osw` (PyTorch).

### New samples

![The hidden plane, a random projection, an optimized projection, and the squared distance on new points](outputs/held_out.png)

Projections optimized on one pair are used on 10 new pairs of 1,000 points that differ only in a hidden plane (Y is shifted by
1 along one axis, with standard deviation 0.5 along the other). The table gives the squared distance on the new points, divided by the
true value 1.25:

| d | OSW, 2 projections | Max-SW | d x SW, random |
|---|---|---|---|
| 2 | 1.00 | 0.79 | 0.93 |
| 10 | 0.99 | 0.78 | 0.86 |
| 50 | 0.91 | 0.75 | 1.06 |
| 100 | 0.83 | 0.68 | 1.28 |
| 200 | 0.57 | 0.54 | 1.85 |

- **OSW recovers both directions of the plane**, and 91% or more of the true value up to dimension 50. In dimension 200, 1,000 points are
  few to learn the plane.
- **Random projections add the noise of all the coordinates**: their value grows with the dimension.
- **To only detect a difference, one direction is enough.** In dimension 200, the distance of Max-SW and of a learned distribution
  (distributional SW) is 10 to 11 times that between two samples of the same distribution, that of OSW 8 times, and that of random
  projections 1.4 times.
- **For new samples, learn few projections**, for example `n_projections=2`, from several starts. All d of them are for the lower bound of
  the exact cost, as in the first table.

## Methods and papers

- **Optimal sliced Wasserstein (OSW)** (`st.optimal_sliced_wasserstein`, `st.optimize_slices`): K. Nguyen. [Optimal Sliced Wasserstein via Slicing Measures](https://arxiv.org/abs/2612.38371). arXiv:2612.38371, 2026.
- **Max-SW** (`st.max_sliced_wasserstein`): I. Deshpande, Y.-T. Hu, R. Sun, A. Pyrros, N. Siddiqui, S. Koyejo, Z. Zhao, D. Forsyth, A. Schwing. [Max-Sliced Wasserstein Distance and Its Use for GANs](https://arxiv.org/abs/1904.05877). CVPR 2019.
- **Max-K-SW** (`st.max_k_sliced_wasserstein`): B. Dai, U. Seljak. [Sliced Iterative Normalizing Flows](https://arxiv.org/abs/2007.00674). ICML 2021.
- **Observable Wasserstein** (`st.nonlinear.observable_wasserstein`): E. Lopes dos Santos, L. V. Mauri, W. Mio, T. Needham. [The Observable Wasserstein Distance](https://arxiv.org/abs/2605.09916). arXiv:2605.09916, 2026.
- **Distributional SW**: K. Nguyen, N. Ho, T. Pham, H. Bui. [Distributional Sliced-Wasserstein and Applications to Generative Modeling](https://arxiv.org/abs/2002.07367). ICLR 2021.
- **Sliced Wasserstein (SW), for comparison** (`st.sliced_wasserstein`): J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011. N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.
- **Gaussian bound**: M. Gelbrich. [On a Formula for the L2 Wasserstein Metric between Measures on Euclidean and Hilbert Spaces](https://doi.org/10.1002/mana.19901470121). Mathematische Nachrichten 147(1), 1990.
