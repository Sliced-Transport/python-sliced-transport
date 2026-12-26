# Outliers and small samples: which quantile estimator?

A few bad rows can dominate a sliced distance, and trimming them helps. `quantile=` trims or smooths the quantile functions
that the distance compares.

![Error against the share of outliers, and two fits to contaminated data](outputs/robust_quantiles.png)

Left: error of the distance when points are replaced by far ones; trimming works while their share is below its level. Middle
and right: a template (blue) aligned with data with 5% of outliers (vermillion); the default loss pulls it toward them.

## The key code

`quantile=` works in `st.Sliced`, `st.sliced_wasserstein` and the other sliced functions, with gradients:

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.standard_normal((2, 200, 5))
Y[:, 0] += 1                                                                  # true distance: 0.51 on these projections
bad = Y.copy()
bad[:10] = 10                                                                 # 5% of the rows are wrong

theta = st.SphereIID().sample(100, 5, rng=rng, like=X)
for rule in (None, st.TrimmedQuantile(0.1), st.KernelQuantile(0.2)):
    distance = st.Sliced(st.Linear(), st.Mean(), quantile=rule)
    print(rule, distance(X, Y, theta=theta), distance(X, bad, theta=theta))
```

| estimator | clean data | 5% wrong rows |
|---|---|---|
| default | 0.57 | 1.85 |
| `TrimmedQuantile(0.1)` | 0.55 | 0.60 |
| `KernelQuantile(0.2)` | 0.56 | 1.24 |

## What we see

- **A few outliers are enough to change the default distance**: with 1% of them, the error is larger than the true distance.
  This is correct for the points that are given. It is only a problem if the outliers are mistakes.
- **Trim more than the share of outliers.** `TrimmedQuantile(0.05)` works up to 4%, and fails at 6% and more.
- **Trimming has a price**: it also removes the true tails ([Details](#outliers)).
- **As a loss, use trimming with a model that has few parameters** ([free points](#free-points)).

## Run it

```bash
pip install torch pot scikit-learn matplotlib
cd examples/robust_quantiles
python robust_quantiles.py            # 1 to 2 minutes on a CPU with 2 threads
```

## Details

### Outliers

The left panel shows the error of the distance for a shift (100 repeats, 200 points, dimension 5).

- For a change of spread without outliers, the error is 0.13 with `TrimmedQuantile(0.1)` and 0.053 with the default.
- `KernelQuantile` reduces the effect of outliers but does not remove it. `LinearQuantile` and `SplineQuantile` are not made
  for outliers.

### Small samples

![Error against the number of points](outputs/small_samples.png)

- With few points, the default distance is too large on average, and smoothing makes it smaller.
- With 1000 points and a real difference in spread, the default is better than `KernelQuantile(0.2)`, whose wide kernel shrinks
  the tails.

### Alignment

A linear map and a shift send a template onto the data. Error of the moved points (RMSE, 8 repeats):

| loss | 0% outliers | 2% | 5% | 8% |
|---|---|---|---|---|
| default, p = 2 | 0.012 ± 0.005 | 0.289 ± 0.013 | 0.617 ± 0.016 | 0.814 ± 0.014 |
| default, p = 1 | 0.011 ± 0.005 | 0.054 ± 0.006 | 0.132 ± 0.011 | 0.310 ± 0.029 |
| `TrimmedQuantile(0.1)`, p = 2 | 0.013 ± 0.004 | 0.054 ± 0.011 | 0.155 ± 0.018 | 0.275 ± 0.031 |

The default with p = 1 gives similar errors to trimming here, so try it first. On clean data, there is no reason to trim.

### Free points

If every point can move freely, some travel toward the outliers also with the trimmed loss, more with more steps: with 5% of
outliers, its exact W2 error is 0.20 after 100 steps and 0.26 after 400 (0.51 and 0.71 for the default).

### Settings

- The clouds are Gaussians in dimension 5, so the true distance on each of the 50 projections is known. Outliers sit around
  (10, ..., 10), all on one side. Bands are two standard errors.
- Alignment: 300 template points of two moons, 500 data points, Adam for 100 steps with 30 new projections per step, trimming
  level 0.1. Bandwidth and trimming level are not tuned.

See the [user guide](../../docs/user_guide/line.md) for all estimators. For a two-sample test with outliers,
see the [Huber function](../orlicz_tails/README.md).

## Methods and papers

- **Sliced Wasserstein distance** (`st.sliced_wasserstein`, `st.Sliced`): N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.
- **Trimmed quantiles** (`st.TrimmedQuantile`): A. Munk, C. Czado. [Nonparametric Validation of Similar Distributions and Assessment of Goodness of Fit](https://doi.org/10.1111/1467-9868.00121). Journal of the Royal Statistical Society B 60, 1998. T. Manole, S. Balakrishnan, L. Wasserman. [Minimax Confidence Intervals for the Sliced Wasserstein Distance](https://arxiv.org/abs/1909.07862). Electronic Journal of Statistics 16, 2022.
- **Linear interpolation** (`st.LinearQuantile`): R. Carpintero Perez, S. da Veiga, J. Garnier, B. Staber. [Gaussian Process Regression with Sliced Wasserstein Weisfeiler-Lehman Graph Kernels](https://arxiv.org/abs/2402.03838). AISTATS 2024.
- **Kernel quantiles** (`st.KernelQuantile`): S. J. Sheather, J. S. Marron. [Kernel Quantile Estimators](https://doi.org/10.1080/01621459.1990.10476214). Journal of the American Statistical Association 85, 1990. M. C. Jones. [Estimating Densities, Quantiles, Quantile Densities and Density Quantiles](https://doi.org/10.1007/bf00053400). Annals of the Institute of Statistical Mathematics 44, 1992.
- **Spline quantiles** (`st.SplineQuantile`): J. A. Gregory, R. Delbourgo. [Piecewise Rational Quadratic Interpolation to Monotonic Data](https://doi.org/10.1093/imanum/2.2.123). IMA Journal of Numerical Analysis 2, 1982. B. Dai, U. Seljak. [Sliced Iterative Normalizing Flows](https://arxiv.org/abs/2007.00674). ICML 2021.
