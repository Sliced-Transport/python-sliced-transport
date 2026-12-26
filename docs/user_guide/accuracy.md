# How many projections?

A sliced distance [^rabin2011wasserstein] [^bonneel2015sliced] uses random projections, so it is an estimate. Its error
decreases as $1 / \sqrt L$ with $L$ projections [^nadjahi2020statistical]. You can fix $L$, or ask for an error.

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(500, 3)), rng.normal(size=(400, 3)) + 2

st.sliced_wasserstein(X, Y, n_projections=500, rng=0)        # fixed; the default is 100
st.sliced_wasserstein(X, Y, n_projections="auto", rng=0)     # 5% relative error, 95% confidence
```

## Ask for an error

```python
tol = st.AutoProjections(rtol=0.01, atol=0.0, confidence=0.95, n_min=32, n_max=10_000)
st.sliced_wasserstein(X, Y, n_projections=tol, rng=0)
st.Sliced(st.projections.Circular(1.0), n_projections=tol)(X, Y, rng=0)      # any projection
```

PST adds projections until the estimated Monte Carlo error of the returned value is below the tolerance `rtol` (relative) or
`atol` (absolute). All projections drawn are used in the estimate.

- Set `atol` when the distance may be zero up to noise, for example for two samples of the same distribution.
- A warning is given when `n_max` is reached first.
- Raise `n_min` when a few directions decide the value: a very far point, costs that are the same in nearly all directions
  (as in unbalanced OT of distant clouds), or a large `p` in high dimension. The first projections can miss these directions.
  `n_min=3 / rtol` is a good choice, and values under 10 are too small.
- It works for distances that average the projections, sliced or lifted: any projection, any 1D cost, and the partial,
  unbalanced and trimmed solvers. It does not run inside `jax.jit`.
- Give a number instead for max, min, softmax, optimized projections, `unbalanced_sliced_ot`, sliced Gromov-Wasserstein, SROT,
  `cdf_sliced_wasserstein`, `spherical_sliced_wasserstein_uniform`, plans, and comparisons of many clouds (except
  `vertical_sliced_wasserstein`). Quasi-Monte Carlo samplers [^nguyen2024quasimonte] are not accepted.
- For `vertical_sliced_wasserstein`, the tolerance covers only the error of the projections, not the one of its random
  functions. For a small tolerance, also raise their number, for example `n_features=8192`.

### Orthogonal directions

```python
st.sliced_wasserstein(X, Y, sampler=st.SphereOrthogonal(), n_projections="auto", rng=0)
```

Directions drawn in blocks of $d$ orthogonal ones [^rowland2019orthogonal] can need far fewer projections, or about as many,
depending on the data. For two Gaussian clouds in dimension 30 and a 2% relative error at 95% confidence, the number goes from
9,668 independent directions to 1,022 orthogonal ones when a single axis differs. When all the axes differ, there is little gain
(683 against 618). See the [example](../examples/projection_accuracy.md).

### Estimate the number once

Inside `jax.jit`, or to keep a fixed number in a training loop, estimate the number once:

```python
est = st.estimate_n_projections(X, Y, p=2, rtol=0.01, rng=0)
est.n_projections, est.std, est.half_width           # std of the costs of the projections; error bar of est.value
st.sliced_wasserstein(X, Y, n_projections=est.n_projections, rng=1)
```

The number is itself an estimate, from 64 projections. Raise `n_pilot` when a few directions decide the value.

To get a smaller error with the same number of projections, use better spread directions: {doc}`qmc`.

### Standard error of a value

The costs of the projections give the error of a distance that you already have:

```python
details = st.sliced_cost_details(X, Y, rng=0)                    # the squared distance and its terms
distance = details.value ** 0.5
std_error = details.costs.std(ddof=1) / len(details.costs) ** 0.5 / (2 * distance)
```

This is for `p = 2`. It measures the randomness of the projections only. For that of the data, use a
[permutation test](../examples/two_sample_test.md), by [blocks](../examples/two_sample_test.md#dependent-points-mcmc-and-time-series) if the points are dependent.
PST has no interval for the randomness of the data. Don't use the usual percentile bootstrap when the clouds are close:
resampling adds noise to both clouds, so the distances of the resampled clouds are too large.

(the-mean-difference-is-computed-exactly)=
## The exact mean term

For `p = 2`, the linear projection and the mean reducer, PST uses the exact value of the part due to the difference of the
means. This often needs fewer projections when the means differ (little or no gain when they are equal), and `split_mean=False`
turns it off.

The squared cost of each projection splits into the means and the centred measures:

$$
\mathrm{W}_2^2(P_\theta\sharp\mu, P_\theta\sharp\nu)
= \langle\theta, m_\mu - m_\nu\rangle^2 + \mathrm{W}_2^2(P_\theta\sharp\bar\mu, P_\theta\sharp\bar\nu),
\qquad
\mathbb{E}_\theta \langle\theta, m_\mu - m_\nu\rangle^2 = \frac{\|m_\mu - m_\nu\|^2}{d}.
$$

The average of the first term over the sphere is known, so only the second one is estimated (the split) [^nadjahi2021fast].
By default (`split_mean="auto"`), when the directions are sampled uniformly, PST combines this estimate with the plain average.
This is the lower-bound control variate estimator (LCV-SW) of Nguyen and Ho [^nguyen2024control], with its coefficient kept in
$[0, 1]$.

The table gives the relative standard error of $\mathrm{SW}_2^2$ with 100 projections, measured on 200,000 projections. The two clouds
have 500 points: a sample of $\mathcal{N}(0, I)$, and a copy of it with the spread multiplied by 3 along some axes and the mean shifted
by 2 along the first one.

| Dimension, change of the second cloud | plain average (`False`) | exact mean term (`True`) | default (`"auto"`) |
|---|---|---|---|
| 2, shift and spread along the same axis | 7.7% | **4.2%** | **4.2%** |
| 10, shift and spread along the same axis | 14.1% | **6.2%** | **6.2%** |
| 2, shift along one axis, spread along the other | **0.5%** | 3.8% | **0.5%** |
| 10, shift along one axis, spread along the others | **0.8%** | 1.7% | **0.8%** |

The default follows the better of the two options in every row. See [details](#details) for its other effects.

## Details

### The rule of `"auto"`

With $\mathrm{sd}$ the standard deviation of the per-projection costs and $z$ the normal quantile, projections are added until
$z\, \mathrm{sd} / \sqrt{L} \le$ tolerance. For $\mathrm{SW}_p$ the tolerance is on the distance (delta method for the power
$1/p$). $\mathrm{sd}$ is estimated from the same projections, so the confidence level is approximate.

The projections must be independent, or come in independent blocks as with `st.SphereOrthogonal()`. With orthogonal directions,
$\mathrm{sd}$ and $L$ are those of the means over the blocks. At least 10 blocks of $d$ directions are always drawn, to
estimate the error. With a loose tolerance in high dimension, this can be more projections than with independent directions.

### The weight of the exact mean term

In the last two rows of the table, the directions with a large mean term have a small second term. Their sum varies little, so
the plain average is already precise.

- The coefficient is the one with the smallest variance over the projections, among those in $[0, 1]$.
- The weight is estimated from the same projections, which can shift the value slightly: in our tests on 18 pairs of clouds,
  by at most 0.2% with 30 projections, 0.6% with 10, and 3.2% with only 3.
- `split_mean=True` gives the split and `split_mean=False` the plain average.
- With an explicit `theta` the plain average over these projections is returned. So `rng=0` and the same directions passed as
  `theta` can give slightly different values. Pass `split_mean="estimated"` to use the weighted average there too, for example
  to reproduce a sampled value from `res.theta`.
- The weight depends on the pair of clouds. To compare the distances among several clouds with few projections, such as 10, use
  `split_mean=True` or `False`, which treat all pairs alike.
- In gradients the weight is a constant.
- On a GPU with small batches, the default adds a fixed cost of about 2 ms per call, which `split_mean=False` removes. For
  256 points and 256 projections with gradient, we measured 3.3 ms against 1.0 ms.

## References

[^rabin2011wasserstein]: J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011.

[^bonneel2015sliced]: N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.

[^nadjahi2020statistical]: K. Nadjahi, A. Durmus, L. Chizat, S. Kolouri, S. Shahrampour, U. Şimşekli. [Statistical and Topological Properties of Sliced Probability Divergences](https://arxiv.org/abs/2003.05783). NeurIPS 2020.

[^nguyen2024quasimonte]: K. Nguyen, N. Bariletto, N. Ho. [Quasi-Monte Carlo for 3D Sliced Wasserstein](https://arxiv.org/abs/2309.11713). ICLR 2024.

[^rowland2019orthogonal]: M. Rowland, J. Hron, Y. Tang, K. Choromanski, T. Sarlos, A. Weller. [Orthogonal Estimation of Wasserstein Distances](https://arxiv.org/abs/1903.03784). AISTATS 2019.

[^nadjahi2021fast]: K. Nadjahi, A. Durmus, P. E. Jacob, R. Badeau, U. Şimşekli. [Fast Approximation of the Sliced-Wasserstein Distance Using Concentration of Random Projections](https://arxiv.org/abs/2106.15427). NeurIPS 2021. Proposition 2 gives the split.

[^nguyen2024control]: K. Nguyen, N. Ho. [Sliced Wasserstein Estimation with Control Variates](https://arxiv.org/abs/2305.00402). ICLR 2024. Definitions 3 to 5 give LCV-SW.
