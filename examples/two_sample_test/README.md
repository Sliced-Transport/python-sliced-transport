# Do two samples come from the same distribution?

A permutation test makes no assumption on the distributions. If two samples are alike, shuffling the points between them
changes nothing; a distance larger than after almost all shuffles shows a difference. The sliced Wasserstein distance is
cheap to compute for many shuffles.

**The points must be independent.** For dependent samples, such as MCMC draws or time series, shuffling single points rejects
far too often: [shuffle whole blocks or chains](#dependent-points-mcmc-and-time-series).

![Distances after shuffles and observed distance, for three pairs of samples](outputs/minimal.png)

Blue: distances after 999 shuffles. Orange: the observed distance, in the middle when the distributions are the same and to
the right when one is shifted or wider.

## The key code

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X = rng.standard_normal((200, 10))
Y = 1.15 * rng.standard_normal((200, 10))                                  # 15% wider

Z = np.concatenate([X, Y])
theta = st.SphereIID().sample(100, 10, rng=0, like=Z)                      # 100 random directions, for every shuffle
shuffled = Z[np.stack([rng.permutation(400) for _ in range(999)])]         # (999, 400, 10)

observed = st.sliced_wasserstein(X, Y, theta=theta)
null = st.sliced_wasserstein(shuffled[:, :200], shuffled[:, 200:], theta=theta)      # one batched call
print("p-value:", (1 + np.sum(null >= observed)) / 1000)          # 0.009
```

`minimal_two_sample.py` draws the figure with this code and other random samples. `two_sample.py` compares eight statistics.

`scipy.stats.permutation_test` gives the same test with `vectorized=True`, `axis=0`, `alternative="greater"` and this statistic:
`lambda x, y, axis: st.sliced_wasserstein(np.moveaxis(x, axis, -2), np.moveaxis(y, axis, -2), rng=0)`.

## What we see

The *level* is the share of equal pairs that a test rejects, and the *power* the share of different pairs that it finds.
Max-SW is the largest projection, EBSW (energy-based SW) puts more weight on large costs, and MMD (maximum mean discrepancy) is
a kernel distance.

- In the small script, p = 0.695 for equal distributions, 0.002 for a shift of 0.3 along one of ten axes, and 0.001 for a
  spread that is 15% larger. These are single samples. Over 500 new samples of each kind, the test at level 0.05 finds the
  shift in 45% and the larger spread in 89%. It rejects 5% of the equal pairs.
- In the long comparison, all tests keep the level: they reject 5% to 6% of the time when nothing differs, on average over
  six settings (2% to 9% in single ones, with 300 datasets each).
- No statistic wins everywhere. SW is the best for a change of scale (power 0.95 against 0.63 for MMD and 0.58 for the
  energy distance, with 200 points in dimension 50 and a spread that is 10% larger). For a shift, energy distance and MMD are
  about as good, or slightly better. Max-SW is the best of the sliced
  and kernel tests for a change of correlation.
- The number of projections matters in high dimension: in dimension 50, 50 projections are clearly worse than 500.

## Run it

```bash
pip install torch pot scipy matplotlib       # jax is optional, for one timing
cd examples/two_sample_test
python minimal_two_sample.py                 # the short version, a few seconds
python two_sample.py                         # the comparison, about 4.5 min on an RTX 3060
```

## Details

### Dependent points: MCMC and time series

Shuffle whole blocks, longer than the dependence, or whole chains. With whole chains, use at least 4 per sample: with 3, the
smallest possible p-value is 0.1. Choose a block that divides the length of the chains.

```python
def block_test(X, Y, block, n_perm=199, seed=0):
    rng = np.random.default_rng(seed)
    k, m = len(X) // block, len(Y) // block                      # blocks per sample
    Z = np.concatenate([X[:k * block], Y[:m * block]])
    theta = st.SphereIID().sample(50, Z.shape[1], rng=seed, like=Z)
    blocks = np.arange(len(Z)).reshape(-1, block)

    def distance(order):
        return st.sliced_wasserstein(Z[order[:k].ravel()], Z[order[k:].ravel()], theta=theta)

    observed = distance(blocks)
    null = [distance(rng.permutation(blocks)) for _ in range(n_perm)]
    return (1 + np.sum(np.array(null) >= observed)) / (1 + n_perm)
```

On 100 pairs of chains with the same distribution (1,000 draws, autocorrelation 0.9), at the 5% level, shuffling single draws
rejected 99 times in dimension 2 and 100 times in dimension 5, and shuffling blocks of 100 draws 4 and 8 times. Pool
`(chains, draws, parameters)` arrays with `reshape(-1, d)`. With weights, shuffle them with the rows, and divide those of each
group by their sum.

### Settings of the comparison

- 200 shuffles per test. Level: 300 datasets without any difference per cell. Power: 60 datasets per point.
- Alternatives to N(0, I_d): a shift of norm delta along 1/sqrt(d), a scale 1 + delta, or a correlation rho between all
  coordinates. d is 2, 10 or 50, and n is 50 or 200.
- SW uses 50 or 500 projections, and Max-SW is the largest of the 500 random ones. MMD has a Gaussian kernel with the median
  bandwidth. Exact $\mathrm{W}_2$ is run for n = 50.
- All shuffles share the projections, so the p-value is exactly valid.
- EBSW uses `Softmax()` with its default temperature. A smaller one puts more weight on the projections that differ most.

## Methods and papers

- **Sliced Wasserstein (SW)** (`st.sliced_wasserstein`): J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter
  and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011. N. Bonneel, J. Rabin, G.
  Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3).
  Journal of Mathematical Imaging and Vision 51(1), 2015.
- **Max-SW** (`st.Max`): I. Deshpande, Y.-T. Hu, R. Sun, A. Pyrros, N. Siddiqui, S. Koyejo, Z. Zhao, D. Forsyth, A. Schwing.
  [Max-Sliced Wasserstein Distance and Its Use for GANs](https://arxiv.org/abs/1904.05877). CVPR 2019.
- **Energy-based SW (EBSW)** (`st.Softmax`): K. Nguyen, N. Ho. [Energy-Based Sliced Wasserstein
  Distance](https://arxiv.org/abs/2304.13586). NeurIPS 2023.
- **Energy distance, for comparison**: G. J. Székely, M. L. Rizzo. [Energy Statistics: A Class of Statistics Based on
  Distances](https://doi.org/10.1016/j.jspi.2013.03.018). Journal of Statistical Planning and Inference 143(8), 2013.
- **Maximum mean discrepancy (MMD), for comparison**: A. Gretton, K. M. Borgwardt, M. J. Rasch, B. Schölkopf, A. Smola. [A
  Kernel Two-Sample Test](https://www.jmlr.org/papers/v13/gretton12a.html). Journal of Machine Learning Research 13, 2012.
