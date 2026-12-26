# Bayesian inference without a likelihood (SW-ABC)

Approximate Bayesian computation (ABC) fits a simulator without a likelihood: it draws parameters from the prior, simulates a
dataset for each, and keeps those that look like the observed one. The sliced Wasserstein distance compares whole datasets, so
no summary statistics are needed.

![Accepted parameters inside the prior, and against the exact posterior](outputs/minimal.png)

Left: of 40,000 prior draws (gray, only 3,000 shown), the 200 closest (blue) sit around the true mean. Right: they have the
right center, with more spread than the exact posterior (orange).

## The key code

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
observed = [1.0, -0.5] + rng.standard_normal((100, 2))                        # data: N(mu, I), mu is unknown

mu = 3 * rng.standard_normal((2000, 2))                                       # draws from the prior
simulated = mu[:, None] + rng.standard_normal((2000, 100, 2))                 # one dataset per draw

theta = st.SphereIID().sample(50, 2, rng=0, like=observed)                    # the same projections for all
distance = st.sliced_wasserstein(observed, simulated, theta=theta)            # (2000,), one batched call
accepted = mu[np.argsort(distance)[:40]]
print(accepted.mean(0), observed.mean(0))
```

The snippet is a smaller version of `minimal_abc.py`. `abc_sw.py` compares it with other distances.

## What we see

- In the small script, the posterior mean is (0.93, -0.40) with ABC and exactly. The spread is 0.19 instead of 0.10: keeping
  the closest draws is not the same as keeping perfect ones.
- On the Gaussian model, ABC-PMC (population Monte Carlo: in rounds, new draws are proposed near the kept ones) fixes most of
  this. The median distance to the exact posterior falls from 0.23 to 0.08.
- On this model, SW is as close to the exact posterior as well chosen summaries ($\mathrm{W}_2$ 0.28 against 0.30, a
  difference below its standard error), and as exact Wasserstein with the same simulations (0.61 and 0.62). One GPU call
  compares many datasets.
- It does not always work: on the g-and-k model (defined by its quantile function, with no tractable likelihood), Wasserstein
  distances almost do not identify g. Quantile summaries do much better.

## Run it

```bash
pip install torch pot matplotlib       # jax is optional, for one timing
cd examples/abc
python minimal_abc.py                  # the short version, a few seconds
python abc_sw.py                       # the comparison, about 5 min with an RTX 3060
```

## Details

### Gaussian model

100 points of $\mathcal{N}(\mu, \sigma^2 I_2)$ with a conjugate prior, 20 observed datasets. Rejection ABC with q = 0.001,
SW with 100 projections shared by all simulations. `summary` is the mean and log variance.

The prior is $\sigma^2 \sim \mathrm{InvGamma}(3, 2)$ and $\mu \mid \sigma^2 \sim \mathcal{N}(0, 4 \sigma^2 I_2)$, and the true values
are drawn from it. The closest 0.1% of the simulations (200 draws) are kept. `mean error` is the distance between the means of
the ABC and exact posteriors. The last row compares two sets of exact draws. The coverage counts 60 intervals, 3 for each of
20 datasets (standard error 0.04 to 0.07).

| method | n_sims | $\mathrm{W}_2$ to exact | mean error | 90% coverage | CI width |
|---|---|---|---|---|---|
| sw | 200k | 0.279 | 0.156 | 0.93 | 0.67 |
| summary (sufficient) | 200k | 0.299 | 0.103 | 0.95 | 0.77 |
| exact posterior | - | 0.053 | 0.004 | 0.85 | 0.35 |

Rejection posteriors are too wide, with intervals about 2x the exact ones. ABC-PMC (10 rounds of
20,000 simulations, the 500 closest kept, 10 datasets) lowers the mean $\mathrm{W}_2$ to exact to 0.09, from 0.50 for rejection
with 200,000 simulations and 500 kept. One dataset makes most of the first mean: 2.72 with rejection, 0.31 with ABC-PMC.

### g-and-k model

Two correlated g-and-k variables, 200 points, truth (A, B, g, k) = (3, 1, 2, 0.5), 10 observed datasets, q = 0.002.
`summary` is the octiles of each variable. The priors are uniform, on [0, 5] for A, B and g and on [0, 1] for k. The correlation
is known. RMSE is the distance of the kept draws from the truth, and `err` the error of the posterior mean.

| method | n_sims | RMSE | err A | err B | err g | err k |
|---|---|---|---|---|---|---|
| sw | 100k | 1.55 | 0.065 | 0.133 | 0.857 | 0.120 |
| wass (on the CPU) | 3k | 1.46 | 0.100 | 0.186 | 0.772 | 0.139 |
| summary (octiles) | 100k | 0.94 | 0.073 | 0.056 | 0.349 | 0.080 |

`wass` is exact $\mathrm{W}_2$, with 3,000 simulations and 6 kept draws. With 3,000 simulations and 40 kept draws for both, SW and
exact $\mathrm{W}_2$ have the same RMSE (1.47 here, and 1.67 for both with the random numbers of another GPU). The parameter g mostly reshapes the bulk, while the tails dominate
$\mathrm{W}_2$, so neither distance identifies it.

## Methods and papers

- **ABC with the sliced Wasserstein distance** (`st.sliced_wasserstein`): K. Nadjahi, V. De Bortoli, A. Durmus, R. Badeau, U. Şimşekli. [Approximate Bayesian Computation with the Sliced-Wasserstein Distance](https://arxiv.org/abs/1910.12815). ICASSP 2020.
- **ABC-PMC**: M. A. Beaumont, J.-M. Cornuet, J.-M. Marin, C. P. Robert. [Adaptive Approximate Bayesian Computation](https://arxiv.org/abs/0805.2256). Biometrika 96(4), 2009.
- **Octiles as summaries of quantile distributions**: C. C. Drovandi, A. N. Pettitt. [Likelihood-free Bayesian estimation of multivariate quantile distributions](https://doi.org/10.1016/j.csda.2011.03.019). Computational Statistics & Data Analysis 55(9), 2011.
