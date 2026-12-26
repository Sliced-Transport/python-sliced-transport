# Monitor a table that arrives every week

A table arrives in weekly batches. When should we raise an alarm, and which column is the cause? Scale and decorrelate the
columns, then compare each batch with a reference by a sliced distance.

![Weekly score of a monitored table, and alarm rates of five methods](outputs/tabular_drift.png)

Left: one score per week against a threshold learned from the reference; the gray zones are real drifts. Right: how often each
method raises an alarm (higher is better, except for "no drift"). Tests that read one column at a time miss "join".

## The key code

The Mahalanobis projection scales and decorrelates the raw columns in one step:

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
mix = rng.standard_normal((4, 4)) * [1, 10, 100, 0.01]                # four related columns with very different units
ref, week = rng.standard_normal((400, 4)) @ mix, rng.standard_normal((60, 4)) @ mix
week[:, 2] = rng.permutation(week[:, 2])                              # column 2 is joined to the wrong rows

metric = st.projections.Mahalanobis(np.linalg.inv(np.cov(ref.T)))     # the inverse covariance of the reference
print(st.sliced_wasserstein(week, ref, projection=metric, p=1, rng=0))
```

To raise an alarm you also need a threshold. Here it comes from random splits of the reference, and the last lines name the
column:

```python
mean, std = ref.mean(0), ref.std(0)                                   # scaling, from the reference only
values, vectors = np.linalg.eigh(np.corrcoef(ref.T))
keep = values > 1e-8                                                  # leaves out columns that repeat others
W = vectors[:, keep] / np.sqrt(values[keep])                          # makes the scaled columns uncorrelated
theta = st.SphereIID().sample(100, W.shape[1], rng=rng, like=ref)     # 100 mixtures of the columns


def score(A, B):
    return st.sliced_wasserstein((A - mean) / std @ W, (B - mean) / std @ W, theta=theta, p=1, reduce="max")


order = np.stack([rng.permutation(400) for _ in range(300)])          # 300 splits of the reference
threshold = np.quantile(score(ref[order[:, :60]], ref[order[:, 60:]]), 0.99)
print(score(week, ref), ">", threshold)

columns = st.solve_line(((week - mean) / std).T, ((ref - mean) / std).T, cost=1).cost      # one distance per column
best = st.optimize_slices((week - mean) / std @ W, (ref - mean) / std @ W, constraint="sphere").theta[0]
print(columns.round(2), "largest weight: column", np.abs(W @ best).argmax())
```

The score of the week is 3.23 and the threshold is 0.54. No column moved much on its own (0.13 to 0.29), and the best
mixture points to column 2, the shuffled one.

For your own table, first remove the constant columns. The Mahalanobis projection also needs columns that don't repeat each
other: of one-hot columns, leave out one per group.

## What we see

The [table of alarm rates](#alarm-rates) uses batches of 60 rows. "Join" means that one column is shuffled between the rows.

- **Scale the columns first, and decorrelate them.** The area has a standard deviation of 352, and the fractal dimension 0.007.
  Without scaling, the distance only sees the area, and it finds none of the drifts. On the scaled columns it finds at most
  0.10 of them. After decorrelation it finds more of all of them, and at least 99% of the fully broken joins.
- **Columns and mixtures together are the best single score for all four drifts.** It finds each of them in at least 0.36 of
  the batches (0.31 to 0.37 with three other seeds). The other methods miss at least one drift, or find it in at most 0.19 of the batches.
- **If you only expect drifts of single columns, use the 1D distances of the columns alone.** They find more of them than the
  mixtures do. For a pure shift, the mean difference is as good and simpler.
- **Which column?** After an alarm, the right column is named in 95% (shift), 96% (spread), 75% (join, 50%) and 88% (join,
  100%) of the cases, from 38, 24, 55 and 60 alarms.

## Run it

```bash
pip install scipy scikit-learn matplotlib
cd examples/tabular_drift
python tabular_drift.py            # about 1 min on a CPU with 2 threads
```

## Details

### Alarm rates

Means over 240 batches of 60 rows. Standard errors are at most 0.044. The target for "no drift" is 0.01.

| method | no drift | shift of one column | spread of one column | join, 50% of the rows | join, 100% |
|---|---|---|---|---|---|
| SW, raw columns | 0.037 | 0.037 | 0.037 | 0.037 | 0.037 |
| SW, scaled columns | 0.013 | 0.10 | 0.046 | 0.013 | 0.025 |
| SW, decorrelated columns | 0.013 | 0.37 | 0.19 | 0.72 | **1.00** |
| SW, raw columns, Mahalanobis projection | 0.017 | 0.41 | 0.092 | 0.58 | 0.99 |
| largest distance, columns + mixtures | 0.025 | 0.60 | 0.36 | **0.91** | **1.00** |
| largest distance, columns alone | 0.008 | **0.83** | **0.55** | 0.008 | 0.008 |
| mean difference | 0.008 | **0.83** | 0.008 | 0.008 | 0.008 |
| Kolmogorov-Smirnov test of each column | 0.004 | 0.70 | 0.029 | 0.004 | 0.004 |
| correlation difference | 0.013 | 0.013 | 0.013 | 0.47 | **1.00** |

- For a fully broken join, correlation matrices are enough; with half of the rows, projections find 0.91 and correlations 0.47.
- The rates depend on the 100 random directions. This is why the decorrelated columns and the Mahalanobis projection, which use
  different directions but otherwise compare the same clouds, have different rates. With ten other sets of directions, the join of
  50% of the rows is found in 0.40 to 0.84 of the batches by SW on the decorrelated columns, and in 0.80 to 0.93 by columns +
  mixtures.
- The score of the figure has 0.025 false alarms (standard error 0.010), about one in 40 weeks.

### Settings

- Eight columns of the scikit-learn breast cancer table: 300 reference rows, batches of 60 from the others.
- Shift: texture by 0.6 standard deviations. Spread: smoothness by 1.6. Join: concavity shuffled between rows.
- Threshold: 99% quantile over 300 splits of the reference. Scores use p = 1 and 100 random mixtures.
- p = 1 and the decorrelation were chosen after looking at these alarm rates, so they may be slightly optimistic.

See also [changed directions](../changed_directions/README.md) and [streams](../streaming/README.md).

## Methods and papers

- **Sliced Wasserstein distance** (`st.sliced_wasserstein`): N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.
- **Max-SW** (`st.sliced_wasserstein(reduce="max")` over given projections, `st.optimize_slices(constraint="sphere")`): I. Deshpande, Y.-T. Hu, R. Sun, A. Pyrros, N. Siddiqui, S. Koyejo, Z. Zhao, D. Forsyth, A. Schwing. [Max-Sliced Wasserstein Distance and Its Use for GANs](https://arxiv.org/abs/1904.05877). CVPR 2019.
- **SW with the Mahalanobis projection** (`st.projections.Mahalanobis`): C. Bonet, L. Drumetz, N. Courty. [Sliced-Wasserstein Distances and Flows on Cartan-Hadamard Manifolds](https://arxiv.org/abs/2403.06560). Journal of Machine Learning Research 26(32), 2025.
- **Kolmogorov-Smirnov test, for comparison**: N. Smirnov. [Table for Estimating the Goodness of Fit of Empirical Distributions](https://doi.org/10.1214/aoms/1177730256). Annals of Mathematical Statistics 19(2), 1948.
- **One test per column with the Bonferroni correction, for comparison**: S. Rabanser, S. Günnemann, Z. C. Lipton. [Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift](https://arxiv.org/abs/1810.11953). NeurIPS 2019.
