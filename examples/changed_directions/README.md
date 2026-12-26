# Which directions changed between two datasets?

Did anything change between two datasets with the same features, and in which direction? Learn projections where they differ on
one half of the data, and test them on the other half. This is one comparison; for repeated batches, see
[drift in a table](../tabular_drift/README.md).

![Held-out points on the learned direction, and rejection rates of six tests](outputs/changed_directions.png)

Top: held-out points along the learned direction; dataset 2 is wider. Below: how often each test finds a difference (higher is
better, except for "none" and 0%, where the rate should stay near 0.05). All eight tests are in the table below.

## The key code

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.standard_normal((2, 200, 20))
Y[:, 0] *= 2                                                         # only the spread of feature 0 changes

best = st.optimize_slices(X[:100], Y[:100], constraint="sphere")     # learn one direction on the first half
print("largest weight: feature", np.abs(best.theta[0]).argmax())
print("in-sample distance:", st.max_sliced_wasserstein(X[:100], Y[:100]))   # use the test half for evidence

Z = np.concatenate([X[100:], Y[100:]])                               # test on the second half
order = np.stack([rng.permutation(200) for _ in range(999)])
observed = st.sliced_wasserstein(Z[:100], Z[100:], theta=best.theta)
null = st.sliced_wasserstein(Z[order[:, :100]], Z[order[:, 100:]], theta=best.theta)
print("held-out distance:", observed)
print("p-value:", (1 + np.sum(null >= observed)) / 1000)
```

This prints feature 0 and p = 0.001.

## What we see

Share of 100 dataset pairs where each test rejects at level 0.05. Every method learns on one half and tests on the other,
except the two "all data" rows. The columns are described in [Details](#details).

| | none | shift | spread | shape | one feature | cancer 0% | cancer 5% | cancer 10% | cancer 20% |
|---|---|---|---|---|---|---|---|---|---|
| OSW, two projections | 0.02 | 0.98 | **0.99** | 0.04 | 0.93 | 0.08 | 0.22 | 0.81 | 0.99 |
| Max-SW, one projection | 0.04 | 0.99 | 0.85 | 0.05 | 0.95 | 0.06 | 0.21 | 0.77 | **1.00** |
| mean difference | 0.04 | 0.99 | 0.08 | 0.11 | 0.98 | 0.08 | 0.11 | 0.33 | 0.92 |
| logistic classifier | 0.07 | 0.99 | 0.09 | 0.12 | 0.98 | 0.07 | 0.11 | 0.19 | 0.67 |
| forest classifier | 0.08 | 0.90 | 0.41 | 0.06 | 0.90 | 0.04 | 0.08 | 0.15 | 0.68 |
| KS per feature | 0.07 | 0.56 | 0.05 | 0.05 | 0.98 | 0.02 | 0.04 | 0.13 | 0.33 |
| KS, all data | 0.05 | 0.94 | 0.09 | 0.08 | **1.00** | 0.01 | 0.03 | 0.13 | 0.71 |
| SW, all data | 0.03 | **1.00** | 0.67 | 0.04 | **1.00** | 0.07 | **0.45** | **0.99** | **1.00** |

- **OSW finds more of what changed.** When the spread of two directions changes, its two projections contain 68% of the changed
  subspace, and the one of Max-SW 36%. The test rejects 99% of the time with OSW and 85% with Max-SW.
- When nothing differs, all tests reject 1% to 8% of the time. The change of shape is hard for all of them.
- **Do not compare the in-sample distance with shuffles on the same projection.** When nothing differs, the squared Max-SW is
  0.54 on the learning half and 0.05 on the test half, and such a test rejects 100% of these synthetic pairs.
- **To know which directions changed, look at the learned projections.** Among the tests that learn on one half, they
  do best on spread and malignant samples.
- **If you only need a p-value, SW with random projections is simpler**, and finds a few malignant samples more often.

## Run it

```bash
pip install scipy scikit-learn matplotlib
cd examples/changed_directions
python changed.py            # about 4 min on a CPU with 2 threads
```

## Details

- **Limit:** 100 points per half are few in dimension 20. Read the learned direction as a hint.
- Synthetic data: 200 points per dataset from N(0, I) in dimension 20. Two coordinates change, then a random rotation hides
  them. Shift: 0.6 in each. Spread: factor 1.7. Shape: two bumps at -0.95 and 0.95, same mean and covariance. "One feature" is
  a shift of 0.8 of the first feature, without rotation.
- Cancer data (the breast cancer table of scikit-learn): 30 features, 150 samples per dataset. Dataset 1 is benign; dataset 2 has 0% to 20% malignant samples. The
  repeats draw from the same 569 samples.
- Features are divided by their spread in the learning half. Tests use 199 shuffles of the test half. The p-values of
  the Kolmogorov-Smirnov test (KS) are multiplied by the number of features. The standard errors are at most 0.05.
- OSW is `optimize_slices` with 2 projections, the number of directions that change in the synthetic data. Max-SW has one, with
  `constraint="sphere"`. Both keep the best of 4 starts of the search.
- "Contain 68% of the subspace": the mean squared length of the two changed directions after projection onto the span of the learned ones.
- With 20% malignant samples, the largest weights are on area, radius and perimeter.

## Methods and papers

- **Optimal sliced Wasserstein (OSW)** (`st.optimize_slices`): K. Nguyen. [Optimal Sliced Wasserstein via Slicing Measures](https://arxiv.org/abs/2612.38371). arXiv:2612.38371, 2026.
- **Max-SW** (`st.optimize_slices(constraint="sphere")`): I. Deshpande, Y.-T. Hu, R. Sun, A. Pyrros, N. Siddiqui, S. Koyejo, Z. Zhao, D. Forsyth, A. Schwing. [Max-Sliced Wasserstein Distance and Its Use for GANs](https://arxiv.org/abs/1904.05877). CVPR 2019.
- **Classifier two-sample tests, for comparison**: D. Lopez-Paz, M. Oquab. [Revisiting Classifier Two-Sample Tests](https://arxiv.org/abs/1610.06545). ICLR 2017.
