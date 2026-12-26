# Diverse subsets of distributions with a DPP

A determinantal point process (DPP), a random choice where similar items rarely appear together, picks 12 distributions out
of 300 that are not nearly the same. The similarity comes from the sliced Wasserstein distance.

![Uniform sample, k-DPP sample, and the smallest distances](outputs/dpp_samples.png)

Gray: all distributions. Colored: the chosen ones. The uniform sample (left) picks near duplicates, the DPP (middle) does not.

## The key code

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
clouds = [rng.normal(rng.uniform(-2, 2, 2), 1, (200, 2)) for _ in range(30)]      # 30 distributions

K = st.sliced_wasserstein_kernel(clouds, gamma=1.0, n_projections=50, rng=0)      # exp(-gamma SW_2^2), (30, 30)
```

A subset S has a probability proportional to `det(K_S)`. `sample_kdpp(K, k, rng)` in the script samples k items. The script
uses 300 ellipses of 2,000 points.

## What we see

Averages over 500 samples:

| | ellipses, uniform | ellipses, k-DPP | digits, uniform | digits, k-DPP |
|---|---|---|---|---|
| smallest distance in the sample | 0.098 | 0.140 | 0.042 | 0.046 |
| largest gap (distance from any distribution to the sample) | 0.474 | 0.421 | 0.106 | 0.101 |

- The gain is clear with near duplicates, as among the ellipses. The digits are already diverse, and the k-DPP adds about 10%.
- Distributions need enough points: with 100 per ellipse instead of 2,000, sampling noise hides the near duplicates.

## Run it

```bash
pip install scikit-learn matplotlib
cd examples/dpp_distributions
python dpp.py            # about 3 s
```

## Details

The data are 300 ellipses (12 chosen) and 250 digits (10 chosen). The bandwidth gamma is the one with the most spread pilot
samples, and the results use new samples.

## Methods and papers

- **Sliced Wasserstein kernel and embedding** (`st.sliced_wasserstein_kernel`, `st.sliced_wasserstein_embedding`): S. Kolouri, Y. Zou, G. K. Rohde. [Sliced Wasserstein Kernels for Probability Distributions](https://arxiv.org/abs/1511.03198). CVPR 2016.
- **Distributional DPP**: K. Nguyen, Y. Ni, E. Juarez-Colunga, P. Mueller. [Distributional Determinantal Point Process for Repulsive Clustering of Distributions](https://arxiv.org/abs/2607.21847). arXiv:2607.21847, 2026.
- **k-DPP sampler**: A. Kulesza, B. Taskar. [Determinantal Point Processes for Machine Learning](https://arxiv.org/abs/1207.6083). Foundations and Trends in Machine Learning 5(2-3), 2012.
