# Two-sample tests with the Huber function

Do two samples come from the same distribution? A few points very far away can hide the answer. The Huber function is quadratic
for the usual displacements and linear beyond, so these points count less and the test finds the real difference more often.

![One pair of samples, and the power of the permutation tests](outputs/orlicz_tails.png)

Left: both samples have a few points far away, and only the second one has the small group. Right: how often each test finds it.

## The key code

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.standard_normal((2, 1000, 2))
X[:4], Y[:4] = 20 * rng.standard_normal((2, 4, 2))               # a few points far away in both samples
Y[4:34] = [6, 0] + 0.3 * rng.standard_normal((30, 2))            # the group to find

Z, huber = np.concatenate([X, Y]), st.costs.HuberN()
orders = [np.arange(2000)] + [rng.permutation(2000) for _ in range(99)]
values = [st.sliced_orlicz_wasserstein(Z[o[:1000]], Z[o[1000:]], phi=huber, n_projections=64, rng=0) for o in orders]
print("p-value:", np.mean(np.array(values) >= values[0]))         # small: the samples differ
```

## What we see

Rejection rate at level 0.05, over 500 repetitions (the highest of each row in bold):

| points per sample | $\mathrm{SW}_{1}$ | $\mathrm{SW}_{1.25}$ | $\mathrm{SW}_{1.5}$ | $\mathrm{SW}_{2}$ | $\mathrm{SW}_{4}$ | Huber, $\delta = 1$ | Huber, $\delta = 2$ |
|---|---|---|---|---|---|---|---|
| 250 | 0.20 | 0.26 | 0.35 | **0.39** | 0.26 | 0.27 | 0.38 |
| 500 | 0.32 | 0.36 | 0.36 | 0.32 | 0.16 | 0.44 | **0.48** |
| 1,000 | 0.48 | 0.40 | 0.27 | 0.16 | 0.09 | **0.61** | 0.56 |
| 1,500 | 0.76 | 0.58 | 0.33 | 0.14 | 0.09 | **0.85** | 0.78 |

- **From 500 points on, the Huber function gives the best test.** With 1,000 points, it finds the group in 61% of the repetitions
  ($\delta = 1$), against 48% for the best $\mathrm{SW}_p$.
- **SW needs another p at each size.** The best one goes from 2 with 250 points, where a sample has one far point on
  average, to 1 with 1,500 points. The Huber function with $\delta = 2$ is above the best $\mathrm{SW}_p$, or within 0.01 of it, at
  every size.
- The standard error of a rate is at most 0.023. The gain of $\delta = 1$ over the best $\mathrm{SW}_p$, on the same data, is 0.08 to 0.12
  from 500 points on, with a standard error of at most 0.02.

## Run it

```bash
pip install torch matplotlib
cd examples/orlicz_tails
python orlicz.py            # about 9 min on an RTX 3060
```

## Details

- Both samples are standard Gaussians in the plane, with 0.4% of the points at a distance of 20 to 25 in a random direction. In the
  second sample, 2% of the points are in the group at (6, 0).
- All tests use the same data, 99 permutations and 64 projections. Without the group, they reject in 5% to 7% of the
  repetitions (500 points), near the level of 5%.
- $\delta$ is the threshold between the quadratic and the linear part. It applies to the displacement divided by the distance itself, so it
  has no unit; 1 is the default of `st.costs.HuberN`.
- To give more weight to the large displacements instead, use the default $\exp(t^2) - 1$ or `st.costs.PowerN(4)`; see the
  [user guide](../../docs/user_guide/orlicz.md).

**Your own cost** can be any convex function of the displacement:

```python
own = st.Sliced(st.Linear(), st.Mean(), cost=lambda z: (abs(z) > 1) * (abs(z) - 1) ** 2)       # any convex function
print(own(X, Y, rng=0))                                          # moves shorter than 1 are free
```

The values are costs, without a root (1,000 points in dimension 5, 200 projections):

| second sample | $\mathrm{SW}_2^2$ | own cost |
|---|---|---|
| no change | 0.0048 | 0.0000011 |
| all points moved by 0.8 | 0.13 | 0.0000289 |
| 1% of the points moved by 8 | 0.041 | 0.017 |

## Methods and papers

- **Sliced Orlicz-Wasserstein, also with the Huber function** (`st.sliced_orlicz_wasserstein`, `st.Orlicz`, `st.costs.HuberN`): B. T. Tran, K. Nguyen. [Sliced
  Orlicz-Wasserstein](https://arxiv.org/abs/2609.32847). arXiv:2609.32847, 2026.
- **Sliced Wasserstein (SW), for comparison** (`st.sliced_wasserstein`): J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011. N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.
