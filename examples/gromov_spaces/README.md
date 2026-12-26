# Clouds in different spaces

The sliced Gromov-Wasserstein distance compares clouds of different dimensions, using only the inner products inside each
cloud. Here twelve clouds from three families of shapes have dimensions 3 to 8.

![Three families of shapes, and the distances between twelve clouds](outputs/gromov_spaces.png)

Left: the families. Right: the distances, with the families as blocks on the diagonal, less clear for the blobs.

![A helix, its copy in 8D, and the match of every point](outputs/matching.png)

A cloud in 3D is also matched with its copy in 8D. The colors follow the plan, and most points are sent to the right place along
the helix.

## The key code

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X = rng.standard_normal((100, 3)) * [3, 2, 1]
Q = np.linalg.qr(rng.standard_normal((8, 3)))[0]
Y = X @ Q.T                                                        # the same cloud in 8D

print(st.sliced_gromov_wasserstein(X, Y, rng=0))                   # 0 up to rounding
result = st.sliced_gromov_wasserstein(X, Y, rng=0, return_details=True)
print(result.rotation.shape)                                       # the map found between the two spaces
value, plan = st.lifted_gromov_wasserstein(X, Y, rng=0)            # and a plan between the points
partner = plan.to_dense().argmax(1)                                # the point of Y matched with each point of X
print((partner == np.arange(100)).mean())                          # share of points sent to their own copy
```

## What we see

- Over 10 sets of 12 clouds, the mean distance is 0.031 inside a family and 0.066 between families. The nearest cloud is of
  the same family for 118 of 120 clouds.
- **A simple baseline does almost as well:** the sorted eigenvalues of the covariance matrices get 114 of 120, in almost no
  time. Sliced Gromov-Wasserstein also gives the map between the spaces and a plan between the points.
- The plan sends 91% of the points of the helix to the right place, on average over 15 pairs.

## Run it

```bash
pip install matplotlib pot
pip install mitsuba          # optional, for the pictures in 3D
cd examples/gromov_spaces
python gromov.py                # about 1 min
```

## Details

- Clouds are centered, have the same mean squared norm, and are padded with zeros to dimension 8. So are the eigenvalues.
- The distance uses 30 projections and 2 starts of the search for the map.
- The copy is a random orthonormal map into 8D, with noise of standard deviation 0.02 and the points shuffled. A point is at
  the right place when its partner is the copy of itself or of one of its 5 nearest neighbors. The lifted plan uses 100
  projections and inner products, POT squared distances.

### The matching in numbers

Matching each cloud with its copy, share of points at the right place (mean and range over 15 pairs of 100 points; a random
plan gets 6%):

| method | ring | helix | blobs | time per pair |
|---|---|---|---|---|
| lifted sliced Gromov-Wasserstein | 0.64 (0.51 to 0.78) | 0.91 (0.77 to 0.98) | 0.54 (0.43 to 0.66) | 0.13 s |
| Gromov-Wasserstein (POT) | 0.56 (0.05 to 1.00) | 0.96 (0.43 to 1.00) | 0.96 (0.43 to 1.00) | 0.005 s |
| Gromov-Wasserstein (POT), best of 20 starts | 0.82 (0.11 to 1.00) | 1.00 (0.98 to 1.00) | 1.00 (1.00 to 1.00) | 0.14 s |

- With 20 starts, the POT solver finds almost every place on the helix and the blobs, and the right turn for 10 rings of 15.
  The lifted plan is a first matching from one-dimensional problems.

## Methods and papers

- **Lifted sliced Gromov-Wasserstein** (`st.lifted_gromov_wasserstein`): A. Shahbazi, X. Liu, P. He, S. Kolouri. [Min Generalized Sliced Gromov Wasserstein: A Scalable Path to Gromov Wasserstein](https://arxiv.org/abs/2605.13753). arXiv:2605.13753, 2026.
- **Gromov-Wasserstein solver, for comparison** (`ot.gromov.gromov_wasserstein`): R. Flamary et al. [POT: Python Optimal Transport](https://www.jmlr.org/papers/v22/20-451.html). Journal of Machine Learning Research 22(78), 2021.
- **Sliced inner product Gromov-Wasserstein** (`st.sliced_gromov_wasserstein`): X. Gong, G. Rioux, Z. Goldfeld. [Sliced Inner Product Gromov-Wasserstein Distances](https://arxiv.org/abs/2605.08546). NeurIPS 2026.
- **The first sliced Gromov-Wasserstein distance, for background**: T. Vayer, R. Flamary, N. Courty, R. Tavenard, L. Chapel. [Sliced Gromov-Wasserstein](https://arxiv.org/abs/1905.10124). NeurIPS 2019.
- **Gromov-Wasserstein distance, for background**: F. Mémoli. [Gromov-Wasserstein Distances and the Metric Approach to Object Matching](https://doi.org/10.1007/s10208-011-9093-5). Foundations of Computational Mathematics 11(4), 2011.
