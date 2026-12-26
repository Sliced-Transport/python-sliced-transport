# Data on manifolds: hyperbolic space and covariance matrices

The same PST calls work on curved spaces, with projections adapted to their geometry: here hyperbolic space, where trees fit
well, and covariance matrices.

![Flow in the Poincaré disk, and growth of the distances between sessions of covariance matrices](outputs/manifold_data.png)

Left: points flow from the center of the Poincaré disk to the leaves of a tree. Right: growth ratios, how many times the
distance between two recording sessions grows when the second one changes (medians and ranges over 10 pairs). Gray is the
usual sliced distance, on plain vectors.

## The key code

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X = 0.2 * rng.standard_normal((200, 2)).clip(-3, 3)                     # points in the unit disk
Y = X + [0.3, 0.0]
print(st.sliced_wasserstein(X, Y, projection=st.projections.Poincare("busemann"), rng=0))

Z = rng.standard_normal((2, 50, 100, 3))                                # 2 sessions of 50 signals with 3 channels
A, B = np.swapaxes(Z, -1, -2) @ Z / 100 * np.array([1.0, 2.0])[:, None, None, None]     # covariance matrices
print(st.sliced_wasserstein(A.reshape(50, 9), B.reshape(50, 9),         # one matrix per row
                            projection=st.projections.SPDAffineInvariant(), rng=0))
```

## What we see

- **Poincaré disk.** The exact $\mathrm{W}_2$ distance to the target sample falls from 2.63 to 0.39. This is overfitting: to a
  held-out sample it falls from 2.62 to 1.47, about the 1.51 between two fresh samples.
- **Covariance matrices.** The raw distances grow with the size of the change: for `SPDAffineInvariant`, from 0.17 to 0.46, against
  0.155 without change. For the smallest change, the log-Euclidean distance is 0.152 against 0.155 without change, and the
  Euclidean one 0.16 against 0.29.
- **All four distances detect the larger changes**, and the matrix projections react more strongly. For the smallest change the
  medians are about the same, and the Euclidean distance misses one pair of 10.
- **The pair in the figure is one sample.** In 15 other pairs, the log-Euclidean and affine-invariant distances always grow
  for the smallest change, and the Euclidean distance grows in 13.
- **Plans.** The plan of the cheapest of 300 projections costs 1.60 times the exact one for the log-Euclidean distance, and
  1.54 times for the affine-invariant one. Over 15 other pairs, both are 1.2 times on average, and between 1.0 and 1.6.

## Run it

```bash
pip install torch pot matplotlib
cd examples/manifold_data
python manifolds.py            # about 6 s
```

## Details

- Flow: 400 points, 400 steps, 50 new projections per step.
- Simulated signals give 150 matrices of size 4 x 4 per session. The second session changes the mixing matrix.
- Table: distance with a change over distance without (median over 10 seeds, and range).

| distance | change 0.1 | change 0.2 | change 0.4 |
|---|---|---|---|
| Euclidean (baseline) | 1.9 (0.9 to 3.6) | 2.9 (1.4 to 6.6) | 5.9 (2.0 to 14.3) |
| log-Euclidean | 2.1 (1.4 to 3.9) | 3.7 (2.5 to 9.3) | 7.7 (4.3 to 24.6) |
| log-Cholesky | 2.3 (1.9 to 3.7) | 4.4 (3.4 to 8.3) | 8.2 (6.4 to 20.6) |
| affine-invariant | 2.0 (1.4 to 3.7) | 3.8 (2.5 to 9.5) | 9.2 (4.6 to 31.5) |

## Methods and papers

- **Sliced distances on hyperbolic space and covariance matrices** (`st.projections.Poincare`, `st.projections.SPDAffineInvariant`, `st.projections.SPDLogEuclidean`, `st.projections.SPDLogCholesky`): C. Bonet, L. Drumetz, N. Courty. [Sliced-Wasserstein Distances and Flows on Cartan-Hadamard Manifolds](https://arxiv.org/abs/2403.06560). Journal of Machine Learning Research 26(32), 2025.
- **Cheapest lifted plan** (`st.lifted_sliced_ot`): G. Mahey, L. Chapel, G. Gasso, C. Bonet, N. Courty. [Fast Optimal Transport through Sliced Generalized Wasserstein Geodesics](https://arxiv.org/abs/2307.01770). NeurIPS 2023.
