# Missing parts and outliers

Can two shapes be aligned when one has missing parts and outliers? Noise points (20%) pull ordinary SW; partial and unbalanced
versions can ignore them.

- **Partial** OT matches only `n_matched` points.
- **Unbalanced** OT lets points lose or gain mass (share of the weight).
- **`reg_m`** is the price of changing the mass: a point much farther than that loses its mass.
- **Lifted** versions also return a plan.

For distances and tests despite outliers, see [robust quantiles](../robust_quantiles/README.md) and the
[Huber function](../orlicz_tails/README.md).

![Data, new weights, and two registrations](outputs/partial_matching.png)

The data, the weights of unbalanced sliced OT (dark points are ignored), and the registrations with SW and partial OT.

![Three plans between the points of a small problem](outputs/plans.png)

Matched pairs of a small problem: exact partial, lifted partial and lifted unbalanced plans.

## The key code

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X = rng.standard_normal((300, 2))
Y = np.concatenate([rng.standard_normal((250, 2)), rng.standard_normal((50, 2)) + 20])

value, A, B = st.unbalanced_sliced_ot(X, Y, reg_m=1.0, rng=0, return_weights=True)    # B is near 0 on the noise
cost = st.sliced_partial_ot(X, Y, n_matched=240, rng=0)                               # a loss that skips 60 points

cost, plan = st.lifted_partial_ot(X, Y, n_matched=240, rng=0)                         # pairs plan.i, plan.j
cost, plan = st.lifted_unbalanced_ot(X, Y, reg_m=1.0, reweight="once", rng=0)         # a plan with new weights
left_out = plan.to_dense().sum(0) < 0.1 / len(Y)                                      # points of Y with almost no mass
```

The snippet uses `reg_m=1.0` on its own random data. The results below come from the script, which uses `reg_m=0.3`.

## What we see

| registration with | error of the angle (rad) | mean error of the points |
|---|---|---|
| SW | 0.46 | 0.56 |
| sliced partial OT | 0.05 | 0.021 |

- Unbalanced sliced OT gives the noise points less than 0.4% of their weight, and every shape point keeps at least 21% (over
  nine samples). The shape loses some weight at its ends, because the clouds are not aligned yet.

Plans between the points, mean over 20 small problems (60 points in the shape, 61 in the observation, 10 of them noise):

| plan | matched mass | mean squared distance of the matched mass | matched mass on noise |
|---|---|---|---|
| exact partial OT (POT) | 0.79 | 0.47 | 0 |
| lifted partial OT | 0.79 | 0.56 | 0.1% |
| lifted unbalanced OT | 0.65 | 0.33 | less than 0.01% |

- Lifted partial OT agrees with the exact plan, matched or left out, for 93% of the shape points and 99.3% of the observation
  points. Its pairs cost 18% more on average. In one of the 20 problems, one of its 48 pairs is on a noise point.
- Unbalanced OT chooses the matched mass itself, so its mean distance is not comparable.

## Run it

```bash
pip install torch matplotlib pot
cd examples/partial_matching
python partial.py            # about 10 s
```

## Details

- The shape has 300 points; the observation is rotated by 0.5 rad, shifted, and 15% of its points are removed on one side.
- Partial OT matches 242 points, 95% of those that are not noise. In practice this number is a choice.
- The small problems use 500 projections and match 48 of the 51 points that are not noise. A point is left out when it keeps
  less than 10% of its mass.

## Methods and papers

- **Lifted partial OT** (`st.lifted_partial_ot`): the plans of sliced partial OT, computed on each projection as in L. Chapel, R. Tavenard. [One for All and All for One: Efficient Computation of Partial Wasserstein Distances on the Line](https://openreview.net/forum?id=kzEPsHbJDv). ICLR 2025.
- **Lifted unbalanced OT** (`st.lifted_unbalanced_ot`): the plans of unbalanced sliced OT, whose paper is below.
- **Sliced partial OT** (`st.sliced_partial_ot`): N. Bonneel, D. Coeurjolly. [SPOT: Sliced Partial Optimal Transport](https://doi.org/10.1145/3306346.3323021). ACM Transactions on Graphics 38(4), 2019. Y. Bai, B. Schmitzer, M. Thorpe, S. Kolouri. [Sliced Optimal Partial Transport](https://arxiv.org/abs/2212.08049). CVPR 2023.
- **Unbalanced sliced OT** (`st.unbalanced_sliced_ot`): C. Bonet, K. Nadjahi, T. Séjourné, K. Fatras, N. Courty. [Slicing Unbalanced Optimal Transport](https://arxiv.org/abs/2306.07176). Transactions on Machine Learning Research, 2025.
- **Exact partial OT, for comparison** (`ot.partial.partial_wasserstein`): R. Flamary et al. [POT: Python Optimal Transport](https://www.jmlr.org/papers/v22/20-451.html). Journal of Machine Learning Research 22(78), 2021.
- **Sliced Wasserstein (SW), for comparison** (`st.sliced_cost`): J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011. N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.
