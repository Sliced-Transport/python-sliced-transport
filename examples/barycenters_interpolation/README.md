# Averages of shapes: sliced Wasserstein barycenters

Sliced Wasserstein barycenters average shapes, not pixels: halfway between a heart and a star is one shape, while averaging
pixels gives two ghosts. Every step only needs sorting.

![Animation: barycenters of a heart and a star, with changing weights](outputs/heart_star.gif)

Every picture between the heart and the star is their average for the weights written above it. With four shapes:

![Barycenters of a ring, a square, a heart and a star](outputs/shape_barycenters.png)

The corners are the inputs. Every other panel is their average, weighted by position.

## The key code

```python
import torch
import sliced_transport as st

circle = torch.nn.functional.normalize(torch.randn(500, 2), dim=1)
square = 2 * torch.rand(500, 2) - 1

Z = st.sliced_wasserstein_barycenter([circle, square], weights=[0.5, 0.5], rng=0)      # (500, 2)
```

Use `fair=True` instead of weights when no input should be left far away.

## What we see

- The averages are single shapes. A few points stray outside the arms of the star.
- Between the heart and the star, the sliced barycenter is at an exact $\mathrm{W}_2$ distance of at most 0.035 from the exact
  interpolation, less than between two samples of the star (0.043).

![Exact interpolation and sliced barycenter](outputs/interpolation_heart_star.png)

First row: the exact interpolation. Second row: the sliced barycenter.

## Run it

```bash
pip install torch pot matplotlib
pip install mitsuba          # optional, for the pictures in 3D
cd examples/barycenters_interpolation
python barycenters.py                  # about 25 s on an RTX 3060
```

## Details

- Grid: four shapes of 1,500 points, 5 x 5 weights, 300 steps with 128 new projections per step, p = 2.
- Heart to star: the exact map comes from `ot.emd`. The exact $\mathrm{W}_2$ distance of the sliced barycenter to the exact
  interpolation is 0.025, 0.035 and 0.035 at t = 0.25, 0.5 and 0.75.

### A fair average

`fair=True` minimizes the largest cost on each projection instead of the mean cost:

![Barycenter with equal weights, fair barycenter, and their distances to the four shapes](outputs/fair_barycenter.png)

| sliced distance to | ring | square | heart | star | mean | largest |
|---|---|---|---|---|---|---|
| equal weights | 0.135 | 0.035 | 0.100 | 0.111 | **0.095** | 0.135 |
| `fair=True` | 0.124 | 0.047 | 0.103 | 0.124 | 0.100 | **0.124** |

The largest distance falls, at the price of a larger mean: the barycenter moves towards the ring.

### In 3D

![From a sphere to a torus and a cube](outputs/clouds_3d.png)

The weights move from the sphere to the torus, then to the cube. The colors of the three shapes are mixed with the same weights.

### Other checks

- 1D: the barycenter is the average of the quantile functions. The sliced one, on the same samples, is
  equal to it up to rounding (`barycenters_1d.png`).
- `barycenter_flow` in the script is the same minimization as a torch loop, a start for other losses.

## Methods and papers

- **Sliced Wasserstein barycenter** (`st.sliced_wasserstein_barycenter`): N. Bonneel, J. Rabin, G. Peyré, H. Pfister.
  [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical
  Imaging and Vision 51(1), 2015.
- **Fair barycenter** (`st.sliced_wasserstein_barycenter(fair=True)`): K. Nguyen, H. Nguyen, N. Ho. [Towards Marginal
  Fairness Sliced Wasserstein Barycenter](https://arxiv.org/abs/2405.07482). ICLR 2025. `fair=True` is their second
  surrogate problem.
- **Displacement interpolation**: R. J. McCann. [A Convexity Principle for Interacting
  Gases](https://doi.org/10.1006/aima.1997.1634). Advances in Mathematics 128(1), 1997.
