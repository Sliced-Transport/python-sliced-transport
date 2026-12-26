# Which point goes to which?

Projections give cheap sparse transport plans (how much mass goes from each source point to each target point), and
sliced-regularized OT (SROT) improves them until they are close to the exact plan. The exact plan needs a matrix of all
pairs, too large for 100,000 points.

![Three projections, their average, and the exact plan](outputs/anatomy.png)

Source points are blue, targets vermillion, and the green arrow is the direction of a projection. The matching never crosses
on the line, but does in the plane. The average joins many pairs.

## The key code

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.standard_normal((1000, 2)), rng.standard_normal((1000, 2)) + 3

average = st.sliced_plan(X, Y, n_projections=200, rng=0)                            # average of the projections
distance, plan = st.min_swgg(X, Y, n_projections=200, rng=0, return_plan=True)      # the cheapest projection
print(plan.i[:5], plan.j[:5], plan.w[:5])                                           # source, target, mass
distance = st.min_swgg(X, Y, n_projections=100, n_steps=50, rng=0)                  # then improve its direction

cost, plan = st.sparse_sliced_regularized_ot(X, Y, eps=0.1, tol=1e-5, rng=0, return_plan=True)
```

## What we see

![Five plans between two half moons and five blobs](outputs/matching.png)

Cost of each plan divided by the exact cost, for 1,000 points and 200 projections. *Softmin* averages all projections and favors the cheap
ones:

| cheapest projection | 10 cheapest | softmin | all projections | sparse SROT, eps = 0.005 |
|---|---|---|---|---|
| 2.98 | 3.10 | 3.10 | 4.59 | 1.017 |

- **The average is not the exact plan.** On 60 points and 80 targets, 500 projections use 3,601 pairs at a cost of 2.96, and the
  exact plan 124 pairs at 1.77.
- **Sparse SROT** is within 2% of the exact cost and uses 13.9% of the matrix entries.
- **SROT and Sinkhorn** ([notebook](https://sliced-transport.github.io/python-sliced-transport/tutorials/06_sliced_regularized_ot.html)):
  on the 60 points, at the same regularization, the plan of SROT has a lower transport cost (1.86 against 1.88, exact 1.77) and
  uses 1,044 pairs instead of 1,629. The gap grows with the regularization: at 0.5 times the mean cost, SROT is 30% above
  the exact cost and Sinkhorn 52%. Below 0.01 times the mean cost, both are within about 1% of it.

![Entropic OT, SROT and the exact plan, and their transport costs](outputs/srot_sinkhorn.png)

## Run it

```bash
pip install torch pot scikit-learn matplotlib
cd examples/matching_2d
python minimal_plans.py       # three plans in under 100 lines, about 5 s
python plans.py               # projections, SROT against Sinkhorn, sphere, about 15 s
python matching.py            # costs, direction search, large clouds, about 40 s
```

## Details

- Large clouds: for 100,000 points on an RTX 3060, the cheapest projection takes 0.01 to 0.03 s, and 100 iterations of sparse
  SROT 0.5 to 0.7 s (50 projections, `eps=0.02`).
- "Pairs" are the entries holding 99% of the mass. The pictures of Sinkhorn and SROT use a regularization of 0.05 times the
  mean cost, and SROT 50 projections. The half-moon figure shows the lines of 150 source points (10 for all projections).
- `plot_plans.py` (NumPy and Matplotlib only) draws any plan.

### A better direction for the cheapest projection

Descent on the direction (`n_steps`) helps a little, more in dimension 30. Mean cost over exact cost, 10 seeds, with the same
total number of projections (dimension 30 adds 28 coordinates of small noise):

| dimension | projections | random directions | fewer random directions, then descent | descent is cheaper |
|---|---|---|---|---|
| 2 | 260 | 3.00 | 2.94 | in 10 of 10 seeds |
| 2 | 1,150 | 2.97 | 2.91 | in 10 of 10 seeds |
| 30 | 260 | 2.37 | 2.25 | in 10 of 10 seeds |
| 30 | 1,150 | 2.35 | 2.16 | in 10 of 10 seeds |

### On the sphere

![One projection, average of the projections and exact plan on the sphere](outputs/sphere.png)

With great circles (`st.SphereToCircle`, green), this single projection costs 2.54, the average of 200 projections 2.32 and the
exact plan 2.08.

## Methods and papers

- **Sliced plan** (`st.sliced_plan`): X. Liu, R. Díaz Martín, Y. Bai, A. Shahbazi, M. Thorpe, A. Aldroubi, S. Kolouri. [Expected Sliced Transport Plans](https://arxiv.org/abs/2410.12176). ICLR 2025. E. Tanguy, L. Chapel, J. Delon. [Sliced Transport Plans](https://arxiv.org/abs/2508.01243). arXiv:2508.01243, 2025.
- **Min-SWGG** (`st.min_swgg`): G. Mahey, L. Chapel, G. Gasso, C. Bonet, N. Courty. [Fast Optimal Transport through Sliced Generalized Wasserstein Geodesics](https://arxiv.org/abs/2307.01770). NeurIPS 2023.
- **Search over the directions** (`st.min_swgg(n_steps=...)`): L. Chapel, R. Tavenard, S. Vaiter. [Differentiable Generalized Sliced Wasserstein Plans](https://arxiv.org/abs/2505.22049). NeurIPS 2025.
- **Sliced-regularized OT (SROT)** (`st.sliced_regularized_ot`, `st.sparse_sliced_regularized_ot`): K. Nguyen. [Sliced-Regularized Optimal Transport](https://arxiv.org/abs/2604.23944). arXiv:2604.23944, 2026.
- **Great circles of the sphere** (`st.SphereToCircle`): C. Bonet, P. Berg, N. Courty, F. Septier, L. Drumetz, M.-T. Pham. [Spherical Sliced-Wasserstein](https://arxiv.org/abs/2206.08780). ICLR 2023.
- **Sinkhorn, for comparison**: M. Cuturi. [Sinkhorn Distances: Lightspeed Computation of Optimal Transport](https://arxiv.org/abs/1306.0895). NeurIPS 2013.
