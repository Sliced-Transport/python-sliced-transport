# How many projections? An experiment

Ask for an error, and PST picks the number of projections: `n_projections="auto"` adds random directions until the confidence
interval is narrow enough.

![Observed error against target error, and error of the samplers](outputs/projection_accuracy.png)

Left: the error really made against the error asked for. Right: in dimension 3, quasi-Monte Carlo directions need far fewer
projections.

## The key code

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.standard_normal((2, 300, 3)) * [[[1.0]], [[2.0]]]

print(st.sliced_wasserstein(X, Y, n_projections="auto", rng=0))                        # 5% error, 95% confidence
print(st.sliced_wasserstein(X, Y, n_projections=st.AutoProjections(rtol=0.01), rng=0))  # 1% error
print(st.sliced_wasserstein(X, Y, n_projections="auto", sampler=st.SphereOrthogonal(), rng=0))  # orthogonal directions
print(st.sliced_wasserstein(X, Y, n_projections=256, sampler=st.SpiralQMC(randomize="rotation"), rng=0))
```

## What we see

- The error is within the target in 89% to 99% of runs with independent directions, and in 94% to 100% with orthogonal ones,
  for a nominal 95%. The coverage is approximate, because the error is estimated from the same projections.
- A target ten times smaller needs about a hundred times more projections.
- **Other direction sets** can lower the error. In dimension 3 with 1,024 projections, the relative error is 0.029 for random
  directions, 0.031 for orthogonal ones, 0.0042 for rotated Sobol points and at most 0.0002 for the rotated spiral, which is
  about the error of the reference itself. See the
  [notebook](https://sliced-transport.github.io/python-sliced-transport/tutorials/08_qmc.html).
- The default, which adds the
  [exact mean term](https://sliced-transport.github.io/python-sliced-transport/user_guide/accuracy.html#the-exact-mean-term), matches
  the plain average here. It helps when the means differ more.

## Run it

```bash
pip install matplotlib
cd examples/projection_accuracy
python accuracy.py            # about 55 s
```

## Details

Two Gaussian clouds of 300 points, 100 repetitions. The reference uses 200,000 random projections, or as many rotated Sobol points to compare the samplers. In "all axes differ" (the figure), the
scales go from 0.3 to 2 for one cloud and from 2 to 0.3 for the other. In "one axis differs", one cloud is stretched four
times along one axis.

Projections used by the automatic choice, and in brackets the error really made (95% quantile over 100 runs):

| clouds | d | 5% target, independent | 5%, orthogonal | 2% target, independent | 2%, orthogonal |
|---|---|---|---|---|---|
| all axes differ | 3 | 387 (4.9%) | 525 (4.1%) | 2,374 (1.7%) | 3,265 (1.8%) |
| all axes differ | 10 | 211 (4.5%) | 218 (4.6%) | 1,274 (1.9%) | 1,354 (2.2%) |
| all axes differ | 30 | 110 (4.9%) | 300 (2.5%) | 683 (2.2%) | 618 (2.2%) |
| one axis differs | 3 | 466 (4.4%) | 33 (2.2%) | 2,859 (1.7%) | 62 (1.9%) |
| one axis differs | 10 | 1,120 (5.1%) | 103 (2.8%) | 6,956 (1.9%) | 333 (1.7%) |
| one axis differs | 30 | 1,564 (5.6%) | 312 (4.1%) | 9,668 (2.3%) | 1,022 (2.0%) |

- Orthogonal directions use at least 10 blocks of d, so in dimension 30 at least 300 projections. They save little or none
  on the first pair, and 5 to 46 times on the second, since every block covers the axis that differs.

## Methods and papers

- **Sliced Wasserstein (SW)** (`st.sliced_wasserstein`): J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011. N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.
- **Orthogonal directions** (`st.SphereOrthogonal`): M. Rowland, J. Hron, Y. Tang, K. Choromanski, T. Sarlos, A. Weller. [Orthogonal Estimation of Wasserstein Distances](https://arxiv.org/abs/1903.03784). AISTATS 2019.
- **Quasi-Monte Carlo directions** (`st.GaussianQMC`, `st.SpiralQMC`): K. Nguyen, N. Bariletto, N. Ho. [Quasi-Monte Carlo for 3D Sliced Wasserstein](https://arxiv.org/abs/2309.11713). ICLR 2024.
