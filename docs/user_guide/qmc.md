# Quasi-Monte Carlo directions

Random directions leave gaps and clusters on the sphere. Quasi-Monte Carlo (QMC) directions [^nguyen2024quasimonte] are spread
evenly, so the same number of projections gives a smaller error in the average over the sphere that defines sliced Wasserstein
[^rabin2011wasserstein] [^bonneel2015sliced]. The gain is largest in low dimension. Pass a `sampler`:

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(500, 3)), rng.normal(size=(400, 3)) + 2

st.sliced_wasserstein(X, Y, sampler=st.SpiralQMC(), n_projections=256)                              # 3D, fixed set
st.sliced_wasserstein(X, Y, sampler=st.SpiralQMC(randomize="rotation"), n_projections=256, rng=0)   # 3D, random rotation set by rng
st.sliced_wasserstein(X, Y, sampler=st.SphereOrthogonal(), n_projections=256, rng=0)                # any dimension
```

## Which one to use

- **Few projections, any $d$** (from $d$ to about 100 projections): `EnergyQMC("variance", randomize="rotation")`
  [^ni2026certified]; see [the comparison](#few-projections). For projections where $\theta$ and $-\theta$ give different costs,
  such as `Circular`, use `EnergyQMC("coulomb", randomize="rotation")`.
- **$d = 2$**: `EnergyQMC()` gives equally spaced directions, or `EnergyQMC(randomize="rotation")` in training.
- **Fixed directions, $d = 3$** (evaluating a distance, comparing shapes): `SpiralQMC()` and `EnergyQMC("distance")` are the
  most accurate, then `EqualAreaQMC()`. Spiral costs nothing to compute. `FixedQMC(...)` gives exactly the same directions on
  every machine.
- **Training / stochastic gradients**: use a randomized set, so that the directions change at every step, e.g.
  `SpiralQMC(randomize="rotation")` or `EnergyQMC("distance", randomize="rotation")` in $d = 3$, and
  `GaussianQMC(randomize="rotation")` or `GaussianQMC(scramble=True)` in general $d$. See the paper for the reasons
  [^nguyen2024quasimonte].
- **Larger $d$**: the gain is smaller than in $d = 3$. In $d = 10$, the stored `coulomb` sets, `GaussianQMC` and
  `SphereOrthogonal()` [^rowland2019orthogonal] are about 2 to 20 times more accurate than i.i.d. directions for $L \ge 256$
  in the tests of {doc}`qmc_details`, depending on the data and on $L$. `SphereOrthogonal()` costs one QR factorization per
  block of $d$ directions.
- Deterministic samplers ignore `rng`. They build their points in NumPy (once, cached) and convert them to the dtype and
  device of `X`. Inside `jax.jit` they become constants. Alternatively, compute `theta = sampler.sample(L, d, like=X)` outside
  `jit` and pass `theta=`.

## Accuracy

Error of the $\mathrm{SW}_2^2$ estimate with `split_mean=False` between two 3D point clouds of 500 points each, against the
number of projections $L$ (RMSE over 50 seeds for Monte Carlo, absolute error for the fixed sets):

| method | L = 16 | L = 64 | L = 256 | L = 1024 | L = 2048 | slope |
|---|---|---|---|---|---|---|
| Monte Carlo (`SphereIID`) (RMSE) | 1.35e-01 | 6.27e-02 | 3.59e-02 | 1.74e-02 | 1.19e-02 | -0.48 |
| SQSW (`SpiralQMC`) | 1.64e-02 | 9.86e-04 | 8.47e-05 | 5.15e-06 | 2.40e-06 | -1.80 |
| DQSW (`EnergyQMC("distance")`) | 4.27e-03 | 7.70e-05 | 1.55e-05 | 4.18e-06 | 1.98e-06 | -1.42 |

The last column is the slope of $\log(\text{error})$ against $\log L$; Monte Carlo has slope $-1/2$. The
[full table](qmc_details.md#accuracy-in-dimension-3) has all the sets, and {doc}`qmc_details` covers other dimensions.

## Few projections

{class}`~sliced_transport.EnergyQMC` with `"variance"` computes the directions of Ni and Huo [^ni2026certified]. They choose the
set that minimizes the variance of the average over a randomly rotated set, for functions such as $|\langle \theta, v \rangle|$,
and give guarantees for these cases. Use the set with a random rotation:

```python
sampler = st.EnergyQMC("variance", randomize="rotation")
st.sliced_wasserstein(X, Y, sampler=sampler, n_projections=12, rng=0)
```

Relative error of the $\mathrm{SW}_2^2$ estimate with $L = d$, $2d$ and $4d$ projections (RMSE over 500 draws, with
`split_mean=False`), for {class}`~sliced_transport.SphereIID`, {class}`~sliced_transport.SphereOrthogonal` and the three energies of
{class}`~sliced_transport.EnergyQMC` with a random rotation:

| $d$ | $L$ | random | orthogonal | `"coulomb"` | `"distance"` | `"variance"` |
|---|---|---|---|---|---|---|
| 3 | 3 | 46% | 22% | 36% | 36% | 22% |
| 3 | 6 | 30% | 15% | 21% | 21% | 2.5% |
| 3 | 12 | 22% | 10% | 2.6% | 2.6% | 0.78% |
| 5 | 5 | 34% | 13% | 22% | 22% | 14% |
| 5 | 10 | 23% | 8.9% | 13% | 13% | 6.5% |
| 5 | 20 | 16% | 6.4% | 3.8% | 4.6% | 1.1% |
| 10 | 10 | 34% | 3.3% | 26% | 25% | 3.2% |
| 10 | 20 | 24% | 2.3% | 4.3% | 3.8% | 2% |
| 10 | 40 | 18% | 1.6% | 1.9% | 1.8% | 1% |
| 20 | 20 | 28% | 1.6% | 17% | 17% | 1.5% |
| 20 | 40 | 20% | 1.1% | 3.1% | 3.5% | 1% |
| 20 | 80 | 14% | 0.82% | 1.6% | 2.2% | 0.65% |

The clouds are those of {doc}`qmc_details`; `python benchmarks/bench_qmc.py --few` reproduces the table. For $L \le d$ the set is
orthonormal, so it is as accurate as `SphereOrthogonal()`. PST computes a set once and keeps it in memory. On a CPU, this
took at most 3 seconds for 100 projections and 8 seconds for 256, in dimensions up to 128.

## Constructions

The paper [^nguyen2024quasimonte] calls the QMC estimator *quasi-sliced Wasserstein* (QSW). In PST it is
{func}`~sliced_transport.sliced_cost` or {func}`~sliced_transport.sliced_wasserstein` with a QMC `sampler`.

| sampler | name in [^nguyen2024quasimonte] | dimension | point set |
|---|---|---|---|
| {class}`~sliced_transport.GaussianQMC` | GQSW | any $d$ | $\theta = z / \lVert z\rVert$, $z = \Phi^{-1}(x)$ for Sobol [^sobol1967distribution] (default) or Halton [^halton1960efficiency] points $x \in [0,1]^d$ |
| {class}`~sliced_transport.EqualAreaQMC` | EQSW | $d = 3$ | equal-area (Lambert) map of 2D Sobol or Halton points |
| {class}`~sliced_transport.SpiralQMC` | SQSW | $d = 3$ | generalized spiral points [^rakhmanov1994minimal] |
| {class}`~sliced_transport.EnergyQMC` (`"distance"`) | DQSW | any $d$ | maximizes $\sum_{l, l'} \lVert\theta_l - \theta_{l'}\rVert$ |
| {class}`~sliced_transport.EnergyQMC` (`"coulomb"`) | CQSW | any $d$ | minimizes $\sum_{l \ne l'} 1/\lVert\theta_l - \theta_{l'}\rVert$ |
| {class}`~sliced_transport.EnergyQMC` (`"variance"`) | | any $d$ | minimizes $\sum_{l \ne l'} \big(\sqrt{1 - s_{ll'}^2} + s_{ll'} \arcsin s_{ll'}\big)$, $s_{ll'} = \langle \theta_l, \theta_{l'} \rangle$ [^ni2026certified] |
| {class}`~sliced_transport.FixedQMC` | | as stored | a stored set of another sampler |

{doc}`qmc_details` gives the formulas, the stored sets, the spherical version and more tables.

## Orthogonal directions

{class}`~sliced_transport.SphereOrthogonal` draws blocks of $d$ orthonormal directions (the rows of independent Haar matrices)
[^rowland2019orthogonal]. This is cheap in any dimension. The gain depends on the data. In our tests, it improves on Monte Carlo
by a factor of about 2.5 from 64 projections on in $d = 3$, and by more in $d = 10$.

It is the only sampler above that works with an automatic number of projections, since its blocks are independent: see
[orthogonal directions](accuracy.md#orthogonal-directions).

Example: [How many projections?](../examples/projection_accuracy.md). Notebook: [Quasi-Monte Carlo sliced
Wasserstein](../tutorials/08_qmc.ipynb).

## References

[^nguyen2024quasimonte]: K. Nguyen, N. Bariletto, N. Ho. [Quasi-Monte Carlo for 3D Sliced Wasserstein](https://arxiv.org/abs/2309.11713). ICLR 2024.

[^rowland2019orthogonal]: M. Rowland, J. Hron, Y. Tang, K. Choromanski, T. Sarlos, A. Weller. [Orthogonal Estimation of Wasserstein Distances](https://arxiv.org/abs/1903.03784). AISTATS 2019.

[^rabin2011wasserstein]: J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011.

[^bonneel2015sliced]: N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.

[^sobol1967distribution]: I. M. Sobol'. [On the Distribution of Points in a Cube and the Approximate Evaluation of Integrals](https://doi.org/10.1016/0041-5553%2867%2990144-9). USSR Computational Mathematics and Mathematical Physics 7(4), 1967.

[^halton1960efficiency]: J. H. Halton. [On the Efficiency of Certain Quasi-Random Sequences of Points in Evaluating Multi-Dimensional Integrals](https://doi.org/10.1007/BF01386213). Numerische Mathematik 2(1), 1960.

[^rakhmanov1994minimal]: E. A. Rakhmanov, E. B. Saff, Y. M. Zhou. [Minimal Discrete Energy on the Sphere](https://doi.org/10.4310/MRL.1994.v1.n6.a3). Mathematical Research Letters 1(6), 1994.

[^ni2026certified]: X. S. Ni, X. Huo. [Certified Optimal Designs for Randomized Projection Estimators](https://arxiv.org/abs/2612.35792). arXiv:2612.35792, 2026.
