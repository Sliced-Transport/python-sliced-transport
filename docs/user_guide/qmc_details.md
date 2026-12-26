---
orphan: true
---

# Quasi-Monte Carlo: constructions and tables

The details behind {doc}`qmc`: how each point set is built, how it is randomized, the stored sets, the spherical version
and the measured errors. The constructions follow Nguyen, Bariletto and Ho [^nguyen2024quasimonte], except the minimal-variance
sets, which follow Ni and Huo [^ni2026certified].

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(500, 3)), rng.normal(size=(400, 3)) + 2
```

## Constructions

**Gaussian map.** $\Phi^{-1}$ is the standard normal quantile, applied
entrywise. A standard Gaussian vector normalized to unit length is uniform on
the sphere, so the low-discrepancy points of the cube map to well-spread
directions. As in the official code, $x$ is clipped to $[10^{-6}, 1-10^{-6}]$
and $10^{-6}$ is added to $z$. Without the shift, the Sobol point
$(\tfrac12, \dots, \tfrac12)$ would map to $z = 0$. The set is the first
$L$ points of the sequence, so sets for increasing $L$ are nested. In
$d = 2$, Sobol points on the diagonal give repeated directions (use
`EnergyQMC` there). In every dimension a few Sobol points map to exact
antipodal pairs $(\theta, -\theta)$, which give the same 1D cost (3 pairs in
$d = 3$, 2 in $d = 4$, for $L$ from 16 to 256), so they only matter for
small $L$; the Halton variant has none for $d \ge 3$.

**Equal-area map.** The map

$$
(x, y) \in [0,1]^2 \mapsto
\big(2\sqrt{y - y^2}\cos 2\pi x,\ 2\sqrt{y - y^2}\sin 2\pi x,\ 1 - 2y\big)
$$

carries the uniform measure on the square to the uniform measure on $\mathbb{S}^2$.

**Generalized spiral.** For $l = 1, \dots, L$: $z_l = 1 - (2l - 1)/L$,
$\varphi_{l1} = \arccos z_l$, $\varphi_{l2} = 1.8\sqrt{L}\,\varphi_{l1} \bmod 2\pi$,
and

$$
\theta_l = (\sin\varphi_{l1}\cos\varphi_{l2},\ \sin\varphi_{l1}\sin\varphi_{l2},\ \cos\varphi_{l1}).
$$

**Energy sets.** These are computed exactly as in the paper's official code:
2000 steps of projected gradient descent with step 1 on the mean pairwise
loss over the $L^2$ pairs, each step followed by renormalization to the sphere.
The starting set is the spiral for $d = 3$ and Gaussian-mapped Sobol points
for $d > 3$. The
official code measures distances with the $\ell_1$ norm (and uses
$1/(r + 10^{-6})$); `metric="l1"` reproduces it, while the default is the
Euclidean norm of the paper's formula. `n_iter`, `lr` and `init` are
parameters. The optimization costs $O(n_{\mathrm{iter}} L^2 d)$ (minutes for
$L = 2048$), so the common sizes are precomputed (next section).

**Minimal-variance sets.** `EnergyQMC("variance")` minimizes the energy of Ni and Huo [^ni2026certified] (their equations 13 and 14) with at
most `n_iter` steps of L-BFGS. The search starts from blocks of $d$ orthonormal directions, and keeps the best of three starts for
$L \le 100$. For $L \le d$ the orthonormal set is returned. The paper also certifies a table of sets with lower bounds; PST computes
the sets and doesn't compute the bounds.

**Directions in $d = 2$.** Sliced costs do not distinguish $\theta$ from
$-\theta$ (the projected measures are reflected, the 1D cost is unchanged),
so a direction set should be judged by the symmetric set
$\{\pm\theta_l\}$. On $\mathbb{S}^1$ the minimizer of its energy (Coulomb and distance
alike) is the regular $2L$-gon, i.e. $L$ directions equally spaced up to
sign. `EnergyQMC` returns this set in closed form for $d = 2$, at angles
$\pi (k + \tfrac12) / L$, $k = 0, \dots, L-1$, with alternating signs and without optimization: the
regular $L$-gon of the full circle repeats every direction up to sign for even
$L$, and gradient descent with step 1 is unstable around it for
$L \gtrsim 30$. For $d \ge 3$ the energy sets have no exact antipodal pairs
in practice.

Sobol points come from `scipy.stats.qmc.Sobol` (Joe-Kuo direction numbers [^joe2008constructing],
identical to `torch.quasirandom.SobolEngine`). Halton points and $\Phi^{-1}$
are implemented in NumPy and the Python standard library.

## Randomized QMC

A deterministic point set gives the same directions at every call. For stochastic
optimization, the paper [^nguyen2024quasimonte] randomizes the set (RQSW), and gives the theory:

- `randomize="rotation"` (RRGQSW, RREQSW, RSQSW, RDQSW, RCQSW; every
  sampler): $\theta_l' = U\theta_l$ with a fresh uniformly random orthogonal
  matrix $U$ at each call. $U$ is the QR factor of a Gaussian matrix with
  $\operatorname{diag}(R) \ge 0$ [^mezzadri2007generate]
  ({func}`~sliced_transport.samplers.random_rotation`). It is drawn with the
  backend RNG (NumPy seed or `Generator`, `torch.Generator`, jax key), so it
  runs on the GPU and inside `jax.jit`.
- `scramble=True` (RGQSW, REQSW; `GaussianQMC`, `EqualAreaQMC`): the Sobol
  points are scrambled (scipy's linear matrix scrambling [^matousek1998discrepancy] with a digital shift)
  and the Halton points get random digit permutations before the map. This
  runs in NumPy with a seed drawn from `rng`, so under `jax.jit` it needs a
  concrete key (use `randomize="rotation"` inside `jit`).

```python
sampler = st.GaussianQMC(scramble=True)                       # RGQSW
sampler = st.EnergyQMC("coulomb", randomize="rotation")       # RCQSW
loss = st.sliced_cost(X, Y, sampler=sampler, n_projections=64, rng=0)
```

## Fixed point sets

The package ships precomputed sets (`data/qmc/*.npz`, float64, about 2 MB),
listed in `data/qmc/manifest.json` with their construction options and a
SHA-256 checksum, which is verified on load:

| methods | $d$ | $L$ |
|---|---|---|
| `gaussian_sobol`, `gaussian_halton`, `equal_area_sobol`, `equal_area_halton`, `spiral`, `distance`, `coulomb` | 3 | 16, 32, 64, 128, 256, 512, 1024, 2048 |
| `coulomb` | 4, 5, 6, 8, 10, 16, 32 | 16, 32, ..., 1024 |

```python
theta = st.load_qmc_set("coulomb", 3, 256)       # numpy (256, 3), unit rows
st.available_qmc_sets("coulomb")                  # [("coulomb", 3, 16), ...]
st.FixedQMC("coulomb")                            # sampler serving them (+ optional randomize="rotation")
st.generate_qmc_set("coulomb", 7, 300)            # compute a set that is not stored
```

`EnergyQMC` serves the stored set automatically when $(d, L)$ and its options
match, and otherwise computes the set once per process and caches it.
`scripts/gen_qmc_sets.py` regenerates every file deterministically (no random
numbers); `--check` recomputes and compares with the stored sets. float64
storage keeps the points exact to rounding. Float32 would halve the size but
add errors around $10^{-8}$, and the whole grid is small anyway.

## Spherical sliced Wasserstein

{class}`~sliced_transport.SphereToCircle` [^bonet2023spherical] projects with frames
$U = [\theta_1, \theta_2] \in V_{3,2}$ (great circles). The circle OT cost is invariant
to rotations of the circle, so the projection cost depends only on the circle's
normal $\theta = \theta_1 \times \theta_2$.
{class}`~sliced_transport.StiefelQMC` takes the normals from a QMC set on
$\mathbb{S}^2$ (default `SpiralQMC()`) and completes them to frames; with
`randomize="rotation"` the frames are drawn anew at each call. This construction is a natural extension of the paper,
which treats linear projections only. In $d > 3$, spherical SW uses the i.i.d.
{class}`~sliced_transport.StiefelIID`.

```python
U = X / np.linalg.norm(X, axis=1, keepdims=True)                     # points on the unit sphere
V = Y / np.linalg.norm(Y, axis=1, keepdims=True)
st.sliced_cost(U, V, projection=st.SphereToCircle(), sampler=st.StiefelQMC(), n_projections=256)
```

## Accuracy in dimension 3

`benchmarks/bench_qmc.py` mirrors the paper's experiment. It measures the
error of the $\mathrm{SW}_2^2$ estimate with `split_mean=False` between two 3D point clouds (a noisy
torus and a Gaussian blob, 500 points each). The reference is a product
Gauss-Legendre quadrature on $\mathbb{S}^2$ with 80,000 nodes. The table reports the
absolute error for deterministic sets and the RMSE over 50 seeds for random
ones:

| method | L = 16 | L = 64 | L = 256 | L = 1024 | L = 2048 | slope |
|---|---|---|---|---|---|---|
| Monte Carlo (`SphereIID`) (RMSE) | 1.35e-01 | 6.27e-02 | 3.59e-02 | 1.74e-02 | 1.19e-02 | -0.48 |
| orthogonal (RMSE) | 8.25e-02 | 2.53e-02 | 1.29e-02 | 7.31e-03 | 4.49e-03 | -0.56 |
| GQSW | 2.89e-02 | 5.00e-02 | 2.56e-03 | 1.78e-03 | 8.27e-04 | -0.84 |
| GQSW-Halton | 1.35e-02 | 3.05e-02 | 6.75e-04 | 1.09e-03 | 3.05e-04 | -0.76 |
| EQSW | 8.20e-02 | 1.28e-02 | 1.20e-03 | 4.56e-05 | 3.64e-05 | -1.64 |
| SQSW | 1.64e-02 | 9.86e-04 | 8.47e-05 | 5.15e-06 | 2.40e-06 | -1.80 |
| DQSW | 4.27e-03 | 7.70e-05 | 1.55e-05 | 4.18e-06 | 1.98e-06 | -1.42 |
| CQSW | 1.01e-02 | 1.67e-04 | 4.46e-04 | 2.91e-04 | 1.57e-04 | -0.59 |
| RGQSW (RMSE) | 6.84e-02 | 1.43e-02 | 7.01e-03 | 1.56e-03 | 6.80e-04 | -0.90 |
| RRGQSW (RMSE) | 7.35e-02 | 2.72e-02 | 6.56e-03 | 1.11e-03 | 6.18e-04 | -0.98 |
| REQSW (RMSE) | 5.18e-02 | 7.41e-03 | 1.71e-03 | 2.38e-04 | 6.02e-05 | -1.34 |
| RREQSW (RMSE) | 6.84e-02 | 1.16e-02 | 2.21e-03 | 1.59e-04 | 3.85e-05 | -1.46 |
| RSQSW (RMSE) | 1.35e-02 | 7.66e-04 | 9.89e-05 | 3.51e-06 | 1.93e-06 | -1.81 |
| RDQSW (RMSE) | 7.25e-03 | 3.98e-04 | 4.61e-05 | 2.67e-06 | 1.47e-06 | -1.80 |
| RCQSW (RMSE) | 7.78e-03 | 8.69e-04 | 4.21e-04 | 1.71e-04 | 7.64e-05 | -0.85 |

The last column is the least-squares slope of $\log(\text{error})$ against
$\log L$ over $L = 16, 32, \dots, 2048$; Monte Carlo has slope $-1/2$. The
spiral and maximal-distance sets, and their randomized versions, reach errors
about 3,000 to 8,000 times smaller than Monte Carlo at $L \ge 1024$, and the
equal-area sets about 70 to 400 times smaller.
Deterministic errors oscillate with $L$. The Coulomb sets computed with the
official schedule level off at a few $10^{-4}$ (they are still 60 to 150 times
more accurate than Monte Carlo there). In this test, running the optimization
longer or with larger steps lowered the energy without removing this floor.

## Accuracy above dimension 3

Above $d = 3$, only the Coulomb sets are stored, and they are the most accurate in this table. Relative RMSE on $\mathrm{SW}_2^2$ over
20 pairs of clouds of 100 points, without the exact mean term, with $L = 1024$:

| $d$ | Monte Carlo | GQSW | DQSW | CQSW (default of `EnergyQMC`) |
|---|---|---|---|---|
| 4 | 3.1e-02 | 2.1e-03 | 1.3e-03 | 4.0e-04 |
| 5 | 2.2e-02 | 5.0e-03 | 3.0e-03 | 1.3e-03 |
| 10 | 2.0e-02 | 7.8e-03 | 6.0e-03 | 4.9e-03 |
| 16 | 2.8e-02 | 6.8e-03 | 5.7e-03 | 5.3e-03 |
| 32 | 3.3e-02 | 1.2e-02 | 1.1e-02 | 1.1e-02 |

The clouds are Gaussian; the second one has another spread along every axis and another mean.

In $d = 10$ (Gaussian point clouds, also with `split_mean=False`; the reference is 32 scrambled
Gaussian-Sobol estimates with $2^{15}$ directions each, standard error
$4 \cdot 10^{-5}$), every alternative beats Monte Carlo from $L = 64$ on, but by
a smaller factor. Orthogonal directions are competitive here:

| method | L = 16 | L = 64 | L = 256 | L = 1024 | L = 2048 | slope |
|---|---|---|---|---|---|---|
| Monte Carlo (`SphereIID`) (RMSE) | 1.10e-01 | 5.40e-02 | 2.81e-02 | 1.34e-02 | 8.75e-03 | -0.49 |
| orthogonal (RMSE) | 3.31e-02 | 1.07e-02 | 2.86e-03 | 1.37e-03 | 8.26e-04 | -0.78 |
| GQSW | 2.41e-01 | 2.57e-02 | 1.30e-02 | 1.65e-03 | 3.18e-03 | -0.83 |
| GQSW-Halton | 4.24e-01 | 4.03e-03 | 1.31e-02 | 6.14e-03 | 2.93e-03 | -0.83 |
| CQSW | 7.49e-02 | 1.47e-03 | 3.18e-03 | 7.50e-04 | - | -0.90 |
| RGQSW (RMSE) | 9.06e-02 | 2.45e-02 | 7.68e-03 | 2.19e-03 | 1.64e-03 | -0.86 |
| RRGQSW (RMSE) | 1.02e-01 | 1.63e-02 | 8.81e-03 | 2.44e-03 | 2.01e-03 | -0.77 |
| RCQSW (RMSE) | 4.70e-02 | 4.72e-03 | 2.14e-03 | 1.54e-03 | - | -0.73 |

## References

[^nguyen2024quasimonte]: K. Nguyen, N. Bariletto, N. Ho. [Quasi-Monte Carlo for 3D Sliced Wasserstein](https://arxiv.org/abs/2309.11713). ICLR 2024.

[^joe2008constructing]: S. Joe, F. Y. Kuo. [Constructing Sobol Sequences with Better Two-Dimensional Projections](https://doi.org/10.1137/070709359). SIAM Journal on Scientific Computing 30(5), 2008.

[^mezzadri2007generate]: F. Mezzadri. [How to Generate Random Matrices from the Classical Compact Groups](https://arxiv.org/abs/math-ph/0609050). Notices of the AMS 54, 2007.

[^matousek1998discrepancy]: J. Matoušek. [On the L2-Discrepancy for Anchored Boxes](https://doi.org/10.1006/jcom.1998.0489). Journal of Complexity 14(4), 1998.

[^bonet2023spherical]: C. Bonet, P. Berg, N. Courty, F. Septier, L. Drumetz, M.-T. Pham. [Spherical Sliced-Wasserstein](https://arxiv.org/abs/2206.08780). ICLR 2023.

[^ni2026certified]: X. S. Ni, X. Huo. [Certified Optimal Designs for Randomized Projection Estimators](https://arxiv.org/abs/2612.35792). arXiv:2612.35792, 2026.
