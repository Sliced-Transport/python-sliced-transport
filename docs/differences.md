# Differences from the papers

PST follows the definitions of the papers in [How to cite](citing.md). This page lists the choices that can change a value, for
readers who compare PST with published numbers. Some papers leave the choice open.

## Distances

| Method | In the paper | In PST |
|---|---|---|
| Stereographic SW | The scale of the projection is given by Proposition 3 and, in another form, by Eq. 14. | The scale of Proposition 3, divided by $\pi$. Values differ from those of the authors' code. |
| Linear spherical sliced OT | A reference of M points on the circle. The mass of points almost orthogonal to a great circle moves to the others. | The exact uniform measure. Points orthogonal to a great circle get the coordinate 0.5. |
| Linear circular OT with p other than 2 | The displacement from the uniform measure is optimal for the power p. | It is optimal for the square, for every p. |
| Sliced Orlicz-Wasserstein | The experiments use $(e^{t^2} - 1) / (e - 1)$. | The default function is $e^{t^2} - 1$, which gives larger values. |
| Sliced partial OT with a penalty | Every point has mass 1. | Every point has mass $1 / \max(n, m)$. |
| Partial OT on the circle | The circle has length $2\pi$. | It has length 1, so the cost of the paper is $2\pi$ times larger. |
| `SPDLogEuclidean` and `SPDAffineInvariant` | Directions of norm 1. | They are drawn as $Q\,\mathrm{diag}(v)\,Q^\top$ with a random rotation $Q$ and $v$ uniform on the sphere, as in [Bonet et al. (2023)](https://arxiv.org/abs/2303.05798). |

## Estimators

| Method | In the paper | In PST |
|---|---|---|
| LCV-SW (`split_mean="auto"`) | The coefficient is not bounded, and the variance of the control variate is taken about its known mean. | The coefficient stays in $[0, 1]$, and the variance is taken about the sample mean. One projection gives the split. |
| Stream-SW | The means come from the sketch. | The exact means are used too. `split_mean=False` gives the estimator of the paper. The two offsets of a KLL compactor are opposite, as in [Ivkin et al. (2019)](https://arxiv.org/abs/1907.00236). |
| `EnergyQMC("variance")` | A table of 99 sets with lower bounds, from closed forms and from gradient descent with random starts. | The sets are computed when needed, by L-BFGS from orthonormal blocks, without the bounds. |
| SW from distribution functions, with `smoothing` | The width is in the unit of the points, and the sigmoid is shifted. | The width is a share of the range, without a shift, and the places are drawn in a wider interval. |
| Sketches | The upper bound is $\sqrt{D^2 + (\varepsilon_\mu + \varepsilon_\nu)^2}$. | The upper bound is $\sqrt{D^2 + \varepsilon_\mu^2 + \varepsilon_\nu^2}$, which is smaller. |
| Linear quantiles (`LinearQuantile`) | Levels at equal distances from 0 to 1, both included. | Levels $(k - 1/2) / K$. |
| Sliced-regularized OT with `reduce="softmin"` | The weight of a projection comes from the cost of its plan between the original points. | It comes from the 1D cost of the projection. |
| Embedding | Random levels, or a learned reference and learned weights. | A regular grid of levels, and nothing learned. |
| Vertical SW | Cosines with random phases. | Pairs of a cosine and a sine, for the same kernel. |

## Optimization

| Method | In the paper | In PST |
|---|---|---|
| Optimal SW in more than 200 dimensions | The search uses 200 directions. | The search uses all directions. |
| Nonlinear optimal SW | Random starts, with Björck steps for the constraint. | Also a start from the linear solution, with a Cholesky factorization for the constraint. |
| Observable Wasserstein | The best of many random anchors. | Anchors improved by gradient steps. More starts (`n_starts`) give a larger value. |
| Max-K-SW | Cayley steps. | Gradient steps, each followed by a singular value decomposition. |
| Sliced Gromov-Wasserstein | A subgradient method for the map. | Another ascent method, from several starts. |
| Amortized OT | Least squares, or Adam steps for the dual objective. | Least squares weighted by `a`, with centered potentials. L-BFGS for the dual objective. A small ridge penalty in both. |
