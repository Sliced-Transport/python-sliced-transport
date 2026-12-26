# Optimizing the slicing measure

Sliced Wasserstein averages the 1D costs over random directions. **The slicing measure can also be optimized**: the search
looks for the directions, and their weights, that show the largest difference between the two samples. Use it when random
directions miss the difference, for example in high dimension, or when you want to see the directions. For `p = 2` the values
are lower bounds of the Wasserstein distance $\mathrm{W}_2$.

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(500, 3)), rng.normal(size=(400, 3)) + 2

st.max_sliced_wasserstein(X, Y)                      # one direction
st.max_k_sliced_wasserstein(X, Y, k=2)               # two orthogonal directions, averaged
st.optimal_sliced_wasserstein(X, Y)                  # OSW: as many directions as dimensions

res = st.optimize_slices(X, Y)                       # OSW with the details; value is OSW squared
res.value, res.costs, res.theta, res.n_iter, res.converged
```

The search finds a local maximum, which is still a lower bound.

`res.theta` holds the optimized projections, for new samples or for plans. OSW *sums* the costs of its projections, while
`sliced_cost` averages them, so multiply by their number to get OSW squared:

```python
len(res.theta) * st.sliced_cost(X, Y, theta=res.theta)     # equal to res.value
st.sliced_plan(X, Y, theta=res.theta)                      # average plan; every projection counts equally
```

Lifted distances, which come with a transport plan, give upper bounds of the Wasserstein distance, so both together bracket it: see
{doc}`plans`.

**Try a second start** when the two clouds have nearly the same mean and covariance, or when one is the mirror image of the
other. The default start is computed from means and covariances, so it is not informative then. Every value is a lower bound of $\mathrm{W}_2$, so keep the larger one:
`st.optimal_sliced_wasserstein(X, Y, init="random", rng=0)`.

Examples: [which directions changed between two datasets](../examples/changed_directions.md) and
[optimized against random directions](../examples/optimized_slicing.md).

## Definitions

The unknown is a slicing matrix $\Theta \in \mathbb{R}^{L \times d}$. Each row $\theta_l$ gives a direction, and its squared
length is the weight of this direction:

$$
\max_{\Theta \in \mathcal{C}}\ \sum_{l=1}^{L} \mathrm{W}_p^p\big(P_{\theta_l}\sharp \mu,\ P_{\theta_l}\sharp \nu\big).
$$

| constraint $\mathcal{C}$ | distance | function |
|---|---|---|
| operator norm $\lVert\Theta\rVert_{\mathrm{op}} \le 1$, any $L$ | Optimal Sliced Wasserstein (OSW) $\mathrm{OSW}_{2,L}$ [^nguyen2026optimal] | {func}`~sliced_transport.optimal_sliced_wasserstein` |
| $d$ orthonormal rows | o-OSW | `optimal_sliced_wasserstein(orthonormal=True)` |
| one unit row | Max-SW [^deshpande2019max] | {func}`~sliced_transport.max_sliced_wasserstein` |
| $k$ orthonormal rows | Max-K-SW [^dai2021sliced] (average over the rows) | {func}`~sliced_transport.max_k_sliced_wasserstein` |

`optimal_sliced_wasserstein` takes $L = d$ by default; pass `n_projections=` for more directions.

## Gradients

The value is evaluated at the optimal matrix held fixed, and is differentiable in `X`, `Y` and the weights. In small samples,
where two points can have equal projections at the optimum, the gradient is an approximation and can have the wrong sign for
a point. In PyTorch it can be used in gradient flows:

```python
import torch

X, Y = torch.randn(500, 3, requires_grad=True), torch.randn(400, 3) + 2
loss = st.optimal_sliced_wasserstein(X, Y) ** 2
loss.backward()
```

In JAX, `jax.grad` works too, outside `jax.jit`.

## Custom constraint sets

`constraint=` accepts any object with `project(A) -> A` on NumPy arrays
({class}`~sliced_transport.protocols.SliceConstraint`); see {doc}`extending`.

## Nonlinear projections (PyTorch, experimental)

`sliced_transport.nonlinear` replaces the slicing matrix by a trained map $G : \mathbb{R}^d \to \mathbb{R}^L$ that is
1-Lipschitz (it does not increase distances) [^nguyen2026optimal]. The value $\sum_l \mathrm{W}_2^2(G_l\sharp \mu, G_l\sharp \nu)$
is again a lower bound of $\mathrm{W}_2^2$. With one function, a minimum of a few distances to points, it bounds the observable
Wasserstein distance [^santos2026observable] from below. The module takes torch tensors only and is imported on first use.

```python
res = st.nonlinear.nonlinear_osw(X, Y)                    # network: usually the tightest bound
res = st.nonlinear.nonlinear_osw(X, Y, model="dist")      # distance-to-point functions: faster
res = st.nonlinear.observable_wasserstein(X, Y)           # one function, `n_anchors` points
res.value, res.costs, res.model, res.trials               # squared distance, per function, the map, all trainings
```

The function trains twice by default and keeps the larger value: from **random** parameters, which finds shapes that no linear
projection sees, such as circles, and from the **linear** OSW solution, so that the result is close to linear OSW or above it. `res.value` is differentiable in `X` and `Y` with the model fixed, and `res.model` maps raw
points to their $L$ coordinates. [Results and options](#nonlinear-results-and-options) are in Details. This part of the API
may change.

Notebook: [Optimizing the slicing measure](../tutorials/07_optimized_slices.ipynb).

## Details

### How many projections? Four small pairs

These four pairs in the plane show how many projections a problem can need [^nguyen2026optimal]. The curves show the squared
1D distance in every direction. The orange dots are the directions that OSW chooses, and larger dots have more weight.

![Four pairs of clouds, the distance along every direction, and the directions of OSW](../examples/images/optimized_slicing-small_pairs.png)

| lower bound of $\mathrm{W}_2^2$ | Gaussian | Triangle | Crossing | Circle and center |
|---|---|---|---|---|
| Max-SW, one direction | 1.36 | 0.5 | 144 | 0.007 |
| two orthogonal directions, summed | 1.51 | 0.5 | 160 | 0.013 |
| OSW, 12 projections, best of 5 starts | 1.51 | 1.0 | 160 | 0.013 |
| exact $\mathrm{W}_2^2$ | 1.54 | 1.0 | 160 | 0.1 |

The row with two orthogonal directions, summed, is o-OSW. `max_k_sliced_wasserstein` averages over its directions instead.

- **Gaussian.** The second cloud is stretched along one axis and squeezed along the other. Max-SW sees only the first axis.
  Two orthogonal projections are enough for Gaussian distributions: the small gap to 1.54 comes from the random sample.
- **Triangle.** The target is the triangle turned upside down. Three directions matter equally, and two orthogonal ones
  cannot use them all. OSW puts the weight 2/3 on each and reaches the exact distance, twice the orthogonal value.
- **Crossing.** Two points move along segments that cross. One direction misses part of the motion, and two are exact.
- **Circle and center.** 10% of the points of a circle move to its center. Every direction sees almost nothing, so OSW is
  small too. The distance to the center gives 0.1, the exact value. This is the reason for the
  [nonlinear projections](#nonlinear-projections-pytorch-experimental).

```python
import numpy as np
import sliced_transport as st

angles = np.deg2rad([90, 210, 330])
X = np.stack([np.cos(angles), np.sin(angles)], axis=1)      # the corners of a triangle
Y = -X                                                      # the same triangle, upside down

st.max_sliced_wasserstein(X, Y) ** 2                              # 0.5
st.optimal_sliced_wasserstein(X, Y, orthonormal=True) ** 2        # 0.5
max(st.optimal_sliced_wasserstein(X, Y, n_projections=12, rng=seed) for seed in range(5)) ** 2       # 1.0, the exact cost
```

Every start gives a lower bound, so keep the largest value. The default number of projections is the dimension $d$. More
projections make the search easier: on the triangle, the median over 400 random starts is 0.58 with 3 projections and 0.98 with
12. For clouds close to Gaussian, $d$ projections are usually enough.

### Algorithm

{func}`~sliced_transport.optimize_slices` runs projected gradient ascent with backtracking, once, from one start.

- **Gradient.** With the 1D optimal plan $(i_k, j_k, w_k)$ of row $l$ and the gaps
  $r_k = \langle \theta_l, x_{i_k} - y_{j_k}\rangle$, the gradient of the row's cost is
  $\sum_k w_k\, p\, |r_k|^{p-1} \operatorname{sign}(r_k)\,(x_{i_k} - y_{j_k})$. It is written with backend ops, so NumPy needs
  no automatic differentiation and torch and jax build no graph.
- **Projection.** Unit rows, the polar factor (orthonormal rows), or singular values clipped at 1 (operator norm). These are
  $L \times d$ decompositions, done in NumPy on the host.
- **Step.** Try $\Theta + \eta D$, with $D$ the gradient; halve $\eta$ until the value does not decrease, then multiply it by
  1.5. The value never decreases. Stop after `patience` iterations with relative improvement below `rtol`, or at `max_iter`.
- **Start** (`init="auto"`). $L \le d$: the $L$ rows of the Gaussian frame (eigenvectors of the optimal linear map between the
  Gaussian fits) with the largest 1D costs; for one row, the mean difference if it is better. $L > d$: a random tight frame
  (`rng`).

The loop has data-dependent control flow: it runs on NumPy, torch (CPU and GPU) and eager jax, not under `jax.jit`.

### Nonlinear results and options

Share of the exact squared distance for 1,000 points per cloud, as the mean over 5 random starts, with the smallest and largest value
in parentheses when they differ ({doc}`the example <../examples/optimized_slicing>` has the code). On circles and rings the start matters:
`n_starts=5` keeps the best of five.

| | circle and center | rings | mixture | rotation | heavy tails |
|---|---|---|---|---|---|
| Max-SW | 0.07 | 0.26 | 0.53 | 0.19 | 0.07 |
| OSW | 0.13 | 0.49 | 0.71 | 0.61 | 0.48 |
| nonlinear OSW, dist | 0.71 (0.51–0.98) | 0.73 (0.65–0.84) | 0.71 | 0.61 | 0.48 |
| nonlinear OSW, net | 0.93 (0.92–0.95) | 0.73 (0.66–0.84) | 0.72 (0.72–0.73) | 0.61 | 0.48 |

![Level lines of a learned nonlinear projection, and shares of the exact cost](../examples/images/optimized_slicing-nonlinear.png)

| `model` | class | how it is kept 1-Lipschitz |
|---|---|---|
| `"net"` | `LipschitzNet`: GroupSort activations, orthonormalized layers | output divided by the exact product of the layer norms in eval mode |
| `"dist"` | `DistanceToPoint`: $\min_i \sigma(s_{li})\,\lVert B_l x - c_{li}\rVert$ for the function $l$, with the sigmoid $\sigma$; the stacked $B_l$ form one contraction | by its form, for every parameter value |
| a `torch.nn.Module` | yours | you guarantee it |

| to change | use |
|---|---|
| the size of the network | `depth=3`, `width=64`, `orthonormalize="cholesky"` or `"bjorck"` |
| the distance-to-point functions | `n_anchors=5` |
| the number of functions | `n_functions`, by default $\min(2d, 10)$ |
| how many directions are nonlinear when $d$ is large | `n_nonlinear`, by default 10 for $d > 10$; the others stay linear |
| where the training starts | `init="random"`, `"linear"` or both; `n_starts` random starts |
| the learning rate | `lr`, by default 1e-3 for the network, and 0.15 (anchors) and 0.03 (linear map) for `"dist"`; or several to try, for the network `lr=(3e-4, 1e-3, 3e-3)` |
| the optimizer | `optimizer=lambda groups: torch.optim.AdamW(groups, weight_decay=0)` |
| the length of the training | `max_iter=500` per stage, `check_every`, `rtol`, `patience` |
| one stage instead of two | `progressive=False` |

For a **tighter bound**, use more starts, several learning rates and more steps: the largest value is kept. For **speed**, for
example in a gradient flow, use `init="linear"` or fewer steps.

## References

[^nguyen2026optimal]: K. Nguyen. [Optimal Sliced Wasserstein via Slicing Measures](https://arxiv.org/abs/2612.38371). arXiv:2612.38371, 2026.
[^deshpande2019max]: I. Deshpande, Y.-T. Hu, R. Sun, A. Pyrros, N. Siddiqui, S. Koyejo, Z. Zhao, D. Forsyth, A. Schwing. [Max-Sliced Wasserstein Distance and Its Use for GANs](https://arxiv.org/abs/1904.05877). CVPR 2019.
[^dai2021sliced]: B. Dai, U. Seljak. [Sliced Iterative Normalizing Flows](https://arxiv.org/abs/2007.00674). ICML 2021.
[^santos2026observable]: E. Lopes dos Santos, L. V. Mauri, W. Mio, T. Needham. [The Observable Wasserstein Distance](https://arxiv.org/abs/2605.09916). arXiv:2605.09916, 2026.
