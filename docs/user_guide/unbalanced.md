# Sliced partial and unbalanced OT

```{index} ! outliers
```

SW [^rabin2011wasserstein] [^bonneel2015sliced] matches all the mass of both clouds, so outliers or a missing part pull the
result. Partial and unbalanced versions leave such points out.

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 2))
Y = np.concatenate([rng.normal(size=(180, 2)), rng.normal(size=(20, 2)) + 30])       # 10% of outliers

st.sliced_partial_ot(X, Y, n_matched=180, rng=0)                                     # match 180 points
st.sliced_unbalanced_ot(X, Y, reg_m=1.0, rng=0)                                      # or pay to change the mass
value, A, B = st.unbalanced_sliced_ot(X, Y, reg_m=1.0, rng=0, return_weights=True)   # B is near 0 on the outliers
```

These functions return a cost, without a root, and support gradients. In the lifted versions, the gradient is in the points only and holds
the plan fixed.

## Which one?

| I know or want | Use |
|---|---|
| how many points should be matched | `sliced_partial_ot(..., n_matched=k)` [^bonneel2019spot] [^chapel2025one] |
| how far is too far | `sliced_partial_ot(..., penalty=lam)` [^bai2023sliced]: a pair with $\lvert u - v\rvert^p > 2\lambda$ is never matched |
| weights, or clouds of different total mass | `sliced_unbalanced_ot(..., reg_m=rho)` [^bonet2025slicing] |
| which points are outliers | `unbalanced_sliced_ot(..., reg_m=rho, return_weights=True)` [^bonet2025slicing] |
| a plan between the original points | `lifted_partial_ot`, `lifted_unbalanced_ot`, [see below](#plans-the-lifted-versions) |

## Partial

Every point has the mass $1 / \max(n, m)$, and weights are not accepted: use unbalanced OT for them. On each projection,
`n_matched=k` finds the cheapest matching of $k$ points of each cloud [^chapel2025one]. With `penalty`, the solver chooses the
number of pairs, and each unit of unmatched mass costs $\lambda$. Both are exact. For $p=1$, several matchings have the same cost
in 1D, and PST returns one without crossings. The matched points can differ from one
projection to another. To register shapes with large missing parts, try several starting positions, and refine the best one
with nearest neighbors.

### On the circle and the sphere (experimental)

For directions or places on the Earth, use a projection to the circle and `p=1`:

```python
sphere = lambda Z: Z / np.linalg.norm(Z, axis=1, keepdims=True)
X3, Y3 = sphere(rng.normal(size=(200, 3))), sphere(rng.normal(size=(200, 3)))

st.sliced_partial_ot(X3, Y3, n_matched=150, p=1, projection=st.SphereToCircle(), rng=0)
```

For angles in $[0, 1)$, use `st.PartialCircleSolver(n_matched=150).solve(u, v)`. It is exact for the distance around the
circle, so only `p=1` is available. The method is from a 2026 preprint [^kolouri2026partial].

## Unbalanced

The mass can change, at a price given by the Kullback-Leibler (KL) divergence
$\mathrm{KL}(\tilde a \,\|\, a) = \sum_i \tilde a_i \log(\tilde a_i / a_i) - \tilde a_i + a_i$:

$$
\mathrm{UOT}(a, b) = \min_{\tilde a, \tilde b}\; \mathrm{W}_p^p(\tilde a, \tilde b) + \rho_1 \mathrm{KL}(\tilde a \,\|\, a) + \rho_2 \mathrm{KL}(\tilde b \,\|\, b).
$$

`reg_m` is $\rho$, or the pair $(\rho_1, \rho_2)$. Compare it with the transport costs $\lvert u - v\rvert^p$ of the points
that should be matched: a much smaller $\rho$ removes mass everywhere, and a very large one gives ordinary OT. For data with
a few outliers, a good start is 3 times `st.sliced_cost(X, Y, quantile=st.TrimmedQuantile(0.1))`.
`float("inf")` on one side keeps the weights of that side.

The two functions [^bonet2025slicing] differ in where the weights change. `sliced_unbalanced_ot` solves this problem on every
projection. `unbalanced_sliced_ot` puts $\mathrm{SW}_p^p$ in place of $\mathrm{W}_p^p$, so each point has one new weight for
all projections.

### Total mass and transport cost

The weights can have different sums, for example the populations of two regions. If the points are the same and only the masses
$m_1$ and $m_2$ differ, the value is $\rho\,(\sqrt{m_1} - \sqrt{m_2})^2$ for one $\rho$ on both sides: $\rho$ weighs a difference
in size against a difference in position. The value grows with the masses, so count large masses in thousands or millions.

`objective="transport"` returns the transport cost without the prices of the changed mass, also for the lifted functions and
for partial OT with a `penalty`:

```python
a, b = np.full(len(X), 2.0 / len(X)), np.full(len(Y), 3.5 / len(Y))           # 2 and 3.5 million persons
total = st.unbalanced_sliced_ot(X, Y, a, b, reg_m=1.0, rng=0)                 # transport cost + prices
position = st.unbalanced_sliced_ot(X, Y, a, b, reg_m=1.0, objective="transport", rng=0)   # transport cost
st.sliced_partial_ot(X, Y, penalty=2.0, objective="transport", rng=0)         # cost of the matched pairs
```

A small transport cost can also mean that most of the mass was removed, so rank clouds and train with the default. The
transport cost holds the new masses fixed, and has no gradient in the weights.

The unbalanced solver [^sejourne2022faster] stops when the relative error of the full cost is below `rtol`. If it stops before, which happens for a small
$\rho$ compared with the costs, a warning gives the error: increase `max_iter`.

## Plans: the lifted versions

The plan of a projection is also a plan between the original points. The lifted versions compute its cost with a ground cost of
the original space, add the price of the changed mass, and keep the cheapest projection (or average them with
`reduce="mean"`; the value is then the cost of the average plan, with the price of its own mass):

```python
cost, plan = st.lifted_partial_ot(X, Y, n_matched=180, rng=0)
cost, plan = st.lifted_unbalanced_ot(X, Y, reg_m=1.0, rng=0)
cost, plan = st.lifted_unbalanced_ot(X, Y, reg_m=1.0, reweight="once", rng=0)       # the same new weights on all projections
```

Here, `reg_m` and `penalty` are compared with the distances on the projections, which are smaller than those of the original
space. So the value can be larger than the price of matching nothing: `reg_m` times the total mass of both clouds, or
`2 * penalty` for clouds of the same size. Then increase `reg_m` or `penalty`. A good start is the cost of a lifted plan,
`st.lifted_sliced_ot(X, Y, reduce="min", ground_cost="euclidean", rng=0)[0]`.

The value is an upper bound of the partial or unbalanced OT cost of the original space. The bound can be loose in high
dimension, and in low dimension when one direction cannot separate the points (a closed contour). For exact pairs of a
small problem, use `ot.partial.partial_wasserstein` of [POT](https://pythonot.github.io/), or
`scipy.optimize.linear_sum_assignment` on the matrix of costs to match every point of the smaller cloud. The gradient in
the points holds the plan fixed.

## Move values from a partial shape to a complete one

A plan from one projection is a rough matching. To transfer a value such as a color, reweight the points with unbalanced OT
[^bonet2025slicing], then use sliced-regularized OT [^nguyen2026srot] with these weights:

```python
_, wx, wy = st.unbalanced_sliced_ot(X, Y, reg_m=0.1, rng=0, return_weights=True)
value, P = st.sliced_regularized_ot(X, Y, wx / wx.sum(), wy / wy.sum(), eps=0.05, rng=0, return_plan=True)
colors_Y = np.random.default_rng(1).random((len(Y), 3))
colors_X = P @ colors_Y / P.sum(1, keepdims=True)
```

For a half torus of 500 points against a complete one of 1,000, the mean color error was 0.02, against 0.18 with one average
color ([more on partial shapes](../examples/partial_matching.md)). `reg_m` and `eps` are on the scale of the squared distances.
This can take several seconds; if a warning says that Sinkhorn stopped early, raise `n_iter` for more accuracy.

## Good to know

- Any projection on the line can be used, such as `projection=st.projections.Poincare()`. The unbalanced functions do not
  support the circle and the sphere, and the partial ones do.
- In a partial plan, the unmatched points have no entry, and `plan.barycentric(Y)` gives them the value 0. Keep the matched
  ones only: `rows = np.unique(plan.i)`, then `plan.barycentric(Y)[rows]`.
- Partial OT builds the matching one pair after the other. Its time grows with the number of matched pairs, and with the square of
  this number when the clouds are far apart. With many projections, `chunk_size` saves memory.
- The solvers run on the CPU with NumPy, also for arrays on a GPU, and they do not run inside `jax.jit` or `torch.compile`.
  `jax.grad` works.
- To combine a solver with other options, pass it to {func}`~sliced_transport.sliced_cost`:
  `st.sliced_cost(X, Y, solver=st.UnbalancedLineSolver(1.0))`.

See the example [Partial and unbalanced matching](../examples/partial_matching.md).

## References

[^rabin2011wasserstein]: J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011.

[^bonneel2015sliced]: N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.

[^bonneel2019spot]: N. Bonneel, D. Coeurjolly. [SPOT: Sliced Partial Optimal Transport](https://doi.org/10.1145/3306346.3323021). ACM Transactions on Graphics 38(4), 2019.

[^chapel2025one]: L. Chapel, R. Tavenard. [One for All and All for One: Efficient Computation of Partial Wasserstein Distances on the Line](https://openreview.net/forum?id=kzEPsHbJDv). ICLR 2025.

[^bai2023sliced]: Y. Bai, B. Schmitzer, M. Thorpe, S. Kolouri. [Sliced Optimal Partial Transport](https://arxiv.org/abs/2212.08049). CVPR 2023.

[^bonet2025slicing]: C. Bonet, K. Nadjahi, T. Séjourné, K. Fatras, N. Courty. [Slicing Unbalanced Optimal Transport](https://arxiv.org/abs/2306.07176). Transactions on Machine Learning Research, 2025.

[^kolouri2026partial]: S. Kolouri. [Partial Optimal Transport on the Circle for All Transported Masses in O(N log N)](https://arxiv.org/abs/2608.23910). arXiv:2608.23910, 2026.

[^sejourne2022faster]: T. Séjourné, F.-X. Vialard, G. Peyré. [Faster Unbalanced Optimal Transport: Translation Invariant Sinkhorn and 1-D Frank-Wolfe](https://arxiv.org/abs/2201.00730). AISTATS 2022. PST's 1D solver extends theirs.

[^nguyen2026srot]: K. Nguyen. [Sliced-Regularized Optimal Transport](https://arxiv.org/abs/2604.23944). arXiv:2604.23944, 2026.
