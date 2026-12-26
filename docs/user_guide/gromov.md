# Sliced Gromov-Wasserstein

SW [^rabin2011wasserstein] [^bonneel2015sliced] needs both clouds in the same space. Gromov-Wasserstein distances
[^memoli2011gromov] compare the relations inside each cloud, so the clouds can have different dimensions and coordinates. PST
has the sliced version [^vayer2019sliced] for inner products [^gong2026sliced]. It is experimental: its interface may change.

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 3)) * [3, 2, 1]                         # a cloud in 3D
Q = np.linalg.qr(rng.normal(size=(5, 5)))[0][:, :3]
Y = X @ Q.T                                                       # the same cloud, rotated into 5D

st.sliced_gromov_wasserstein(X, Y, rng=0)                         # 0 up to rounding
```

The rows are the points and the columns the coordinates, so pass recordings as `(time, channels)`. The search for the map
between the spaces becomes slow with many columns: reduce the dimension first when there are hundreds.

Both `sliced_gromov_wasserstein` and `lifted_gromov_wasserstein` return the distance, with its root.

## What it computes

The inner product Gromov-Wasserstein distance is

$$
\mathrm{IGW}(\mu, \nu)^2 = \min_{\pi} \sum_{i, i', j, j'} \big(\langle x_i, x_{i'}\rangle - \langle y_j, y_{j'}\rangle\big)^2 \pi_{ij} \pi_{i'j'}.
$$

On the line, the best plan is the increasing or the decreasing matching, so two sorts give the exact value [^gong2026sliced]:
{func}`~sliced_transport.solve_gromov_line`, which returns $\mathrm{IGW}^2$. The sliced distance averages the squared values over the projections, after a map
with orthonormal columns $\Delta$ that places the smaller space in the larger one:

$$
\min_{\Delta^\top \Delta = I}\; \frac1L \sum_{l=1}^{L} \mathrm{IGW}\big(\langle \theta_l, \Delta x\rangle, \langle \theta_l, y\rangle\big)^2 .
$$

PST searches for $\Delta$ by gradient descent from several starts and keeps the best result. This problem is not convex, so
the value is an upper bound for the given projections. Increase `n_starts` if it matters. With `return_details=True` you also
get $\Delta$, as `rotation`.

## Align two shapes

The distance is the same for a matrix $\Delta$ and for $-\Delta$, so `rotation` can turn the shape upside down. Compare both
with SW:

```python
A = rng.normal(size=(300, 2)) ** 3
A = A - A.mean(0)
angle = 2.0
B = A @ np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]).T

R = st.sliced_gromov_wasserstein(A, B, rng=0, return_details=True).rotation
R = min((R, -R), key=lambda M: st.sliced_wasserstein(A @ M.T, B, rng=0))
aligned = A @ R.T                                                 # close to B
```

Center the clouds first. The result can also be a reflection. For a symmetric shape, several rotations are equally good.

## Plans: the lifted version

A matching of the projections is also a plan between the original points. The lifted version computes the full
Gromov-Wasserstein cost of the increasing and the decreasing matching of every projection, after the map $\Delta$ above,
and keeps the best one [^shahbazi2026min]:

```python
value, plan = st.lifted_gromov_wasserstein(X, Y, rng=0)
value, plan = st.lifted_gromov_wasserstein(X, Y, ground_cost="sqeuclidean", rng=0)
```

The value is an upper bound of the Gromov-Wasserstein distance. With `ground_cost="sqeuclidean"` it compares the squared
distances inside each cloud, so the cost of a plan does not change under translations. The search can still find a slightly
different plan. No matrix of pairwise distances is built.

## Good to know

- The order of the rows is not used: the distance does not check that row i is the same item in both clouds.
- **Bring the clouds to one scale** if their units carry no meaning, for example by dividing each centered cloud by the root
  mean square of the norms of its rows.
- **Center the clouds** if their positions carry no meaning. Up to the error of the random projections and of the search, the
  distance does not change under rotations and reflections, but it does under translations.
- **To compare several pairs**, append zeros so that all the clouds have the same dimension. Like SW, the distance is on a
  smaller scale in higher dimensions.
- The search runs on the CPU with NumPy, and does not run inside `jax.jit`. The sliced distance has gradients in the points
  and the weights, with $\Delta$ fixed. The lifted one has gradients in the points, with the plan fixed.
- The search has many local minima that are close to each other. On almost equal data, such as the same clouds in `float32`
  and `float64`, it can end in another one: the values are close, but the gradients and the plan can differ. To compare two
  runs, use the same `theta` and the map of the first one: `init=result.rotation, max_iter=0`.
- When both clouds have the same dimension, the map is applied to X. Exchanging X and Y then changes the value a little, less
  with more projections.
- The sliced distance is for inner products only. For other Gromov-Wasserstein problems, see POT [^flamary2021pot].

See the example [Gromov-Wasserstein between spaces](../examples/gromov_spaces.md).

## References

[^rabin2011wasserstein]: J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011.

[^bonneel2015sliced]: N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.

[^memoli2011gromov]: F. Mémoli. [Gromov-Wasserstein Distances and the Metric Approach to Object Matching](https://doi.org/10.1007/s10208-011-9093-5). Foundations of Computational Mathematics 11(4), 2011.

[^vayer2019sliced]: T. Vayer, R. Flamary, N. Courty, R. Tavenard, L. Chapel. [Sliced Gromov-Wasserstein](https://arxiv.org/abs/1905.10124). NeurIPS 2019. The first sliced Gromov-Wasserstein distance.

[^gong2026sliced]: X. Gong, G. Rioux, Z. Goldfeld. [Sliced Inner Product Gromov-Wasserstein Distances](https://arxiv.org/abs/2605.08546). NeurIPS 2026. The distance of this page.

[^shahbazi2026min]: A. Shahbazi, X. Liu, P. He, S. Kolouri. [Min Generalized Sliced Gromov Wasserstein: A Scalable Path to Gromov Wasserstein](https://arxiv.org/abs/2605.13753). arXiv:2605.13753, 2026. They also learn nonlinear projections.

[^flamary2021pot]: R. Flamary et al. [POT: Python Optimal Transport](https://www.jmlr.org/papers/v22/20-451.html). Journal of Machine Learning Research 22(78), 2021.
