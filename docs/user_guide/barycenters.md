# Sliced barycenters

```{index} ! barycenter
```

A barycenter is an average of point clouds. Here it is the average for the sliced Wasserstein distance
[^rabin2011wasserstein] [^bonneel2015sliced].

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
A = rng.normal(size=(300, 2))
B = rng.normal(size=(300, 2)) * [2.0, 0.5] + [6, 0]
C = rng.normal(size=(200, 2)) * 0.5 + [0, 3]

Z = st.sliced_wasserstein_barycenter([A, B, C], n_points=250, rng=0)      # (250, 2): the average cloud
```

## Barycenter of point clouds

{func}`~sliced_transport.sliced_wasserstein_barycenter` looks for the cloud $\mu$ with the smallest average squared sliced
distance to the given clouds:

$$
\min_\mu\ \sum_k \lambda_k\, \mathrm{SW}_2^2(\mu, \mu_k).
$$

In 1D, `n_projections=1, n_iter=1` is enough. The points of $\mu$ are free to move and have equal weights. At every
step, each point moves toward the average of its matches in the clouds, over new random projections.

```python
st.sliced_wasserstein_barycenter([A, B, C], weights=[2, 1, 1], rng=0)     # closer to A
st.sliced_wasserstein_barycenter([A, B, C], init=A, rng=0)                # start from A
```

- **Standardize the columns first** if their scales differ, as for the parameters of a posterior. Otherwise the small ones are
  badly averaged:

  ```python
  scale = np.concatenate([A, B, C]).std(axis=0)
  Z = st.sliced_wasserstein_barycenter([A / scale, B / scale, C / scale], rng=0) * scale
  ```

- The clouds may have different sizes. If their points have weights, pass a list: `a=[a1, a2, a3]`, with `None` for equal
  weights. They are divided by their sum.
- Negative weights and points with NaN or infinite values raise an error.
- `n_points` is the size of the result, by default the size of the first cloud.
- Some points can lie slightly outside the range of the data. Clip them if a column has limits, such as an age.
- The result has no gradient, and the function does not run inside `jax.jit`.
- There is no barycenter on the sphere or on the circle: the average of unit vectors does not stay on the sphere.
- For images and covariance matrices, see the recipes in [Details](#average-of-images).

```{note}
This is the barycenter for the sliced distance. In general it is not the $\mathrm{W}_2$ barycenter. The problem is not convex,
so the result also depends on the start.
```

## A fair barycenter

The usual barycenter can be much closer to some clouds than to others. With `fair=True`, each projection counts only its most
distant cloud, which makes the distances closer to each other [^nguyen2025fair]:

```python
usual = st.sliced_wasserstein_barycenter([A, B, C], n_points=250, rng=0)
fair = st.sliced_wasserstein_barycenter([A, B, C], n_points=250, fair=True, rng=0)
for Z in (usual, fair):
    print([st.sliced_wasserstein(Z, cloud, n_projections=1000, rng=1) for cloud in (A, B, C)])
```

| SW from the barycenter to | A | B | C |
|---|---|---|---|
| usual | 1.61 | 2.92 | 2.00 |
| `fair=True` | 2.07 | 2.44 | 2.39 |

It treats all the clouds alike, so it takes no `weights`. The distances get closer, but they are not equal in general.

Example: [Barycenters and interpolation](../examples/barycenters_interpolation.md). Notebook: [Many measures at
once](../tutorials/09_many_distributions.ipynb).

## Details

### Average of images

An image is a cloud of pixels: the points are the pixel coordinates, and the weights are the intensities. An array
`(height, width)` passed directly would be read as `height` points. Leaving out the dark pixels makes it faster:

```python
def spot(row, col, size=16):                                     # a synthetic image
    i, j = np.mgrid[:size, :size]
    return np.exp(-((i - row) ** 2 + (j - col) ** 2) / 8)


images = [spot(4, 4), spot(12, 5), spot(8, 12)]
grid = np.stack(np.mgrid[:16, :16], axis=-1).reshape(-1, 2).astype(float)        # coordinates of the pixels
kept = [image.ravel() > 0.02 for image in images]
Z = st.sliced_wasserstein_barycenter([grid[k] for k in kept], [image.ravel()[k] for image, k in zip(images, kept)],
                                     n_points=500, n_iter=50, rng=0)
average = np.histogram2d(*Z.T, bins=16, range=[[-0.5, 15.5]] * 2)[0]             # back to an image
```

### Average of covariance matrices

The barycenter uses linear projections, so it is for vectors: flattened matrices would give a result that is not symmetric. For
symmetric positive definite matrices, average the upper triangles of their logarithms, then go back:

```python
from scipy.linalg import expm, logm

G, H = rng.normal(size=(2, 40, 3, 6))
P, Q = G @ G.transpose(0, 2, 1) / 6, 2 * H @ H.transpose(0, 2, 1) / 6          # two sets of covariance matrices (40, 3, 3)
i, j = np.triu_indices(3)
scale = np.where(i == j, 1.0, np.sqrt(2))                                      # keeps the norm of the matrices
logs = [np.stack([logm(C)[i, j] * scale for C in sets]) for sets in (P, Q)]    # (40, 6)
Z = st.sliced_wasserstein_barycenter(logs, rng=0) / scale
L = np.zeros((len(Z), 3, 3))
L[:, i, j] = L[:, j, i] = Z
average = np.stack([expm(C) for C in L])                                       # (40, 3, 3), symmetric positive definite
```

## References

[^rabin2011wasserstein]: J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011.

[^bonneel2015sliced]: N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.

[^nguyen2025fair]: K. Nguyen, H. Nguyen, N. Ho. [Towards Marginal Fairness Sliced Wasserstein Barycenter](https://arxiv.org/abs/2405.07482). ICLR 2025. `fair=True` is their second surrogate problem.
