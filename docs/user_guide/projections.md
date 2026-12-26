# Choose a projection

A projection has two parts: the **projection function** $P_\theta$, which maps each point to a number on a line or a circle
(you choose it with `projection=`), and the **projection parameter** $\theta$, which selects one projection of the family (PST
draws $L$ of them at random, or you pass your own with `theta=`). For `st.Linear()`, $P_\theta(x) = \langle\theta, x\rangle$ and
$\theta \in \mathbb{S}^{d-1}$ is a direction. Other projections have other parameters, such as a great circle or a symmetric
matrix, so only those of the linear projection are called directions here. Angles and times of day need no projection: see
{doc}`circle`.

Vectors use `st.Linear()`; for other data, choose from the table below. Every projection works in both versions.
`st.Sliced(projection, reducer)` compares the projected points. `st.Lifted(projection, reducer, ground_cost)` uses each
projection to match the original points, and prices the matching with a ground cost of the original space.

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(500, 3)), rng.normal(size=(400, 3)) + 2

P = st.projections.Circular(r=2.0)
st.Sliced(P, st.Mean())(X, Y, rng=0)
distance, plan = st.Lifted(P, st.Min(), "euclidean")(X, Y, rng=0, return_plan=True)
```

## All the projections

| Your data | One row of the array | Projection | Ground cost for `Lifted` |
|---|---|---|---|
| Vectors | the vector | `Linear()` [^rabin2011wasserstein] [^bonneel2015sliced] | `Euclidean` |
| Vectors, nonlinear projection $\lVert x - r\theta\rVert$ | the vector | `Circular(r)` [^kolouri2019generalized] | `Euclidean` |
| Vectors with a metric $x^\top A y$ | the vector | `Mahalanobis(A)` [^bonet2025hadamard] | `MahalanobisDistance(A)` |
| Images | the image itself, see [below](#images-convolutions) | `Convolution()` [^nguyen2022revisiting] | `Euclidean` |
| Unit vectors, onto circles | the unit vector | `SphereToCircle()` [^bonet2023spherical] | `SphereGeodesic` |
| Unit vectors, onto lines | the unit vector | `Stereographic(pole)` [^tran2024stereographic] | `SphereGeodesic` |
| Hyperbolic space, Poincaré ball | the point of the ball | `Poincare(kind, curvature)` [^bonet2023hyperbolic] [^bonet2025hadamard] | `PoincareDistance` |
| Hyperbolic space, hyperboloid | $(x_0, x_s)$ | `Lorentz(kind, curvature)` [^bonet2023hyperbolic] [^bonet2025hadamard] | `LorentzDistance` |
| Covariance matrices | the matrix flattened, `S.reshape(n, -1)` | `SPDLogEuclidean()` [^bonet2023spd] [^bonet2025hadamard] | `LogEuclideanDistance` [^arsigny2006log] |
| Covariance matrices | the same | `SPDAffineInvariant()` [^bonet2023spd] [^bonet2025hadamard] | `AffineInvariantDistance` [^pennec2006riemannian] |
| Covariance matrices | the same | `SPDLogCholesky()` [^bonet2025hadamard] | your own function `c(x, y)` |
| Gaussians, or [mixtures of them](mixtures.md) | mean and covariance, `st.encode_gaussians(means, covariances)` | `GaussianBusemann1D()`, `GaussianBusemann()` [^bonet2026busemann], `GaussianMix()`, `GaussianSMix()` [^nguyen2026summarizing] | `BuresWasserstein` [^gelbrich1990formula] |
| Several components | the components, one after the other | `HierarchicalHybrid([(P1, D1), (P2, D2), ...])` [^nguyen2024hierarchical] | `HybridDistance([(c1, D1), (c2, D2), ...])` |

```{important}
On the CPU, PST refuses points outside the domain. On a GPU and inside `jax.jit` it does not check them, and they give a wrong
number or NaN. Keep the points of the Poincaré ball inside it, and divide the vectors of the sphere by their norm. Flatten the
matrices, with all $d^2$ entries: an array `(n, d, d)` can be read as a batch of `n` clouds. Covariance matrices must have full
rank. After an average reference or another linear constraint they do not: project them first onto the subspace of the data,
`Q.T @ S @ Q`.
```

The projections are in `st.projections` and the ground costs in `st.lifted`. A ground cost takes the exponent, such as
`st.lifted.PoincareDistance(2)`, which must be the `p` of the distance; `BuresWasserstein()` takes none, its exponent is 2. All
of them work with the reducers, batches, `chunk_size` and `n_projections="auto"`, on the three backends. For example, with
covariance matrices:

```python
A = rng.normal(size=(60, 3, 10))
S = A @ A.transpose(0, 2, 1) / 10                             # 60 covariance matrices, (60, 3, 3)
S1, S2 = S[:30].reshape(30, -1), 2 * S[30:].reshape(30, -1)   # one flattened matrix per row

spd = st.projections.SPDLogEuclidean()
st.Sliced(spd)(S1, S2, rng=0)
st.Lifted(spd, st.Min(), st.lifted.LogEuclideanDistance(2))(S1, S2, rng=0)
```

## Notes on the projections

**Axes** ($v$ and $-v$ mean the same). Distances on the sphere treat them as different points. Compare the matrices $vv^\top$,
which don't depend on the sign:

```python
V = rng.normal(size=(300, 3))
V /= np.linalg.norm(V, axis=1, keepdims=True)

def axes(V):
    return (V[:, :, None] * V[:, None]).reshape(len(V), -1)          # (n, d * d)

st.sliced_wasserstein(axes(V), axes(-V), rng=0)                      # 0
```

**Covariance matrices.** `SPDLogEuclidean()` is a good default. `SPDLogCholesky()` depends on the units: rescale the
matrices first so that their diagonals are about 1.

**Manifolds.** The hyperbolic, positive definite and Mahalanobis projections are those of Bonet, Drumetz and Courty
[^bonet2025hadamard] ([details](#manifold-projections)).

**Gaussians.** `GaussianBusemann` and `GaussianBusemann1D` are Busemann functions of geodesic rays of the Bures-Wasserstein
space [^bonet2026busemann].

**Nonlinear projections.** `Circular(r)` is the circular defining function of the generalized sliced Wasserstein distance
[^kolouri2019generalized]. Choose `r` on the scale of the data; for a very large `r` it gives the linear projection back.

**The sphere.** Three distances compare two clouds on the unit sphere, with lengths measured along it, and a fourth call
compares one cloud with the uniform measure:

```python
S = rng.normal(size=(300, 3)) + [1, 0, 0]
T = rng.normal(size=(200, 3)) + [0, 1, 0]
S, T = (Z / np.linalg.norm(Z, axis=1, keepdims=True) for Z in (S, T))

st.spherical_sliced_wasserstein(S, T, rng=0)         # great circles, exact OT on the circle
st.linear_spherical_sliced_ot(S, T, rng=0)           # great circles, linear circular OT
st.stereographic_sliced_wasserstein(S, T, rng=0)     # a stereographic projection, then lines
st.spherical_sliced_wasserstein_uniform(S, rng=0)    # distance to the uniform measure of the sphere
```

The three use great circles [^bonet2023spherical], great circles with linear circular OT [^liu2025linear] and the
stereographic projection [^tran2024stereographic]. Compare values of one distance only, since their scales differ; the
stereographic one is $1/\pi$ times that of its paper. `Stereographic()` draws a random pole for every projection,
`Stereographic(pole)` keeps yours.

Normalized embeddings with hundreds of coordinates can also use the ordinary `st.sliced_wasserstein`, which is faster.

**Places on Earth.** Convert latitude and longitude to unit vectors. The spherical distance is in full turns, so multiply by the
length of the equator, about 40,030 km for the mean radius:

```python
def to_sphere(lat, lon):                                         # in degrees
    lat, lon = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)

storms1 = to_sphere(rng.normal(18, 5, 300), rng.normal(-60, 8, 300))
storms2 = to_sphere(rng.normal(22, 5, 200), rng.normal(-55, 8, 200))
km = 40030 * st.spherical_sliced_wasserstein(storms1, storms2, p=1, rng=0)
```

For a field on a grid, the points are the cells, with weights the field times `cos(lat)`, divided by their sum. Leave out the
masked cells. The lifted distance with `"sphere_geodesic"` is in radians: multiply by the radius, 6,371 km. It is an upper bound that can be far from the exact distance on a grid.

## Several components: the hybrid projection

Points often have components on different domains, such as positions and unit normals of a 3D mesh. `HierarchicalHybrid`
projects each component with the projection of its domain, then merges the coordinates with a random unit vector $\psi$:
$\sum_k \psi_k P_{\theta_k}(x_k)$. This gives the hierarchical hybrid sliced Wasserstein distance [^nguyen2024hierarchical],
and with Busemann projections and a $\psi$ without negative entries the projection of a product of Hadamard manifolds
[^bonet2025hadamard].

```python
def unit(Z):
    return Z / np.linalg.norm(Z, axis=1, keepdims=True)

X6 = np.concatenate([X, unit(rng.normal(size=X.shape))], axis=1)       # rows: [position (3), unit normal (3)]
Y6 = np.concatenate([Y, unit(rng.normal(size=Y.shape))], axis=1)
P = st.projections.HierarchicalHybrid([(st.Linear(), 3), (st.projections.Circular(r=1.0), 3)])
st.Sliced(P)(X6, Y6, n_projections=200, rng=0)

c = st.lifted.HybridDistance([(st.Euclidean(2), 3), (st.SphereGeodesic(2), 3)])
distance, plan = st.Lifted(P, st.Min(), c)(X6, Y6, rng=0, return_plan=True)
```

Any projection onto the line can be a component, including another hybrid one.

## Images: convolutions

A linear projection of a flattened image ignores which pixels are neighbours. `Convolution` maps an image to one
number by a stack of convolutions with random kernels [^nguyen2022revisiting]:

```python
images1, images2 = rng.random((50, 3, 28, 28)), rng.random((40, 3, 28, 28))    # (n, c, h, w); (n, h, w) also works
st.convolution_sliced_wasserstein(images1, images2, activation=np.tanh, n_projections=200, rng=0)

# the same, written out, and the lifted version
P = st.projections.Convolution()                       # reads the size from the images
st.Sliced(P)(images1, images2, n_projections=200, rng=0)
distance, plan = st.Lifted(P, st.Min(), "euclidean")(images1, images2, rng=0, return_plan=True)
```

**Which one for images?** `st.sliced_wasserstein` on flattened images compares the pixels one by one and needs fewer
projections, since the [exact mean term](accuracy.md#the-mean-difference-is-computed-exactly) is only for linear projections.
Convolutions use the neighbours of a pixel. Their values vary more with the seed: use more projections, and the same `rng` to
compare several sets. See [layers and activations](#convolution-layers).

**Two single images.** Use the pixels as points: `st.sliced_wasserstein(image1.reshape(-1, 3), image2.reshape(-1, 3))` compares
their colors.

## Details

### The function and the parameter of each projection

| Projection | Projection function $P_\theta(x)$ | Projection parameter $\theta$ |
|---|---|---|
| `Linear()` | $\langle\theta, x\rangle$ | a direction: a unit vector of $\mathbb{R}^d$ |
| `Circular(r)` | $\lVert x - r\theta\rVert$ | a unit vector, which gives the center $r\theta$ |
| `Mahalanobis(A)` | $x^\top A \theta$ | a vector with $\theta^\top A \theta = 1$ |
| `Convolution()` | the image after a stack of convolutions | the kernels |
| `SphereToCircle()` | the position of the projected point on a great circle, in $[0, 1)$ | a great circle: two orthonormal vectors |
| `Stereographic()` | $\langle\theta, h(x)\rangle$, where $h(x)$ has the direction of the part of $x$ orthogonal to the pole, and the length (angle between $x$ and the opposite pole) / $\pi$ | a unit vector $\theta$ and a pole orthogonal to it, in this order; only $\theta$ with a fixed `pole` |
| `Poincare()`, `Lorentz()` | the horospherical or geodesic coordinate, for the negative `curvature` $K$ (default $-1$): the ball has radius $1 / \sqrt{-K}$, and the hyperboloid is $\langle x, x\rangle = 1 / K$ | a unit vector, which gives a geodesic from the origin |
| `SPDLogEuclidean()` | $\langle\theta, \log x\rangle$ | a symmetric matrix of norm 1, with eigenvectors and eigenvalues drawn uniformly |
| `SPDAffineInvariant()` | the Busemann function of the affine-invariant metric | a symmetric matrix of norm 1 |
| `SPDLogCholesky()` | an inner product with the logarithmic Cholesky factor of $x$ | a lower triangular matrix of norm 1 |
| `GaussianBusemann1D()`, `GaussianMix()` and the other Gaussian ones | a function of the mean and the covariance, given in the [reference](../api.rst) of each class | unit vectors, weights and, for some, a symmetric matrix |
| `HierarchicalHybrid(...)` | $\sum_k \psi_k P_{\theta_k}(x_k)$ | the weights $\psi$, and one parameter $\theta_k$ per component |

`P(X, theta)` applies the function, and `P.default_sampler().sample(L, D, rng=0, like=X)` draws $L$ parameters for rows of length $D$:

```python
P = st.projections.Circular(r=2.0)
theta = P.default_sampler().sample(5, X.shape[1], rng=0, like=X)
P(X, theta).shape                                              # (5, 500)
```

### Samplers

Each projection has its own default sampler. The samplers of directions, such as `st.GaussianQMC()` and
`st.SphereOrthogonal()`, are for `Linear`, `Circular`, `Poincare` and `Stereographic(pole)`, and `st.StiefelQMC()` is for
`SphereToCircle` in 3D. The other projections raise an error with them: their parameters have another shape or distribution.
With the pole `[0, 0, 1]`, use `st.EqualAreaQMC(randomize="rotation")`, because the first direction of the fixed set is the pole.

### Manifold projections

For hyperbolic space, `kind="busemann"` is the horospherical projection and `kind="geodesic"` the coordinate of the closest
point of the geodesic. Use float64 for points far from the origin: along the direction of the point itself, the geodesic
coordinate has an error of up to 0.14 at distance 8 in float32, and 0.0007 at distance 15 in float64 (curvature $-1$).
`SPDAffineInvariant` needs a Cholesky factorization per projection and point and does not differentiate theta.
`SPDAffineInvariant()` and `SPDLogCholesky()` follow other geometries than `SPDLogEuclidean()`.

### Convolution layers

The stack of layers is chosen from the image size:

- `layers="stride"` (default): 2 x 2 kernels of stride 2 halve the image while its sides are even, then one kernel of the
  remaining size, e.g. 2, 2, 7 for 28 x 28. An odd side is first reduced by one, with a 2 x 2 kernel of stride 1.
- `"dilation"`: the same kernels with a dilation instead of a stride.
- `"base"`: kernels of half the side plus one, e.g. 15, 8, 7 for 28 x 28, which is slower for large images.

To design your own, pass a list of layers; `st.projections.conv_layers((28, 28), "stride")` returns the default one. The
output must be a single number, and `ConvLayer()` without a kernel size covers what remains:

```python
L = st.projections.ConvLayer
layers = [L(5, stride=2, channels=8), L(3, stride=2), L()]
st.convolution_sliced_wasserstein(images1, images2, rng=0, layers=layers)
```

- `activation=torch.tanh` (or any elementwise function) is applied between the layers. The projection is then nonlinear and
  needs the feature maps of every image and projection; bound the memory with `chunk_size`. Divide images in 0-255 by 255
  first: `tanh` saturates on large values, and the distance then no longer sees the differences.
- The kernel of each output channel is uniform on a unit sphere. For your own law, build them and pass `theta=P.pack(kernels)`.
- Without an activation the kernels are combined into one direction per projection, so the cost is close to that
  of a linear projection.

## Adding a projection

Write a class with `topology`, `param_shape(D)`, `default_sampler()` and
`__call__(X, theta)`; see {doc}`extending`. Both versions then work with it.

Examples: [Data on manifolds](../examples/manifold_data.md), [Convolution projections for
images](../examples/image_convolution.md), [Point clouds with normals](../examples/points_with_normals.md), [Gaussian
mixtures](../examples/gaussian_mixtures.md).

## References

[^rabin2011wasserstein]: J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011.

[^bonneel2015sliced]: N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.

[^kolouri2019generalized]: S. Kolouri, K. Nadjahi, U. Simsekli, R. Badeau, G. K. Rohde. [Generalized Sliced Wasserstein Distances](https://arxiv.org/abs/1902.00434). NeurIPS 2019.

[^bonet2023hyperbolic]: C. Bonet, L. Chapel, L. Drumetz, N. Courty. [Hyperbolic Sliced-Wasserstein via Geodesic and Horospherical Projections](https://arxiv.org/abs/2211.10066). TAG-ML workshop at ICML 2023, PMLR 221.

[^bonet2023spd]: C. Bonet, B. Malézieux, A. Rakotomamonjy, L. Drumetz, T. Moreau, M. Kowalski, N. Courty. [Sliced-Wasserstein on Symmetric Positive Definite Matrices for M/EEG Signals](https://arxiv.org/abs/2303.05798). ICML 2023.

[^bonet2025hadamard]: C. Bonet, L. Drumetz, N. Courty. [Sliced-Wasserstein Distances and Flows on Cartan-Hadamard Manifolds](https://arxiv.org/abs/2403.06560). Journal of Machine Learning Research 26(32), 2025.

[^nguyen2022revisiting]: K. Nguyen, N. Ho. [Revisiting Sliced Wasserstein on Images: From Vectorization to Convolution](https://arxiv.org/abs/2204.01188). NeurIPS 2022.

[^tran2024stereographic]: H. Tran, Y. Bai, A. Kothapalli, A. Shahbazi, X. Liu, R. Diaz Martin, S. Kolouri. [Stereographic Spherical Sliced Wasserstein Distances](https://arxiv.org/abs/2402.02345). ICML 2024.

[^liu2025linear]: X. Liu, Y. Bai, R. Díaz Martín, K. Shi, A. Shahbazi, B. A. Landman, C. Chang, S. Kolouri. [Linear Spherical Sliced Optimal Transport: A Fast Metric for Comparing Spherical Data](https://arxiv.org/abs/2411.06055). ICLR 2025.

[^bonet2023spherical]: C. Bonet, P. Berg, N. Courty, F. Septier, L. Drumetz, M.-T. Pham. [Spherical Sliced-Wasserstein](https://arxiv.org/abs/2206.08780). ICLR 2023.

[^arsigny2006log]: V. Arsigny, P. Fillard, X. Pennec, N. Ayache. [Log-Euclidean Metrics for Fast and Simple Calculus on Diffusion Tensors](https://doi.org/10.1002/mrm.20965). Magnetic Resonance in Medicine 56(2), 2006.

[^pennec2006riemannian]: X. Pennec, P. Fillard, N. Ayache. [A Riemannian Framework for Tensor Computing](https://doi.org/10.1007/s11263-005-3222-z). International Journal of Computer Vision 66(1), 2006.

[^bonet2026busemann]: C. Bonet, E. Cazelles, L. Drumetz, N. Courty. [Busemann Functions in the Wasserstein Space: Existence, Closed-Forms, and Applications to Slicing](https://arxiv.org/abs/2510.04579). AISTATS 2026.

[^nguyen2026summarizing]: K. Nguyen, P. Mueller. [Summarizing Nonparametric Bayesian Mixture Posteriors - Sliced Optimal Transport Metrics for Gaussian Mixtures](https://arxiv.org/abs/2411.14674). Journal of Computational and Graphical Statistics 35(4), 2026.

[^gelbrich1990formula]: M. Gelbrich. [On a Formula for the L2 Wasserstein Metric between Measures on Euclidean and Hilbert Spaces](https://doi.org/10.1002/mana.19901470121). Mathematische Nachrichten 147(1), 1990.

[^nguyen2024hierarchical]: K. Nguyen, N. Ho. [Hierarchical Hybrid Sliced Wasserstein: A Scalable Metric for Heterogeneous Joint Distributions](https://arxiv.org/abs/2404.15378). NeurIPS 2024.
