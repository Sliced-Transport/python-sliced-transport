# Sliced kernels and embeddings

Here each data point is itself a cloud: a document, an image, a patient. These functions compare many clouds at once, with the
same projections for all of them, and connect them to methods for vectors: kernel methods, k-means, linear models.

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
Xs = [rng.normal(size=(n, 3)) for n in (100, 150, 120)]        # three clouds
Ys = [rng.normal(size=(80, 3)) + 1 for _ in range(2)]          # two clouds

D = st.pairwise_sliced_wasserstein(Xs, Ys, p=2, n_projections=100, rng=0)      # (N, M) matrix of SW_p
K = st.sliced_wasserstein_kernel(Xs, gamma=1.0, p=2, rng=0)                    # exp(-gamma SW_p^p), Gram matrix
E = st.sliced_wasserstein_embedding(Xs, n_projections=100, n_quantiles=100, rng=0)   # (N, features)
```

| I want | Use |
|---|---|
| all the distances | `pairwise_sliced_wasserstein` [^rabin2011wasserstein] [^bonneel2015sliced] |
| a kernel method, such as an SVM or a Gaussian process | `sliced_wasserstein_kernel` [^kolouri2016sliced] [^carriere2017sliced] [^meunier2022distribution] |
| vectors, for k-means, nearest neighbours or a linear model | `sliced_wasserstein_embedding` [^kolouri2016sliced] [^naderializadeh2021pooling] |
| to store large clouds as small summaries | `sliced_sketch` [^akbari2026sketches] |
| one distance between two whole collections of clouds | `vertical_sliced_wasserstein` [^akbari2026vertical] |

`Xs` is a list of clouds `(n_i, d)` of any sizes or an array `(N, n, d)`, with optional weights `a` (one vector per cloud). The
first three functions take any projection on the line and any [quantile estimator](line.md#other-quantile-estimators):

```python
sphere = [x / np.linalg.norm(x, axis=1, keepdims=True) for x in Xs]
st.sliced_wasserstein_embedding(sphere, projection=st.projections.Stereographic(), rng=0)       # clouds on the sphere
st.pairwise_sliced_wasserstein(Xs, quantile=st.TrimmedQuantile(0.05), rng=0)        # ignores a few points far away
```

With many projections, `chunk_size=100` computes 100 of them at a time, with the same result and
[less memory](sliced.md#less-memory-with-chunk_size).

## Kernel

$\exp(-\gamma\, \mathrm{SW}_p^p)$ is positive definite for $p = 1$ and $p = 2$ (other orders are rejected)
[^kolouri2016sliced] [^carriere2017sliced] [^meunier2022distribution]. This holds for every fixed set of projection parameters,
so the Gram matrix is positive semidefinite at any `n_projections`. For test data use the parameters of the training data: the
same integer `rng` or `theta`.

**Choose `gamma` from the data.** With a poor value, all entries of $K$ are close to 1 or to 0. A common start is one over the
median of $\mathrm{SW}_p^p$, then cross-validation around it:

```python
D = st.pairwise_sliced_wasserstein(Xs, p=2, rng=0)
gamma = 1 / np.median(D[np.triu_indices(len(Xs), 1)] ** 2)
K = st.sliced_wasserstein_kernel(Xs, gamma=gamma, p=2, rng=0)
```

With scikit-learn, pass the kernel as a matrix. `labels` has one label per cloud, and `new` is a list of new clouds:

```{code-block} python
from sklearn.svm import SVC

model = SVC(kernel="precomputed").fit(K, labels)
model.predict(st.sliced_wasserstein_kernel(new, Xs, gamma=gamma, p=2, rng=0))      # the same rng
```

To try many values of `gamma`, compute the distances only once: for $p = 2$, `np.exp(-gamma * D**2)` is the kernel, and
`SVC(gamma=gamma)` on the [embedding](#embedding) is nearly the same.

## Embedding

The embedding holds the quantiles of every projection on a grid of `n_quantiles` levels, scaled so that
$\|e_i - e_j\|_p \approx \mathrm{SW}_p$ [^naderializadeh2021pooling]. It is exact when the clouds are uniform and their sizes
divide `n_quantiles`, and approximate otherwise. For a cloud with more points than `n_quantiles`, the grid leaves out the most
extreme quantiles: with heavy tails or outliers, raise `n_quantiles`, or the distances come out too small.

**Store the vectors**, for example in a vector database. Draw the projection parameters once, save them, and pass them every
time. An integer `rng` gives other parameters in another library, or in PyTorch with another precision, and vectors with
different parameters cannot be compared:

```python
theta = st.SphereIID().sample(50, 3, rng=0, like=Xs[0])          # save it next to the vectors
options = dict(theta=theta, n_quantiles=20, split_mean=True)     # with theta, ask for the exact mean term
stored = st.sliced_wasserstein_embedding(Xs, **options)
query = st.sliced_wasserstein_embedding(Ys[:1], **options)        # comparable with the stored ones
```

A vector has `n_projections * n_quantiles` numbers, plus $d$ for $p = 2$. Fewer projections and quantiles give shorter vectors
and a less accurate distance.

For $p = 2$, `pairwise_sliced_wasserstein` and `sliced_wasserstein_embedding` use the split with the
[exact mean term](accuracy.md#the-exact-mean-term) [^nadjahi2021fast] (`split_mean=True`), so a value can
differ slightly from that of `sliced_wasserstein`. The embedding then has $d$ extra coordinates, the mean divided by
$\sqrt d$. When you pass `theta`, the default is the plain average over these projections, without the extra coordinates. Pass
`split_mean=True` if they are uniform random directions.

**Clouds of very different sizes** can be far apart only because small samples are noisy: leave out the smallest clouds, or
draw the same number of points from every cloud.

The pairwise distances are fastest when all clouds have the same number of points. For hundreds of clouds of different sizes,
compute the embedding once and take the distances between its rows.

## Sketches: small summaries with error bounds

To store many large clouds, or to compare one with many others, summarize each cloud once. A sketch [^akbari2026sketches]
keeps on each projection the few weighted points closest to the projected cloud:

```python
A, B = rng.normal(size=(20000, 3)), rng.normal(size=(15000, 3)) + 1
mu = st.sliced_sketch(A, n_atoms=16, n_projections=50, rng=0)
nu = st.sliced_sketch(B, n_atoms=16, theta=mu.theta)             # the same projections

st.sketch_sliced_wasserstein(mu, nu)
value, lower, upper = st.sketch_sliced_wasserstein(mu, nu, return_bounds=True)
```

- **The bounds** contain the distance between the clouds computed with all their points and the same projections (not the
  error of a finite number of projections). If they are far apart, increase `n_atoms`. To compare with the points, use
  `st.sliced_wasserstein(A, B, theta=mu.theta)`: `rng=0` alone also uses the [exact mean term](accuracy.md).
- **Close clouds.** A lower bound of 0 means that the value is mostly the error of the sketches, and usually too large:
  increase `n_atoms`, or use the points.
- **Size and time.** A sketch holds `atoms`, `weights` and `energies` (only for the bounds), three arrays
  `(n_projections, n_atoms)`; `theta` is shared. It runs on the CPU and takes much more time than a sort (some seconds or more
  above), so it pays off when a cloud is compared many times.
- For distances without bounds, use `quantile=st.KMeansQuantile(16)` in `pairwise_sliced_wasserstein`; for points in batches,
  a [stream](streaming.md).

## Vertical SW: distance between two collections (experimental)

Vertical sliced Wasserstein (VSW) [^akbari2026vertical] gives one number for two sets of clouds, such as two groups of
patients:

```python
st.vertical_sliced_wasserstein(Xs, Ys, bandwidth=1.0, rng=0)
```

Each projection is a random smooth function, and a cloud becomes its average over the points. 1D optimal transport compares
the two collections of averages, so no transport problem is solved inside the clouds.

- **Choose the `bandwidth`**, the length over which the random functions vary, in the unit of the points. Smaller details are
  not seen. The median distance between points is a common start.
- For one cloud on each side and `p=2`, VSW is the maximum mean discrepancy (MMD) [^gretton2012kernel] with the
  Gaussian kernel $e^{-\lVert x - y\rVert^2 / (2 b^2)}$, where $b$ is the `bandwidth`.
- `st.fourier_mean_embedding` gives the vector of each cloud: means of random Fourier features [^rahimi2007random].

The method is from a 2026 preprint [^akbari2026vertical].

Examples: [Recognize 3D objects from their points](../examples/distribution_classification.md), [Which directions
changed?](../examples/changed_directions.md). Notebook: [Many measures at once](../tutorials/09_many_distributions.ipynb).

## References

[^rabin2011wasserstein]: J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011.

[^bonneel2015sliced]: N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.

[^kolouri2016sliced]: S. Kolouri, Y. Zou, G. K. Rohde. [Sliced Wasserstein Kernels for Probability Distributions](https://arxiv.org/abs/1511.03198). CVPR 2016.

[^carriere2017sliced]: M. Carrière, M. Cuturi, S. Oudot. [Sliced Wasserstein Kernel for Persistence Diagrams](https://arxiv.org/abs/1706.03358). ICML 2017.

[^meunier2022distribution]: D. Meunier, M. Pontil, C. Ciliberto. [Distribution Regression with Sliced Wasserstein Kernels](https://arxiv.org/abs/2202.03926). ICML 2022.

[^naderializadeh2021pooling]: N. Naderializadeh, J. Comer, R. Andrews, H. Hoffmann, S. Kolouri. [Pooling by Sliced-Wasserstein Embedding](https://papers.nips.cc/paper_files/paper/2021/hash/1bc2029a8851ad344a8d503930dfd7f7-Abstract.html). NeurIPS 2021.

[^akbari2026vertical]: E. Akbari, A. Moradipari, K. Han, H. Pirsiavash, Y. Bai, R. Diaz Martin, S. Kolouri. [Vertical Sliced Wasserstein Distances for Meta-Measures](https://arxiv.org/abs/2610.20743). arXiv:2610.20743, 2026.

[^nadjahi2021fast]: K. Nadjahi, A. Durmus, P. E. Jacob, R. Badeau, U. Şimşekli. [Fast Approximation of the Sliced-Wasserstein Distance Using Concentration of Random Projections](https://arxiv.org/abs/2106.15427). NeurIPS 2021.

[^gretton2012kernel]: A. Gretton, K. M. Borgwardt, M. J. Rasch, B. Schölkopf, A. Smola. [A Kernel Two-Sample Test](https://www.jmlr.org/papers/v13/gretton12a.html). Journal of Machine Learning Research 13, 2012.

[^rahimi2007random]: A. Rahimi, B. Recht. [Random Features for Large-Scale Kernel Machines](https://papers.nips.cc/paper_files/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html). NeurIPS 2007.

[^akbari2026sketches]: E. Akbari, J. Liu, K. Hamm, S. Kolouri. [Sliced Wasserstein Sketches with Error Certificates](https://arxiv.org/abs/2610.20788). arXiv:2610.20788, 2026.
