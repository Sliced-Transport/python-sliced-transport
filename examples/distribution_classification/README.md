# Recognize 3D objects from their points

A 3D scanner returns a cloud of points, with another number of points each time and in no order. Sliced Wasserstein (SW) turns
every cloud into one vector, and then any tool for vectors can compare, map or classify the clouds.

![Clouds of eight kinds of objects, a map of their vectors, and the share of new clouds recognized](outputs/objects.png)

Top: one cloud of every kind, with 150 to 500 noisy points and seen from a random side. Bottom left: 480 clouds, close together when their
vectors are close. Bottom right: how often the nearest training vector gives the right kind.

## The key code

```python
import numpy as np
import sliced_transport as st
from sklearn.neighbors import KNeighborsClassifier

rng = np.random.default_rng(0)
labels = np.arange(120) % 2                                              # 0: balls, 1: cubes
sizes = rng.integers(100, 300, 120)                                      # another number of points each time
clouds = [rng.uniform(-1.7, 1.7, (n, 3)) if k else rng.normal(size=(n, 3))
          for n, k in zip(sizes, labels)]

E = st.sliced_wasserstein_embedding(clouds, n_projections=50, rng=0)     # one vector per cloud
D = st.pairwise_sliced_wasserstein(clouds, n_projections=50, rng=0)      # or all the distances
print(np.linalg.norm(E[0] - E[1]), D[0, 1])                              # nearly equal

model = KNeighborsClassifier(1).fit(E[:80], labels[:80])
print(model.score(E[80:], labels[80:]))                                  # share of new clouds recognized
```

`E` can go into any tool for vectors: a linear classifier, k-means, PCA or t-SNE. `D` can go into nearest neighbors, or into a kernel
`np.exp(-gamma * D**2)`.

## What we see

- **Few training clouds are enough.** With 10 clouds of every kind, 97% of the new clouds are recognized, and 99.5% with 20.
- **Close to exact optimal transport, and much faster.** With 5 training clouds of every kind and 80 new ones, SW recognizes 0.91 and
  exact $\mathrm{W}_2$ 0.94. The 3,200 exact distances take 38 s, and the vectors of all the clouds 0.03 s.
- **The map shows more than the kind.** Shelves and chairs form rings: the place on the ring is the side from which the object
  is seen.

## Run it

```bash
pip install pot scikit-learn matplotlib
pip install mitsuba          # optional, for the pictures in 3D
cd examples/distribution_classification
python distribution_classification.py            # about 45 s on a CPU
```

## Details

Share of 200 new clouds recognized, mean and standard deviation over 5 seeds:

| training clouds of every kind | 2 | 5 | 10 | 20 | 40 |
|---|---|---|---|---|---|
| SW vectors | 0.837 (0.033) | 0.920 (0.011) | 0.973 (0.012) | 0.995 (0.003) | 0.999 (0.002) |
| histograms along the axes | 0.822 (0.039) | 0.912 (0.010) | 0.953 (0.014) | 0.977 (0.012) | 0.990 (0.003) |
| counts in 6 x 6 x 6 cells | 0.729 (0.018) | 0.862 (0.028) | 0.933 (0.025) | 0.975 (0.016) | 0.991 (0.007) |
| moments | 0.705 (0.035) | 0.825 (0.019) | 0.910 (0.018) | 0.963 (0.007) | 0.985 (0.004) |

- Every object is built from boxes and tubes of random sizes. The clouds are turned around the vertical axis, centered, and scaled
  to the same mean squared norm. The noise has standard deviation 0.02.
- SW: 50 random projections. Histograms along the axes: 20 bins on each of the three axes. Moments: covariances and third
  moments, standardized. All the methods use the nearest neighbor.
- Use clouds when the data are clouds. On small centered images, where every pixel has its fixed place, comparing the pixels
  directly works as well.

## Methods and papers

- **Sliced Wasserstein embedding** (`st.sliced_wasserstein_embedding`): S. Kolouri, Y. Zou, G. K. Rohde. [Sliced Wasserstein
  Kernels for Probability Distributions](https://arxiv.org/abs/1511.03198). CVPR 2016. N. Naderializadeh, J. Comer, R.
  Andrews, H. Hoffmann, S. Kolouri. [Pooling by Sliced-Wasserstein
  Embedding](https://papers.nips.cc/paper_files/paper/2021/hash/1bc2029a8851ad344a8d503930dfd7f7-Abstract.html). NeurIPS
  2021.
- **Sliced Wasserstein (SW)** (`st.sliced_wasserstein`): J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter
  and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011. N. Bonneel, J. Rabin, G.
  Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3).
  Journal of Mathematical Imaging and Vision 51(1), 2015.
