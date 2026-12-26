# Distance between labeled datasets (s-OTDD)

The sliced optimal transport dataset distance (s-OTDD) compares two labeled datasets, even with different classes. Unlike a
distance between the images alone, it sees wrong labels, because it replaces a label by the images of its class.

![s-OTDD against the exact distance, and with wrong labels](outputs/dataset_distance.png)

Left: s-OTDD orders pairs of datasets almost like the exact distance (OTDD). Middle: with shuffled labels, s-OTDD and OTDD
grow. Right: the time of s-OTDD grows slowly with the number of images.

## The key code

`project`, in the script, maps each labeled image to one number per projection:

```python
import numpy as np
import sliced_transport as st
from dataset_distance import draw_slices, project                       # the script of this folder

rng, p = np.random.default_rng(0), 2
X, Y = rng.normal(size=(200, 10)), rng.normal(size=(150, 10)) + 1       # features, one row per point
x_labels, y_labels = rng.integers(3, size=200), rng.integers(4, size=150)
theta, psi, orders = draw_slices(500, 10, rng)                          # 500 projections

u = project(X, x_labels, theta, psi, orders)          # (L, n)
v = project(Y, y_labels, theta, psi, orders)          # (L, m)
distance = st.sliced_cost_from_projections(u, v, cost=p) ** (1 / p)
```

`s_otdd(X, x_labels, Y, y_labels)` does all of it.

## What we see

- **Close to the exact distance.** Over 80 pairs of subsets of the digits, the rank correlation with OTDD is 0.95. The images
  alone also give 0.95.
- **It sees the labels.** Shuffling all labels of one dataset multiplies s-OTDD by 2.6 and OTDD by 1.33, and leaves the image
  distance unchanged.
- **Vertical SW (VSW)**, which compares the two collections of classes, has a correlation of 0.94 and is multiplied by 2.5
  (code in Details).
- **Made for large datasets**: with 4,000 images per dataset, s-OTDD takes 1.1 s and OTDD 3.6 s, and the gap grows with the
  number of images. On small subsets of at most 400 images, OTDD is as fast or faster.

## Run it

```bash
pip install pot scipy scikit-learn matplotlib
cd examples/dataset_distance
python dataset_distance.py            # about 1.5 min
```

## Details

- Handwritten digits of scikit-learn, 2,000 projections, 5 moments. Each subset has 2 to 10 classes and at most 400 images.
  Shuffled values are averages of 10 seeds. For the times, digits are drawn again with some noise.
  The bandwidth of VSW is the median distance between images.

**Vertical SW**, with each class weighted by its share of the images:

```python
classes_x = [X[x_labels == c] for c in range(3)]
classes_y = [Y[y_labels == c] for c in range(4)]
a, b = [np.bincount(labels) / len(labels) for labels in (x_labels, y_labels)]

st.vertical_sliced_wasserstein(classes_x, classes_y, weights_x=a, weights_y=b, bandwidth=4.0)      # about the distance between two points
```

## Methods and papers

- **Sliced optimal transport dataset distance (s-OTDD)** (`st.sliced_cost_from_projections`): K. Nguyen, H. Nguyen, T. Pham, N. Ho. [Lightspeed Geometric Dataset Distance via Sliced Optimal Transport](https://proceedings.mlr.press/v267/nguyen25g.html). ICML 2025.
- **Vertical sliced Wasserstein (VSW)** (`st.vertical_sliced_wasserstein`): E. Akbari, A. Moradipari, K. Han, H. Pirsiavash, Y. Bai, R. Diaz Martin, S. Kolouri. [Vertical Sliced Wasserstein Distances for Meta-Measures](https://arxiv.org/abs/2610.20743). arXiv:2610.20743, 2026.
- **Optimal transport dataset distance (OTDD), the reference**: D. Alvarez-Melis, N. Fusi. [Geometric Dataset Distances via Optimal Transport](https://arxiv.org/abs/2002.02923). NeurIPS 2020.
- **Sliced Wasserstein (SW) of the images, for comparison** (`st.sliced_wasserstein`): J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011. N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.
