# Compare several point clouds

Which datasets look alike? Here each dataset is a cloud of points. One call gives the table of all the distances, and another one turns each cloud
into a vector.

![Distances between 18 clouds, and a map with one point per cloud](outputs/clouds.png)

Left: the distances between 18 clouds of three kinds. Right: each cloud is one point, and the three kinds form three groups.

## The key code

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
clouds = [rng.normal(size=(rng.integers(100, 300), 2)) + shift for shift in (0, 0, 4)]      # different sizes

D = st.pairwise_sliced_wasserstein(clouds, n_projections=100, rng=0)          # (3, 3): all the distances
E = st.sliced_wasserstein_embedding(clouds, n_projections=100, rng=0)         # one vector per cloud
```

## Good to know

- **The clouds can have different sizes**, and weights.
- **The vectors work with any tool for tables**: here principal components, but also clustering or a classifier.

**Next:** [Recognize 3D objects from their points](../distribution_classification/README.md).

## Run it

```bash
pip install matplotlib
cd examples/basic_many_clouds
python many_clouds.py            # a few seconds on a CPU
```

## Methods and papers

- **Sliced Wasserstein distance** (`st.pairwise_sliced_wasserstein`): J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011. N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.
- **Embedding** (`st.sliced_wasserstein_embedding`): S. Kolouri, Y. Zou, G. K. Rohde. [Sliced Wasserstein Kernels for Probability Distributions](https://arxiv.org/abs/1511.03198). CVPR 2016.
