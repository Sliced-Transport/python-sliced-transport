# A first sliced Wasserstein distance

How far apart are two point clouds, two tables with one sample per row? The Wasserstein distance is the smallest average cost of
moving one cloud onto the other, and the sliced Wasserstein distance averages it over random 1D projections.

![Two clouds and their projections on three directions](outputs/distance.png)

Left: the two clouds and their distance with 200 random directions. The other pictures show the projected points for three directions. The clouds
are far apart in the first direction and close in the last one.

## The key code

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 2)) * [1.5, 0.5]              # one point per row
Y = rng.normal(size=(400, 2)) * [0.5, 1.0] + [3, 1]     # the sizes can differ

distance = st.sliced_wasserstein(X, Y, n_projections=200, rng=0)
```

## Good to know

- **The directions are random.** With `rng=0` every call gives the same ones. More projections give a smaller error, and `n_projections="auto"` chooses their number.
- **PyTorch and JAX** arrays work in the same way, on the CPU or a GPU.
- **The same by hand:** the script also projects the points with `st.Linear()` and solves each line with `st.solve_line`.

**Next:** [Find which point goes to which](../basic_plan/README.md), or [use the distance as a loss](../basic_loss/README.md).

## Run it

```bash
pip install matplotlib
cd examples/basic_distance
python distance.py            # a few seconds on a CPU
```

## Methods and papers

- **Sliced Wasserstein distance** (`st.sliced_wasserstein`): J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011. N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.
