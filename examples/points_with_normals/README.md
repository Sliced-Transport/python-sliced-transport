# Point clouds with normals

The hierarchical hybrid sliced Wasserstein distance moves a cloud of points with normals onto another one, with one projection
for the positions and one for the normals. A normal is the direction that the surface faces at a point. Here a sphere moves
to the Stanford bunny:

![A sphere becomes the bunny: the flow with hybrid projections above the flow with linear projections](outputs/sphere_to_bunny.png)

The color of a point is the direction of its normal. Every panel has its own scale, because the sphere also shrinks. With hybrid
projections (top), the shape appears earlier.

## The key code

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
N = rng.standard_normal((500, 3))
N /= np.linalg.norm(N, axis=1, keepdims=True)
X = np.c_[N, N]                                          # a sphere: position and normal in one row
Y = np.c_[2 * N[:, [1, 2, 0]], N]                        # a larger sphere with other normals

P = st.projections
hybrid = P.HierarchicalHybrid([(P.Linear(), 3), (P.Circular(1.0), 3)])    # 3 + 3 columns
print(st.sliced_wasserstein(X, Y, projection=hybrid, rng=0))
```

`HierarchicalHybrid` projects the positions linearly and the normals with the circular projection, then merges the two
coordinates into one.

## What we see

![Exact cost to the bunny against the steps, for three distances, with 10 and 100 projections per step](outputs/costs.png)

The curves show the exact Wasserstein cost to the bunny with a mixed ground cost, solved with POT:

$$c\big((x, u), (y, v)\big) = \|x - y\|_2^2 + \mathrm{angle}(u, v)^2,$$

for positions $x, y$ and normals $u, v$, with the angle in radians. With 100 projections per step:

| | start | step 80 | step 120 | step 160 | step 400 |
|---|---|---|---|---|---|
| hybrid projections | 0.971 | 0.215 | 0.060 | 0.011 | 0.0011 |
| linear projections of the six columns (SW) | 0.971 | 0.306 | 0.131 | 0.037 | 0.0015 |
| SW of the positions only | 0.971 | 0.042 | 0.041 | 0.041 | 0.041 |

- **The hybrid flow gets closer in fewer steps.** After 160 steps its cost is less than a third of the one with linear projections.
  With 10 projections per step the picture is the same.
- **The normals must be part of the distance.** With the positions only, the cost stops at 0.04, because the normals stay wrong.

## Run it

```bash
pip install torch pot matplotlib plyfile
pip install mitsuba          # optional, for the pictures in 3D
cd examples/points_with_normals
python normals.py            # about 2.5 minutes; downloads the mesh at the first run
python normals.py --quick    # small smoke test, writes outputs/quick/
python -m pytest -q
```

## Details

- The setting follows the paper of the hybrid projections: a sphere of radius 1, the bunny in its original size (about 0.15 wide), and the
  same step size for all distances. X moves by 0.02 times n times the gradient of the distance, with new projections at every
  step. The normals get length 1 after each step.
- The best choice depends on the data, mainly on the size of the positions compared with the normals. With a bunny as large as the
  sphere, linear projections need fewer steps.
- Curves: 1,000 points, means over three random samples of the sphere and the bunny. Picture: 6,000 points, 100 projections.
- In PST the mixed ground cost is `HybridDistance`.
- The mesh comes from the [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/). It is not for commercial use,
  and it is not part of PST.

## Methods and papers

- **Hierarchical hybrid sliced Wasserstein** (`st.projections.HierarchicalHybrid`): K. Nguyen, N. Ho. [Hierarchical Hybrid Sliced Wasserstein: A Scalable Metric for Heterogeneous Joint Distributions](https://arxiv.org/abs/2404.15378). NeurIPS 2024.
- **Sliced Wasserstein (SW), for comparison** (`st.sliced_wasserstein`): J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011.
