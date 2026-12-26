# Fitting points on a sphere

Great-circle projections fit particles to data on a sphere, and the particles never leave it. Here 1,500 evenly spread
particles move until they follow a data set.

![Particles on the map of the sphere before and after the flow](outputs/mollweide.png)

Vermillion: dense data. Blue: particles at the start and after 400 steps.

![The data, the start, and the particles after the flow for three sets of circles](outputs/sphere_3d.png)

The same particles on the sphere, for three ways to choose the great circles.

## The key code

```python
import torch
import sliced_transport as st

def on_sphere(x):
    return x / x.norm(dim=1, keepdim=True)

X = on_sphere(torch.randn(500, 3))                                      # particles
Y = on_sphere(torch.randn(500, 3) * 0.3 + torch.tensor([0.0, 0, 1]))    # data around the north pole

generator = torch.Generator().manual_seed(1)
for step in range(100):
    X.requires_grad_(True)
    loss = st.sliced_cost(X, Y, projection=st.SphereToCircle(), n_projections=32, rng=generator)    # new circles
    gradient, = torch.autograd.grad(loss, X)
    X = on_sphere(X.detach() - 0.5 * len(X) * 19.7 * gradient)          # 19.7 = (2 pi)^2 / 2: turns to angles
print(st.spherical_sliced_wasserstein(X, Y, n_projections=100, rng=0))
```

## What we see

- **Well-spread circles give a much more precise distance**: with 32 circles, the quasi-Monte Carlo samplers have 20 to 25 times
  less spread than random circles.
- With new circles at each step, every sampler fits the data: the exact distance falls from 0.49 to 0.02 or less,
  and the distance to new data is that of two samples (0.116).
- **New circles matter.** With the same 32 circles at every step, the error stops at 0.084, more than four times higher
  (3.4 to 9.4 times over four other seeds on two GPUs).

## Run it

```bash
pip install torch pot matplotlib
pip install mitsuba          # optional, for the pictures in 3D
cd examples/spherical_density_fitting
python spherical_flow.py               # about 40 s on an RTX 3060
```

## Details

- Loss: the spherical sliced Wasserstein distance of Bonet et al. (2023). 400 steps, 32 circles per step, step size 0.5,
  falling over the second half, at most 0.2 rad per step.
- Data: six von Mises-Fisher "continents" and points around an arc of a great circle.

| sampler | construction |
|---|---|
| random circles | `StiefelIID(2)` (Haar frames) |
| spiral circles, rotated | `StiefelQMC(randomize="rotation")`: great circles whose normals are spiral QMC points, fresh random rotation per step |
| Coulomb circles, rotated | `StiefelQMC(normals=FixedQMC("coulomb"), randomize="rotation")`: the shipped minimal-Coulomb-energy set of 32 normals, randomly rotated |
| Coulomb circles, fixed | `StiefelQMC(normals=FixedQMC("coulomb"))`: the same 32 great circles at every step (deterministic, no rotation) |

Exact $\mathrm{W}_2$ with cost $\arccos(\langle z, y \rangle)^2$ (seed 0):

| sampler | $\mathrm{W}_2$ to target, start | $\mathrm{W}_2$ to target, final | $\mathrm{W}_2$ held-out, final |
|---|---|---|---|
| random circles | 0.4905 | 0.0202 | 0.1157 |
| spiral circles, rotated | 0.4905 | 0.0161 | 0.1160 |
| Coulomb circles, rotated | 0.4905 | 0.0195 | 0.1154 |
| Coulomb circles, fixed | 0.4905 | **0.0838** | 0.1193 |

Spread of the $\mathrm{SSW}_2^2$ estimate at the start (50 draws, L = 32):

| sampler | rel. std |
|---|---|
| random circles | 0.089 |
| spiral circles, rotated | 0.0036 |
| Coulomb circles, rotated | 0.0043 |

The error of the flow itself is set by the size and number of its steps.

## Methods and papers

- **Spherical sliced Wasserstein** (`st.SphereToCircle`): C. Bonet, P. Berg, N. Courty, F. Septier, L. Drumetz, M.-T. Pham. [Spherical Sliced-Wasserstein](https://arxiv.org/abs/2206.08780). ICLR 2023.
- **Quasi-Monte Carlo directions, here for frames** (`st.StiefelQMC`): K. Nguyen, N. Bariletto, N. Ho. [Quasi-Monte Carlo for 3D Sliced Wasserstein](https://arxiv.org/abs/2309.11713). ICLR 2024.
