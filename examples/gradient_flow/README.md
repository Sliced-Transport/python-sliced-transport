# Gradient flows of 3D point clouds

The gradient of a sliced Wasserstein (SW) distance tells every point where to go. Following it turns one shape into another,
without correspondences.

![Animation: the Stanford bunny turns into the Armadillo](outputs/bunny_armadillo.gif)

10,000 points move from the bunny to points sampled on the Armadillo, and keep their bunny colors. The animation shows fewer and
fewer of the later steps, where the flow is slow. The same flow at eight steps:

![The Stanford bunny turns into the Armadillo](outputs/bunny_armadillo.png)

## The key code

```python
import torch
import sliced_transport as st

X = torch.randn(1000, 3) * 0.3                                         # start
Y = torch.nn.functional.normalize(torch.randn(1000, 3), dim=1)         # target: a sphere
generator = torch.Generator().manual_seed(0)

for step in range(100):
    X.requires_grad_(True)
    loss = st.sliced_cost(X, Y, n_projections=50, rng=generator)       # squared distance, new projections at each step
    gradient, = torch.autograd.grad(loss, X)
    X = X.detach() - len(X) / 2 * gradient                             # a step of size 1
print(st.sliced_wasserstein(X, Y))                                     # close to 0
```

The factor n / 2 cancels the 2 / n of the gradient of the mean squared displacement.

![A sphere becomes a torus](outputs/minimal.png)

The colors show the height of the points on the first sphere. Each title gives the exact distance to the torus.

## What we see

- **Bunny.** The exact $\mathrm{W}_2$ distance (on 2,000 points) falls from 0.431 to 0.096 after 35 steps and 0.057 after 4,000,
  about the distance between two samples of the Armadillo itself. The legs and arms take shape between steps 35 and 1,000.
- **Torus.** In `minimal_flow.py` the distance falls from 0.475 to 0.080 in 100 steps. A few points stay inside the hole.
- **Number of projections.** With new projections at every step, 10 converge as well as 1,000 and cost less.
- **What does not work.** The average cost of the sliced *plans* (lifted cost) as a loss shrinks the cloud. See the details.

## Run it

```bash
pip install torch pot matplotlib
pip install mitsuba                     # optional, for the pictures in 3D
cd examples/gradient_flow
python minimal_flow.py                  # sphere to torus, about 9 s
python flow_3d.py                       # comparison of losses, about 3.5 to 4 min on an RTX 3060

pip install plyfile mitsuba             # both are needed for the bunny
python bunny_armadillo.py               # a few minutes on an RTX 3060, downloads the meshes
```

## Details

**Credits.** The meshes are from the [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/)
(Stanford Computer Graphics Laboratory). They are free for research and not for commercial use, so they are not part of PST,
and the pictures made from them (`bunny_armadillo.png` and its thumbnail) are not under the MIT license of PST. The
rendering follows [BeautifulPointCloud](https://github.com/hasancaslan/BeautifulPointCloud) by Hasan Can Aslan (MIT
license), with [Mitsuba 3](https://www.mitsuba-renderer.org).

The bunny flow uses 10,000 points, 100 new projections per step and step size 1.

### Comparison of losses (`flow_3d.py`)

A noisy sphere flows to a torus, and a tube around a helix to one around a trefoil knot: 5,000 points, 150 steps of size 1.
Progress is the exact $\mathrm{W}_2$ between fixed subsamples of 1,000 points. The *floor* ("two samples of the target") is
that distance between two disjoint subsamples of the target.

| name | loss |
|---|---|
| average of the projections | `st.sliced_cost(X, Y, split_mean=False)`, $\mathrm{SW}_2^2$ |
| average, step 3 | the same, with steps of size d = 3 |
| largest projection | `reduce="max"`, without optimization |
| energy weights, temperature 0.01 | `reduce=st.Softmax(0.01)` |
| lifted cost, average | `ground_cost="euclidean"`: cost in $\mathbb{R}^{3}$ of each projection's plan, averaged |
| lifted cost, cheapest projection | the same with `reduce="min"`, as in SWGG |

![Distance to the target against the steps](outputs/w2_vs_iter.png)

Final $\mathrm{W}_2$ (seed 0), with L projections. Start: 0.489 (sphere to torus) and 0.463 (helix to trefoil). Floors: 0.130
and 0.105. "Steps" is the first evaluated step with $\mathrm{W}_2$ below 2x floor.

| method | L | sphere to torus, final $\mathrm{W}_2$ | steps | helix to trefoil, final $\mathrm{W}_2$ | steps |
|---|---|---|---|---|---|
| average of the projections | 10 / 100 / 1000 | 0.140 / 0.140 / 0.139 | 10 / 10 / 15 | 0.103 / 0.103 / 0.101 | 10 / 15 / 15 |
| average, step 3 | 10 / 100 / 1000 | 0.133 / 0.132 / 0.132 | 2 / 4 / 4 | 0.093 / 0.099 / 0.096 | 4 / 4 / 4 |
| largest projection | 10 / 100 / 1000 | 0.131 / 0.132 / 0.131 | 4 / 4 / 4 | 0.103 / 0.100 / 0.105 | 6 / 6 / 6 |
| energy weights, temperature 0.01 | 10 / 100 / 1000 | 0.135 / 0.134 / 0.134 | 2 / 2 / 2 | 0.104 / 0.105 / 0.104 | 6 / 6 / 6 |
| lifted cost, average | 10 / 100 / 1000 | 0.62 / 0.64 / 0.64 | never | 0.44 / 0.43 / 0.42 | never |
| lifted cost, cheapest projection | 10 / 100 / 1000 | 0.121 / 0.128 / 0.120 | 1 / 1 / 1 | 0.086 / 0.098 / 0.096 | 1 / 1 / 1 |

- **SW variants** end at 0.89 to 1.08 times the floor, and 0.74 to 1.33 times over three seeds.
- **Max is not faster than the average at comparable step sizes.** Averaging over directions divides the move by about d = 3.
  Over three seeds, the steps needed are 1 to 15 for max, 2 to 10 for the average with step 3, and 6 to 24 with step 1.
- **Energy weights** start fast. Choose a temperature of the size of the costs, here about 0.01. With the default, 1, the flow
  is almost the one of the average.
- **Lifted cost with the average** pulls each point to the average of its matches: the mean radius goes from 0.81 to 0.50 on
  the torus problem.
- **Lifted cost with the minimum** turns X into a permutation of Y in one step, so the distance says little.

## Methods and papers

- **Sliced Wasserstein (SW)** (`st.sliced_cost`): J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011. N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.
- **Max-sliced Wasserstein** (`reduce="max"` takes the largest random projection): I. Deshpande, Y.-T. Hu, R. Sun, A. Pyrros, N. Siddiqui, S. Koyejo, Z. Zhao, D. Forsyth, A. Schwing. [Max-Sliced Wasserstein Distance and Its Use for GANs](https://arxiv.org/abs/1904.05877). CVPR 2019.
- **Min-SWGG** (`ground_cost="euclidean"` with `reduce="min"`): G. Mahey, L. Chapel, G. Gasso, C. Bonet, N. Courty. [Fast Optimal Transport through Sliced Generalized Wasserstein Geodesics](https://arxiv.org/abs/2307.01770). NeurIPS 2023.
- **Energy-based sliced Wasserstein** (`reduce=st.Softmax()`): K. Nguyen, N. Ho. [Energy-Based Sliced Wasserstein Distance](https://arxiv.org/abs/2304.13586). NeurIPS 2023.
