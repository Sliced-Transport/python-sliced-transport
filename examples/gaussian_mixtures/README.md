# Transport between Gaussian mixtures

To move one Gaussian mixture onto another, couple their components, not the points. `st.gmm` projects each Gaussian to one
number and sorts the components.

![Coupling of the components, map between the mixtures, and cost of the cheapest projection](outputs/mixture_transport.png)

Top left: the coupling. Top right: the map moves the source (blue) towards the target (mapped points in green). Bottom: cost of
the cheapest projection against the number of projections.

## The key code

```python
import numpy as np
import sliced_transport as st

w = np.array([0.5, 0.5])                                         # two components of equal weight
small, large = 0.1 * np.eye(2), 0.3 * np.eye(2)                  # covariances
P = st.GaussianMixture(w, np.array([[0.0, 0.0], [2.0, 0.0]]), np.stack([small, small]))
Q = st.GaussianMixture(w, np.array([[0.0, 3.0], [2.0, 4.0]]), np.stack([large, small]))

cost, plan = st.gmm.lifted_sliced_mixture_transport(P, Q, n_projections=300, rng=0)          # the cheapest projection
T = st.gmm.mixture_map(P, Q, plan)                                                           # a map for any point
print(cost, T(np.array([[0.0, 0.0], [2.0, 0.0]])))
```

## What we see

The components can be projected in four ways: `projection="mix"`, `"smix"`, `"b"` or `"b1d"`.

- The cheapest of L projections costs 1.14 to 1.19 times the exact mixture cost for L = 1, and 1.03 times for L = 1000. The
  four are similar.
- Optimizing one projection goes from 1.067 to 1.028 here, and from 1.07 to 1.04 on average over 8 seeds.
- The exact $\mathrm{W}_2$ distance to the target points falls from 2.76 to 0.34 after mapping (0.31 on average over 8 seeds).
  Two halves of the target are at 0.13, so the map is not perfect.

## Run it

```bash
pip install pot scikit-learn matplotlib
cd examples/gaussian_mixtures
python mixtures.py            # about 8 s
```

## Details

Mixtures of 12 components, fitted to 3,000 points each. The exact cost is the mixture Wasserstein distance with the
Bures-Wasserstein cost, solved with POT.

### The same map on colors

![Color transfer with mixtures of 10 components](outputs/mixture_colors.png)

Mixtures fitted to 5,000 pixels of each photograph map 271,360 pixels in 0.22 s after the fit. The $\mathrm{SW}_2$ distance
between the palettes falls from 0.106 to 0.018, and to between 0.02 and 0.03 with other seeds. See also
[color transfer](../color_transfer/README.md).

## Methods and papers

- **Lifted Sliced Mixture Transport (LSMT)** (`st.gmm.lifted_sliced_mixture_transport`): M.-P. Truong, K. Nguyen. Lifted Sliced Optimal Transport for Mixtures of Gaussians. In preparation.
- **Sliced distance between Gaussian mixtures, and the projections** `"mix"` and `"smix"`: K. Nguyen, P. Mueller. [Summarizing Nonparametric
  Bayesian Mixture Posteriors - Sliced Optimal Transport Metrics for Gaussian Mixtures](https://arxiv.org/abs/2411.14674).
  Journal of Computational and Graphical Statistics 35(4), 2026.
- **Busemann projections of the components** (`projection="b"`, `"b1d"`): C. Bonet, E. Cazelles, L. Drumetz, N. Courty. [Busemann Functions in the Wasserstein Space: Existence, Closed-Forms, and Applications to Slicing](https://arxiv.org/abs/2510.04579). AISTATS 2026.
- **Mixture Wasserstein distance, for comparison**: J. Delon, A. Desolneux. [A Wasserstein-Type Distance in the Space of
  Gaussian Mixture Models](https://arxiv.org/abs/1907.05254). SIAM Journal on Imaging Sciences 13(2), 2020.

## Photo credits

The photos are those of the [color transfer example](../color_transfer/README.md): [Stanton Mountain reflected in Lake McDonald](https://commons.wikimedia.org/wiki/File:Stanton_Mountain_reflected_in_Lake_McDonald.jpg) (Glacier National Park, U.S. National Park Service, public domain) and
[Sunset sky water](https://commons.wikimedia.org/wiki/File:Sunset_sky_water.jpg) (author unknown, [CC0](https://creativecommons.org/publicdomain/zero/1.0/)).
