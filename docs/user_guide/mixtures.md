(gaussian-mixtures)=
# Sliced OT of Gaussian mixtures

Put the weights, means and covariances in a {class}`~sliced_transport.GaussianMixture` and use `st.gmm`. Each component is
one point of the transport problem:

```python
import numpy as np
import sliced_transport as st

weights, eye = np.array([0.3, 0.7]), np.eye(2)
means = np.array([[0.0, 0.0], [3.0, 0.0]])
g = st.GaussianMixture(weights, means, np.stack([eye, 2 * eye]))       # (K,), (K, d), (K, d, d)
h = st.GaussianMixture(weights, means + 1, np.stack([eye, eye]))

st.gmm.sliced_mixture_wasserstein(g, h, projection="b1d", rng=0)    # sliced distance between components
value, plan = st.gmm.lifted_sliced_mixture_transport(g, h, projection="b1d", reduce="min", rng=0)
T = st.gmm.mixture_map(g, h, plan)                            # conditional-mean map, T(x) for x (N, d)
res = st.gmm.optimize_mixture_slice(g, h, projection="b1d", rng=0)  # improve the best projection
```

These compare the mixtures component by component. For SW between their densities, use
[`cdf_sliced_wasserstein`](streaming_cdf.md).

`projection` projects the components: `"b1d"`, `"b"` [^bonet2026busemann], `"smix"` or `"mix"` [^nguyen2026summarizing]. The
lifted transport and the optimizer are those of Lifted Sliced Mixture Transport (LSMT) [^truong2026lifted]
([code of the paper](https://github.com/tmp0810/LSOT_GMM)), with the conditional-mean map of [^delon2020wasserstein]. `value` is an upper bound of the squared mixture-Wasserstein
distance [^delon2020wasserstein]; POT [^flamary2021pot] gives the exact one with
`ot.emd2(g.weights, h.weights, st.gmm.bures_wasserstein_matrix(...))`. Components with the same projection are matched by
index.

Example: [Gaussian mixtures](../examples/gaussian_mixtures.md).

## References

[^bonet2026busemann]: C. Bonet, E. Cazelles, L. Drumetz, N. Courty. [Busemann Functions in the Wasserstein Space: Existence, Closed-Forms, and Applications to Slicing](https://arxiv.org/abs/2510.04579). AISTATS 2026.

[^truong2026lifted]: M.-P. Truong, K. Nguyen. Lifted Sliced Optimal Transport for Mixtures of Gaussians. In preparation.

[^nguyen2026summarizing]: K. Nguyen, P. Mueller. [Summarizing Nonparametric Bayesian Mixture Posteriors - Sliced Optimal Transport Metrics for Gaussian Mixtures](https://arxiv.org/abs/2411.14674). Journal of Computational and Graphical Statistics 35(4), 2026.

[^delon2020wasserstein]: J. Delon, A. Desolneux. [A Wasserstein-Type Distance in the Space of Gaussian Mixture Models](https://arxiv.org/abs/1907.05254). SIAM Journal on Imaging Sciences 13(2), 2020.

[^flamary2021pot]: R. Flamary et al. [POT: Python Optimal Transport](https://www.jmlr.org/papers/v22/20-451.html). Journal of Machine Learning Research 22(78), 2021.
