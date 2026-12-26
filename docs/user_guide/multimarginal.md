# Sliced multi-marginal OT

Multi-marginal optimal transport compares several measures at once and returns one number: how far apart they are together. The
sliced version averages the one-dimensional problems over projections [^cohen2021sliced].

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
A = rng.normal(size=(300, 2))
B = rng.normal(size=(400, 2)) + [3, 0]
C = rng.normal(size=(200, 2)) + [0, 3]

st.sliced_multimarginal_wasserstein([A, B, C], rng=0)                          # one number for the three clouds
st.sliced_multimarginal_wasserstein([A, B, C], weights=[2, 1, 1], rng=0)       # A counts twice
```

## Definition

A plan matches one point of every measure. With weights $\lambda_k$ of the $K$ measures, which sum to 1, the cost of a
match is the weighted spread of its points around their mean:

$$
c(x_1, \dots, x_K) = \sum_{k=1}^K \lambda_k \Big\| x_k - \sum_{j=1}^K \lambda_j x_j \Big\|^2.
$$

In one dimension, an optimal plan matches the points of all the measures at the same quantile level. The sliced distance
averages this cost over the projections:

$$
\mathrm{SMW}_2^2(\mu_1, \dots, \mu_K) = \int \int_0^1 \sum_{k=1}^K \lambda_k
\Big( F_{\theta,k}^{-1}(t) - \sum_{j=1}^K \lambda_j F_{\theta,j}^{-1}(t) \Big)^2 dt\, d\sigma(\theta),
$$

where $F_{\theta,k}^{-1}$ is the quantile function of the projection of $\mu_k$. {func}`~sliced_transport.sliced_multimarginal_wasserstein`
returns the square root.

## Link to the distances between pairs

The value is also a weighted sum over the pairs, $\mathrm{SMW}_2^2 = \frac12 \sum_{j,k} \lambda_j \lambda_k
\mathrm{SW}_2^2(\mu_j, \mu_k)$:

```python
share = np.full(3, 1 / 3)
D = st.pairwise_sliced_wasserstein([A, B, C], rng=0)
np.sqrt(share @ D**2 @ share / 2)                                              # the same number
```

The function sorts every projected measure once, and does not solve a problem for each pair. For two measures with equal weights
it returns $\mathrm{SW}_2 / 2$. Use `pairwise_sliced_wasserstein` ({doc}`kernels`) if you want to know which measures are far apart.

## Bring several measures together

With PyTorch and JAX, the value has a gradient for the points and their weights, so it works as a term of a loss that keeps
several distributions close to each other:

```python
import torch

clouds = [torch.tensor(X[:200], requires_grad=True) for X in (A, B, C)]
generator = torch.Generator().manual_seed(0)
loss = st.sliced_multimarginal_wasserstein(clouds, rng=generator) ** 2
loss.backward()                                                                # one gradient per cloud
```

If one cloud moves and the others stay, it moves toward their sliced Wasserstein barycenter ({doc}`barycenters`).

## Options

- The clouds may have different sizes. For weights of the points, pass a list: `a=[a1, a2, a3]`, with `None` for equal weights. They are
  divided by their sum.
- `n_projections`, `theta`, `sampler`, `projection`, `quantile` and `chunk_size` work as for
  {func}`~sliced_transport.pairwise_sliced_wasserstein`.
- The exponent is 2, because the cost above is quadratic.

Notebook: [Many measures at once](../tutorials/09_many_distributions.ipynb).

## Reference

[^cohen2021sliced]: S. Cohen, A. Terenin, Y. Pitcan, B. Amos, M. P. Deisenroth, K. S. Sesh Kumar. [Sliced Multi-Marginal Optimal Transport](https://arxiv.org/abs/2102.07115). NeurIPS Workshop on Optimal Transport and Machine Learning, 2021.
