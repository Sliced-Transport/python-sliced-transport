# Sliced Orlicz-Wasserstein

This distance [^tran2026sliced] changes how much the large displacements count. Use it to react more to the tails and the outliers than
SW [^rabin2011wasserstein] [^bonneel2015sliced] does, or less.

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(500, 3)), rng.normal(size=(400, 3)) + 2

st.sliced_orlicz_wasserstein(X, Y, rng=0)                                # exponential: reacts to the tails
st.sliced_orlicz_wasserstein(X, Y, phi=st.costs.HuberN(1.0), rng=0)      # Huber: fewer effects of outliers
```

The other arguments are those of {func}`~sliced_transport.sliced_wasserstein`.

## Which function?

| Function | $\phi(t)$ | Effect |
|---|---|---|
| `st.costs.PowerN(p)` | $t^p$ | $\mathrm{W}_\phi = \mathrm{W}_p$ |
| `st.costs.ExpN(p)` | $e^{t^p} - 1$ | $p = 2$ sub-Gaussian (default), $p = 1$ sub-exponential |
| `st.costs.HuberN(delta)` | $h_\delta(t) / h_\delta(1)$ | quadratic up to $\delta$, linear beyond |
| any callable | `lambda t: (t**2 + t**4) / 2` | written as a convex cost `h` |

Use Huber when moderate outliers should count less, and the exponential function when they are what you look for.
Points that are extremely far away still dominate with Huber. To ignore them, use
[`TrimmedQuantile`](line.md#other-quantile-estimators).

The Huber function is

$$
\phi_\delta(t) = \frac{h_\delta(t)}{h_\delta(1)}, \qquad
h_\delta(t) = \begin{cases} t^2 / 2 & t \le \delta \\ \delta\,(t - \delta / 2) & t > \delta. \end{cases}
$$

The distance goes from $\mathrm{W}_1$ on each projection ($\delta \to 0$) to $\mathrm{W}_2$ (large $\delta$). The threshold applies to
the displacement divided by the distance itself, so $\delta$ has no unit: `delta=1` is a good start for any data.

## Definition

The Orlicz-Wasserstein distance [^sturm2011generalized] replaces the power $|x - y|^p$ of the
Wasserstein distance by a function $\phi$ (convex, increasing,
$\phi(0) = 0$) and takes the Luxemburg norm of the optimal displacement:

$$
\mathrm{W}_\phi(\mu, \nu) = \inf\Big\{\lambda > 0 :
\inf_{\pi \in \Pi(\mu, \nu)} \int \phi\big(|x - y| / \lambda\big)\, d\pi(x, y) \le 1\Big\}.
$$

$\phi(t) = t^p$ gives $\mathrm{W}_p$. $\phi(t) = e^{t^2} - 1$ weighs large
displacements exponentially, so the distance reacts to the tails of the two
measures.

In one dimension the monotone coupling is optimal for every $\lambda$, so
$\mathrm{W}_\phi$ is the root of a decreasing function of $\lambda$ built from one
sort. The sliced Orlicz-Wasserstein distance [^tran2026sliced] of order $p$ averages the
one-dimensional norms over the projections:

$$
\mathrm{SOW}_{\phi, p}(\mu, \nu) = \Big(\mathbb{E}_\theta\,
\mathrm{W}_\phi(P_\theta\sharp \mu, P_\theta\sharp \nu)^p\Big)^{1/p}.
$$

## The one-dimensional norm

{class}`~sliced_transport.Orlicz` is passed as `cost` to the line solver and
to every sliced function. The value of each 1D problem is then $\mathrm{W}_\phi$
instead of a transport cost:

```python
w = st.solve_line(X[:, 0], Y[:, 0], cost=st.Orlicz()).cost                    # one norm, or (...,) with batches
res = st.sliced_cost_details(X, Y, cost=st.Orlicz(), reduce="max", rng=0)     # per-projection norms in res.costs
```

Samplers (including the QMC ones), reducers, batches of point clouds and
`chunk_size` work unchanged. The circle solver takes convex costs only: on the
circle the optimal cut depends on the cost.

`phi` can also be your own callable. It is applied to nonnegative arrays of the input's library.
$\phi^{-1}(1)$, which brackets the root, is found numerically by evaluating
the callable on NumPy floats; pass `inverse_at_one=` when the callable only
accepts torch or jax arrays.

## Gradients

The cost is differentiable in the points and the weights on every backend. The value is 0 with zero gradient when the two
projected measures are equal.

## Details

### Effect of outliers

As an example, take two Gaussian samples of 1,000 points in 5 dimensions whose means differ by 0.5 in every coordinate,
and move 10 points of the one with the larger mean by 20 along the first axis. The distance grows by the following factor (average of 20
seeds):

| Distance | Factor |
|---|---|
| Orlicz, `HuberN(1)` | 1.12 |
| $\mathrm{SW}_1$ | 1.14 |
| Orlicz, `HuberN(2)` | 1.25 |
| $\mathrm{SW}_2$ | 1.73 |
| Orlicz, `ExpN(2)` | 5.41 |

The factors depend on the distance before the change: they are larger when the two samples have the same law.

### Algorithm

With the entries (mass $w_k$, gap $r_k$) of the monotone coupling and
$H(\lambda) = \sum_k w_k\, \phi(r_k / \lambda)$:

1. bracket: $H(\lambda) \ge \phi(\bar r / \lambda)$ by Jensen and
   $H(\lambda) \le \phi(r_{\max} / \lambda)$, so the root lies in
   $[\bar r, r_{\max}] / \phi^{-1}(1)$;
2. `n_iter` bisection steps (60 by default), all projections at once; the count is
   static, so the solver is jit-safe;
3. one Newton step, $\lambda_0 - (H(\lambda_0) - 1) / H'(\lambda_0)$.

$\phi$ may overflow at the lower end of the bracket for heavy-tailed data;
this only tells the bisection that $H > 1$ there.

### How the gradient is computed

The bisection runs on detached values. In the Newton step $H$ is
differentiable in the points and the weights and $H'(\lambda_0)$ is a
constant, so every backend differentiates it without a custom rule. $H'$ uses `phi.derivative` when the N-function
has one (the built-in ones do) and a central difference otherwise.

### Other functionals of the 1D coupling

`Orlicz` is an instance of a general extension point: any object with
`reduce_gaps(nx, parts)` can be passed as `cost`
({class}`~sliced_transport.protocols.GapFunctional`); see
{doc}`extending`.

Example: [Two-sample tests with the Huber function](../examples/orlicz_tails.md), where the samples contain a few points far away.

## References

[^tran2026sliced]: B. T. Tran, K. Nguyen. [Sliced Orlicz-Wasserstein](https://arxiv.org/abs/2609.32847). arXiv:2609.32847, 2026.

[^rabin2011wasserstein]: J. Rabin, G. Peyré, J. Delon, M. Bernot. [Wasserstein Barycenter and Its Application to Texture Mixing](https://doi.org/10.1007/978-3-642-24785-9_37). SSVM 2011.

[^bonneel2015sliced]: N. Bonneel, J. Rabin, G. Peyré, H. Pfister. [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3). Journal of Mathematical Imaging and Vision 51(1), 2015.

[^sturm2011generalized]: K.-T. Sturm. [Generalized Orlicz Spaces and Wasserstein Distances for Convex-Concave Scale Functions](https://arxiv.org/abs/1104.4223). Bulletin des Sciences Mathématiques, 135(6-7), 795-802, 2011.
