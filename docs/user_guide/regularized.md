# Sliced-regularized optimal transport

```{index} ! Sinkhorn
```

A sliced plan (a plan built from 1D matchings of random projections) is fast to compute but is not optimal.
Sliced-regularized optimal transport (SROT) [^nguyen2026srot] starts from it and moves towards the optimal plan with Sinkhorn
iterations [^cuturi2013sinkhorn], which rescale the rows and columns in turn. Use it when you need a plan or a value closer to
optimal transport and can afford the iterations. At the same regularization, its plan had a lower transport cost and fewer
pairs than the one of Sinkhorn [in our example](../examples/matching_2d.md). Faster plans, such as Min-SWGG
[^mahey2023fast] and EST [^liu2025expected], are in {doc}`plans`.

```python
import numpy as np
import sliced_transport as st

rng = np.random.default_rng(0)
X, Y = rng.normal(size=(500, 3)), rng.normal(size=(400, 3)) + 2

eps = 0.1 * st.sqeuclidean_cost(X, Y).mean()               # regularization, on the scale of the costs
value = st.sliced_regularized_ot(X, Y, eps=eps, tol=1e-6, rng=0)       # stops when the marginals are accurate
value, plan = st.sliced_regularized_ot(X, Y, eps=eps, tol=1e-6, rng=0, return_plan=True)          # plan: (500, 400) array
value, plan = st.sparse_sliced_regularized_ot(X, Y, eps=eps, tol=1e-6, rng=0, return_plan=True)   # large n: no (n, m) array
```

- With outliers, use the median of the costs for `eps` instead of the mean, which the outliers make large.
- A smaller `eps` gives a plan closer to the optimal one, and needs more iterations: see
  [choosing `eps`](#choosing-eps-n_iter-and-tol).
- The value is on the scale of the squared distance: it is not a square root.
- Each iteration uses all pairs of points, and without `tol` all the `n_iter` iterations run. To save time, use `tol`, a
  larger `tol`, or, for large clouds, the [sparse version](#sparse-srot).

## Definition

SROT is entropic optimal transport in which the entropy is measured relative to a **sliced reference plan** instead of the
independent coupling $a b^\top$:

$$
\pi^\star_{\varepsilon} = \operatorname*{arg\,min}_{\pi \in \Pi(a, b)}
\ \langle \pi, C\rangle + \varepsilon\, \mathrm{KL}(\pi \,\|\, \pi_{\mathrm{ref}}),
\qquad
\pi_{\mathrm{ref}} = (1 - \delta)\, \pi_{\mathrm{SOT}} + \delta\, \frac{a b^\top}{M} .
$$

The total mass $M$ of the weights is 1 by default.

$\pi_{\mathrm{SOT}}$ is the [sliced plan](plans.md#sliced-plans), the average of the 1D optimal plans of $L$ random
projections. With $\pi_{\mathrm{ref}} = a b^\top$ the problem is standard entropic OT; in general it is entropic OT with the
shifted cost $C - \varepsilon \log \pi_{\mathrm{ref}}$.

## Reference plan

{func}`~sliced_transport.sliced_reference_plan` returns the dense $\pi_{\mathrm{ref}}$, shape `(n, m)`, without gradient:

```python
pi_ref = st.sliced_reference_plan(X, Y, n_projections=100, rng=0, delta=1e-8)          # weights: (X, Y, a, b)
pi_ref = st.sliced_reference_plan(X, Y, reduce="softmin", temperature=0.05, rng=0)
```

The temperature is in the unit of the 1D costs, so choose it as a share of `st.sliced_cost(X, Y)`.

- The projection weights are uniform by default (`reduce="mean"`). With `reduce="softmin"` they are
  $\mathrm{softmax}(-c_l / \tau)$ over the 1D costs $c_l$ of the projections (squared $\mathrm{W}_2$ for `cost=2.0`), so that
  cheaper directions weigh more. Any reducer of the sliced pipeline (`"max"`, `"softmax"`, a custom object) also works.
- `delta` mixes in the independent coupling and gives full support; with `delta=0` the plan stays on the support of the reference.
- Projections, samplers, `theta` and `rng` work as in {func}`~sliced_transport.sliced_cost`.

## Solver options

```python
value, plan = st.sliced_regularized_ot(X, Y, eps=eps, rng=0, n_iter=5000, tol=1e-6, return_plan=True)
```

The plan is computed by Sinkhorn scalings with the kernel $Q = \pi_{\mathrm{ref}} \odot e^{-C/\varepsilon}$:
$\alpha \leftarrow a / (Q \beta)$, $\beta \leftarrow b / (Q^\top \alpha)$,
$\pi = \mathrm{diag}(\alpha)\, Q\, \mathrm{diag}(\beta)$. `ground_cost` is `"sqeuclidean"`, a function `c(x, y)` of pairs of
points such as `st.lifted.Euclidean(p)`, or an $(n, m)$ cost matrix that you already have.
{func}`~sliced_transport.sqeuclidean_cost` gives an accurate squared Euclidean cost matrix.

- `log_domain=True` (default) iterates on $\log \alpha$, $\log \beta$ with log-sum-exp: stable for any $\varepsilon$ and exact
  on zero entries of $\pi_{\mathrm{ref}}$.
- `log_domain=False` runs the plain scalings of the reference implementation (kernel and products floored at $10^{-300}$, or at the smallest normal
  number in float32). It
  is faster and keeps only vectors for autograd, but $e^{-C/\varepsilon}$ underflows for small $\varepsilon$, and the floor
  then changes the problem.
- `tol=None` (default) runs exactly `n_iter` iterations (jit-safe). With a `tol`, iterations stop once the largest marginal
  violation is below `tol` (checked every `check_every` iterations; eager execution only).

### Convergence warning

Both functions emit one `UserWarning` per call when the iterations stop at `n_iter` without converging (`warn=False` silences
it):

- with `tol`, when the marginal error never fell below `tol`;
- with `tol=None`, on NumPy and eager torch only, when the final marginal error exceeds $10^{-6}$ times the total mass (one
  extra marginal evaluation; on CUDA it synchronizes with the host).

Nothing is checked inside JAX transformations (`jit`, `grad`, `vmap`) or `torch.compile`, and JAX in eager mode is only
checked when `tol` is given.

### Choosing `eps`, `n_iter` and `tol`

The number of iterations grows when $\varepsilon$ decreases. Iterations to reach `tol=1e-6` (probability weights, $n = 200$
Gaussian points in $d = 2$ and $d = 10$, $\varepsilon$ relative to the mean of $C$; 5 seeds each; plain entropic OT needs similar counts):

| $\varepsilon / \overline{C}$ | 1 | 0.1 | 0.03 | 0.01 | 0.003 |
|---|---|---|---|---|---|
| iterations, median | 15 | 55 | 3300 | 5200 | 11000 |
| smallest to largest | 10-50 | 20-4800 | 620-5200 | 4300-10300 | 8600-16600 |

The default `n_iter=1000` is usually enough for $\varepsilon \ge 0.1\,\overline{C}$. For smaller $\varepsilon$, use `tol=1e-6` with `n_iter`
of order $100\,\overline{C}/\varepsilon$ in eager mode, or a fixed larger `n_iter` under `jit`; `log_domain=True` is required
once $e^{-C/\varepsilon}$ underflows.

### Value

`objective="regularized"` (default) returns the SROT functional of the paper,
$\langle \pi, C\rangle + \varepsilon\, \mathrm{KL}(\pi \,\|\, \pi_{\mathrm{ref}})$; `objective="transport"` returns the
transport cost $\langle \pi, C\rangle$ of the plan. Both are upper bounded by the cost of the reference plan. For $\delta > 0$
and positive weights, the transport cost of the converged plan tends to the exact OT cost as $\varepsilon \to 0$. For
$\delta = 0$ it tends to the smallest cost of a coupling supported on the sliced plan.

## Sparse SROT

{func}`~sliced_transport.sparse_sliced_regularized_ot` takes $\delta = 0$: the reference is the sliced plan, with at most
$L(n + m)$ non-zero entries, and only those are stored. An iteration costs $O(L(n + m))$ instead of $O(nm)$, and no $(n, m)$
array is formed.

```python
value = st.sparse_sliced_regularized_ot(X, Y, eps=eps, n_projections=100, rng=0)
value, plan = st.sparse_sliced_regularized_ot(X, Y, eps=eps, rng=0, return_plan=True)
plan.i, plan.j, plan.w          # COO entries (a SlicedPlan); plan.to_dense() gives the (n, m) coupling
T = plan.barycentric(Y)         # barycentric map without the dense plan
```

The plan is the one of `sliced_regularized_ot(..., delta=0)`.

- `ground_cost` takes the same choices; a function `c(x, y)` is evaluated on the matched pairs only.
- Duplicate pairs are merged before the iterations (`coalesce=True`, eager). Inside `jax.jit` they are not, which gives the
  same result. Small `eps` does not underflow (the backend op `segment_logsumexp`).
- The plan can only use pairs matched by some projection. Its cost gap to exact OT decreases with `n_projections` and does not
  vanish as $\varepsilon \to 0$ at fixed $L$. The sparse form pays off when $L(n + m) \ll nm$.

## Gradients

Torch autograd and `jax.grad` differentiate the value in `X` and `Y` through the cost matrix and the **unrolled** Sinkhorn
iterations. The reference plan is rebuilt at every call and treated as a constant (stop-gradient). Unrolling in the log domain
stores one `(n, m)` buffer per iteration; for large problems with moderate $\varepsilon$, `log_domain=False` is much lighter.

```python
import torch

x, y = torch.randn(300, 2, requires_grad=True), torch.randn(200, 2) + 1
st.sliced_regularized_ot(x, y, eps=1.0, rng=0, n_iter=100).backward()

import jax
import jax.numpy as jnp

x, y = jnp.asarray(X), jnp.asarray(Y)
g = jax.grad(lambda x: st.sliced_regularized_ot(x, y, eps=1.0, rng=jax.random.key(0), n_iter=100))(x)
```

With `tol=None` everything is jit- and vmap-safe on JAX (`n_iter` is a static Python int, `eps` may be traced).

Example: [Matchings and transport plans](../examples/matching_2d.md). Notebook: [Sliced-regularized optimal transport
(SROT)](../tutorials/06_sliced_regularized_ot.ipynb).

## Details

### Correspondence with the reference implementation

| [reference code](https://github.com/khainb/SROT/blob/626a3c5/lib/sinkhorn_methods.py), commit 626a3c5 | here |
|---|---|
| `build_sot_plan(X, Y, a, b, L, delta, rng)` | `sliced_reference_plan(X, Y, a, b, theta=..., delta=...)` |
| `build_sot_plan_softmax(..., temperature)` | `sliced_reference_plan(..., reduce="softmin", temperature=...)` |
| `sinkhorn_sot(a, b, C, pi_sot, eps, ...)` | the plan of `sliced_regularized_ot(..., log_domain=False, return_plan=True)` |
| `sr_ot_functional(...)` | `sliced_regularized_ot(..., objective="transport")` |
| `kl_divergence` | included in `objective="regularized"` |

The reference draws `theta = rng.standard_normal((L, d))` and normalizes the rows; passing that array as `theta` reproduces
its reference plans exactly.

## References

[^nguyen2026srot]: K. Nguyen. [Sliced-Regularized Optimal Transport](https://arxiv.org/abs/2604.23944). arXiv:2604.23944, 2026.

[^cuturi2013sinkhorn]: M. Cuturi. [Sinkhorn Distances: Lightspeed Computation of Optimal Transport](https://arxiv.org/abs/1306.0895). NeurIPS 2013.

[^mahey2023fast]: G. Mahey, L. Chapel, G. Gasso, C. Bonet, N. Courty. [Fast Optimal Transport through Sliced Generalized Wasserstein Geodesics](https://arxiv.org/abs/2307.01770). NeurIPS 2023.

[^liu2025expected]: X. Liu, R. Díaz Martín, Y. Bai, A. Shahbazi, M. Thorpe, A. Aldroubi, S. Kolouri. [Expected Sliced Transport Plans](https://arxiv.org/abs/2410.12176). ICLR 2025.
