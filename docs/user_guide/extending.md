# Write your own piece

```{index} ! custom cost, ! custom projection
```

Every piece of a sliced distance is a small object with one to four methods. Any object with the same methods can replace it in
`st.Sliced`, `st.Lifted` and {func}`~sliced_transport.sliced_cost`. The simplest case is a ground cost, only a function
`c(x, y)`. The [code map](../code_map.md) gives the files of the existing pieces.

## Where a new method fits

Use the first row that fits:

| the method changes | extension point | example |
|---|---|---|
| the value of a 1D problem | a cost: convex `h`, or a gap functional `reduce_gaps(nx, parts)` | `Orlicz` (sliced Orlicz-Wasserstein) [^tran2026sliced] |
| the space of the points | a projection (sliced version) and a ground cost (lifted version) | hyperbolic, SPD [^bonet2025hadamard], Gaussian mixtures [^nguyen2026summarizing] |
| how projection parameters are drawn, or projections combined | sampler, reducer | QMC samplers [^nguyen2024quasimonte], `Softmax` [^nguyen2023energy], `SmallestK` |
| which projections are used (an outer optimization) | a constraint set `project(A)` for `optimize_slices` | Max-SW [^deshpande2019max], o-OSW, OSW [^nguyen2026optimal] |
| what is done with the sliced plan | a function of `SlicedPlan` (COO entries) | sparse SROT [^nguyen2026srot] |

A method that fits one of the first three rows needs no new function: passed to `sliced_cost`, it inherits batching,
chunking, plans, gradients and all three backends. Methods that need a framework's own machinery (training a network) live in a
submodule imported on first use (`sliced_transport.nonlinear`, torch) and reuse `sliced_cost_from_projections` for the 1D
solves.

## The methods of each piece

| argument | protocol | methods |
|---|---|---|
| `sampler=` | {class}`~sliced_transport.Sampler` | `param_shape(d)`, `sample(L, d, *, rng, like)` |
| `projection=` | {class}`~sliced_transport.Projection` | `topology`, `param_shape(d)`, `default_sampler()`, `__call__(X, theta)` |
| `solver=` | {class}`~sliced_transport.Solver` | `topology`, `solve(u, v, a, b, *, return_plan)` |
| `reduce=` | {class}`~sliced_transport.Reducer` | `__call__(costs)`, `weights(costs)` |
| `ground_cost=` | {class}`~sliced_transport.LiftedCost` | `__call__(x, y)` |

The protocols are collected in {mod}`sliced_transport.protocols` and are
`runtime_checkable`, so `isinstance(obj, st.Reducer)` checks that the methods
exist.

## Backend-generic code

Write the methods with the op set of {func}`sliced_transport.backends.get_backend` and Python operators (`+`, `*`, `**`,
`abs`, `x.reshape`). The same code then runs on NumPy, PyTorch (CPU / GPU, autograd) and JAX (`jit`, `vmap`, `grad`).
Reductions, sorts and `concat` act on the **last axis**; leading axes are batch axes. Common ops are `sum`, `mean`, `sort`
(values and indices), `argsort`, `take`, `cumsum`, `concat`, `where`, `exp`, `log`, `softmax`, `matrix_transpose`, `matmul`
(use it instead of `@`, which JAX computes with a lower precision on GPUs), `cos`, `sin`, `amax`, `maximum`, `full(shape, value, like)`,
`astype`, `dtype`, `stop_gradient` and `rng_normal`; see {mod}`sliced_transport.backends`. The operations listed there are
stable. Others that you find in the code can change.

The examples below are executed by the test suite on every backend.

**Test your piece.** Shapes are checked, but not the values:

- use a number of points that differs from the number of projections, so that a swapped axis raises an error;
- pass the same `theta` with NumPy, PyTorch and JAX arrays, and compare the results;
- check the gradients with `torch.autograd.gradcheck`;
- for a reducer, check that `sum(weights(costs) * costs)` equals the value.

## A reducer

A reducer maps per-projection costs `(..., L)` to a value `(...,)` and exposes the projection weights, nonnegative and
summing to one, with `value = sum(weights * costs)`. The weights also average the per-projection plans of
{func}`~sliced_transport.sliced_plan`. Here, the mean of the $k$ largest projection costs, between `Mean` ($k = L$) and `Max`
($k = 1$):

```python
import numpy as np

import sliced_transport as st
from sliced_transport.backends import get_backend


class TopK:
    """Mean of the k largest projection costs (ties broken by index)."""

    def __init__(self, k):
        self.k = int(k)

    def weights(self, costs):
        nx = get_backend(costs)
        c = nx.stop_gradient(costs)              # the selection carries no gradient
        _, order = nx.sort(c)                    # ascending, stable
        rank = nx.argsort(order)                 # rank of each projection
        L = costs.shape[-1]
        k = min(self.k, L)
        return nx.astype(rank >= L - k, nx.dtype(c)) / k

    def __call__(self, costs):
        nx = get_backend(costs)
        return nx.sum(self.weights(costs) * costs)   # gradient flows to the k projections
```


## A 1D cost

A cost is a convex function `h` of the differences, with `h(0) = 0`, written with the operators of Python:

```python
import numpy as np

import sliced_transport as st


def tolerant(z):
    """Moves shorter than 0.1 are free."""
    return (abs(z) - 0.1) * (abs(z) > 0.1)


rng = np.random.default_rng(0)
A, B = rng.normal(size=(50, 3)), rng.normal(size=(40, 3))
st.Sliced(st.Linear(), st.Mean(), cost=tolerant)(A, B, rng=0)
```


Convexity is checked on the CPU, and on a GPU after `st.check_values(True)`, but not inside `jax.jit`.

## A projection and its sampler

A projection maps points `X` `(..., n, d)` and parameters `theta` `(L, *param_shape(d))` to coordinates `(..., L, n)` on a
line or a circle (`topology`), one point at a time, with exactly one row per row of `theta`. Coordinates on a circle are
fractions of a turn, in [0, 1). Its `default_sampler()` draws `theta` when none is given; a sampler given with `sampler=` must
return parameters of the same shape `param_shape(d)`. Here, the linear projections of the longer vectors $(x, x^2)$, as in
augmented sliced Wasserstein [^chen2022augmented]: $x \mapsto \langle \theta, (x, x^2) \rangle$ with $\theta$ on
$\mathbb{S}^{2d-1}$.

```python
class QuadraticFeatures:
    """x -> <theta, (x, x**2)> on the line, theta of shape (L, 2 d)."""

    topology = "line"

    def param_shape(self, d):
        return (2 * d,)

    def default_sampler(self):
        return FeatureSphere()

    def __call__(self, X, theta):
        nx = get_backend(X, theta)
        F = nx.concat([X, X * X])                # (..., n, 2 d): concat on the last axis
        return nx.matmul(theta, nx.matrix_transpose(F))    # (..., L, n)


class FeatureSphere:
    """Uniform unit vectors of S^{2d-1}, the projection parameters of QuadraticFeatures."""

    iid = True                                   # independent draws: allows n_projections="auto"

    def param_shape(self, d):
        return (2 * d,)

    def sample(self, n_projections, d, *, rng=None, like):
        return st.SphereIID().sample(n_projections, 2 * d, rng=rng, like=like)
```


To draw other parameters, use `nx.rng_normal`, which gives normal numbers. A normal vector divided by its norm is uniform on
the sphere, and in dimension 2 it is a uniform angle, given by its cosine and sine. Draw all numbers with one call and split
them: with an integer `rng` or a JAX key, a second call returns the same numbers. Leave out `iid` when the draws depend on
each other, as with quasi-Monte Carlo sequences. Fixed arrays of your own, such as the weights of a network, keep the
precision of NumPy: use `nx.astype(nx.asarray(A, like=X), nx.dtype(X))`.

## A lifted cost

A lifted cost maps pairs of points, `(..., K, d)` x `(..., K, d)`, to `(..., K)`, on the pairs of each projection's 1D plan:

```python
def manhattan(x, y):
    """L1 ground cost between paired points."""
    return get_backend(x, y).sum(abs(x - y))
```


The functions that return a distance take the root `1/p` of the total cost, so a ground cost is a distance to the power
`p`. For a plain distance such as `manhattan`, give `p=1`: `st.Lifted(st.Linear(), st.Min(), manhattan, p=1)`.
`st.sliced_cost` takes no root.

## Putting them together

The pieces above, in one call:

```python
rng = np.random.default_rng(0)
X, Y = rng.normal(size=(200, 3)), rng.normal(size=(150, 3)) + 1.0

value = st.sliced_cost(X, Y, projection=QuadraticFeatures(), reduce=TopK(10), ground_cost=manhattan,
                       n_projections=64, rng=0)
assert isinstance(QuadraticFeatures(), st.Projection) and isinstance(FeatureSphere(), st.Sampler)
assert isinstance(TopK(10), st.Reducer) and isinstance(manhattan, st.LiftedCost)
```


The same objects work with torch tensors (on GPU, with autograd) and jax arrays (under `jax.jit` with an explicit key or
`theta`), with batched inputs and with `chunk_size`.

## A 1D solver

`solve(u, v, a, b, *, return_plan)` solves the $L$ problems at once, from coordinates `u` `(..., n)`, `v` `(..., m)` and
weights or `None`. It returns an object with `cost` `(...,)` and, with `return_plan=True`, a `plan` with COO fields `i`, `j`,
`w` (as {class}`~sliced_transport.Solve1DResult` and {class}`~sliced_transport.Plan1D`), needed by lifted costs and sliced
plans. {class}`~sliced_transport.LineSolver` and {class}`~sliced_transport.CircleSolver` accept any convex cost, which covers
most needs. A solver or an estimator that reads the values of the arrays sets `needs_values = True`, so that `chunk_size` works in
JAX. Here, a solver that compares only the means, for uniform weights:

```python
class MeanSolver:
    """The squared difference of the means, on the line and without a plan."""

    topology = "line"

    def solve(self, u, v, a=None, b=None, *, return_plan=False):
        if a is not None or b is not None or return_plan:
            raise ValueError("MeanSolver takes uniform weights and has no plan")
        nx = get_backend(u, v)
        return st.Solve1DResult((nx.mean(u) - nx.mean(v)) ** 2)


value = st.sliced_cost(X, Y, solver=MeanSolver(), n_projections=64, rng=0)
```


## A quantile estimator

`quantile=` takes an object with `distribution(u, a)`. It turns coordinates `u` `(..., n)` and weights `a` `(..., n)` or
`None` into new points `(..., K)` and weights `(..., K)` or `None`, between which the 1D problem is solved. Here, the points
are moved to a bounded interval:

```python
class Clipped:
    """The empirical quantile function, limited to [low, high]."""

    def __init__(self, low, high):
        self.low, self.high = low, high

    def distribution(self, u, a=None):
        nx = get_backend(u)
        u = nx.where(u < self.low, 0 * u + self.low, u)
        return nx.where(u > self.high, 0 * u + self.high, u), a


value = st.sliced_wasserstein(X, Y, quantile=Clipped(-3, 3), rng=0)
```


Keep the total mass. If the new points are the old ones in the same order, as here, add `keeps_points = True`: plans then
use the exact matching. The built-in estimators are in {mod}`sliced_transport.quantile_estimators`. An estimator for
[streams](streaming.md) has another method, `start`, which returns a summary to update.

## A functional of the 1D coupling

On the line the monotone coupling is optimal for every convex cost [^peyre2019computational], so the value of a 1D problem can
be any functional of it. An object with `reduce_gaps(nx, parts)` is accepted as `cost`
({class}`~sliced_transport.protocols.GapFunctional`). `parts` lists `(mass, gap)` pairs: `gap` `(..., k)` are the differences
of the matched quantiles and `mass` their masses (`None` for uniform masses `1 / k`). {class}`~sliced_transport.Orlicz` is
built this way. Here, the $\infty$-Wasserstein distance, the largest displacement:

```python
class Sup:
    """W_infinity on the line: the largest gap of the monotone coupling."""

    def reduce_gaps(self, nx, parts):
        out = None
        for mass, gap in parts:
            gap = abs(gap) if mass is None else nx.where(mass > 0, abs(gap), 0 * gap)
            top = nx.amax(gap)
            out = top if out is None else nx.maximum(out, top)
        return out


w_inf = st.solve_line(X[:, 0], Y[:, 0], cost=Sup()).cost
sliced_w_inf = st.sliced_cost(X, Y, cost=Sup(), reduce="max", n_projections=50, rng=0)
```


## A constraint set for optimized slicing

{func}`~sliced_transport.optimize_slices` maximizes the sum of the 1D costs over a matrix `A` `(L, d)` in a constraint set,
given by its Euclidean projection `project(A)` on NumPy arrays ({class}`~sliced_transport.protocols.SliceConstraint`). Here,
directions restricted to the first two coordinates:

```python
class FirstTwoCoordinates:
    def project(self, A):
        A = A.copy()
        A[:, 2:] = 0.0
        return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-300)


best = st.optimize_slices(X, Y, constraint=FirstTwoCoordinates(), n_projections=1, init="random", rng=0)
```

## Optional methods and attributes

A piece works without them. Don't use these names for something else:

| piece | name | use |
|---|---|---|
| projection, ground cost | `check_points(nx, X, name)` | raise an error for invalid points |
| projection | `as_points(X, Y)` | return `(projection, X, Y)` with images or matrices as points |
| projection | `unconstrained(nx, theta, d)`, `normalize(nx, raw, d)` | free numbers `(L, k)` for `theta`, and back: search with {func}`~sliced_transport.optimize_lifted_slice` |
| sampler | `iid = True`, or `block_size(d)` | independent draws, or independent blocks: `n_projections="auto"` |
| sampler | `uniform = True` | uniform directions: the [exact mean term](accuracy.md#the-exact-mean-term), and searches of directions |
| solver | `cost` | its exponent or function, compared with the `p` or `cost` of the call |
| ground cost | `p` | the order of the cost, compared with the `p` of the call |
| ground cost | `indexed(nx, X, Y, i, j)`, `flattened(nx, X, Y)` | compute the costs of many pairs faster |
| solver | `mass_price(plan, a, b)`, `objective` | the price of changed masses in lifted costs, and which value is returned |
| solver, estimator | `needs_values = True` | it reads the values of the arrays |
| estimator | `keeps_points = True` | the atoms are the points, in the same order |

New optional names will be listed here and in the changelog.


## References

[^tran2026sliced]: B. T. Tran, K. Nguyen. [Sliced Orlicz-Wasserstein](https://arxiv.org/abs/2609.32847). arXiv:2609.32847, 2026.

[^bonet2025hadamard]: C. Bonet, L. Drumetz, N. Courty. [Sliced-Wasserstein Distances and Flows on Cartan-Hadamard Manifolds](https://arxiv.org/abs/2403.06560). Journal of Machine Learning Research 26(32), 2025.

[^nguyen2026summarizing]: K. Nguyen, P. Mueller. [Summarizing Nonparametric Bayesian Mixture Posteriors - Sliced Optimal Transport Metrics for Gaussian Mixtures](https://arxiv.org/abs/2411.14674). Journal of Computational and Graphical Statistics 35(4), 2026.

[^nguyen2024quasimonte]: K. Nguyen, N. Bariletto, N. Ho. [Quasi-Monte Carlo for 3D Sliced Wasserstein](https://arxiv.org/abs/2309.11713). ICLR 2024.

[^nguyen2023energy]: K. Nguyen, N. Ho. [Energy-Based Sliced Wasserstein Distance](https://arxiv.org/abs/2304.13586). NeurIPS 2023.

[^deshpande2019max]: I. Deshpande, Y.-T. Hu, R. Sun, A. Pyrros, N. Siddiqui, S. Koyejo, Z. Zhao, D. Forsyth, A. Schwing. [Max-Sliced Wasserstein Distance and Its Use for GANs](https://arxiv.org/abs/1904.05877). CVPR 2019.

[^nguyen2026optimal]: K. Nguyen. [Optimal Sliced Wasserstein via Slicing Measures](https://arxiv.org/abs/2612.38371). arXiv:2612.38371, 2026.

[^nguyen2026srot]: K. Nguyen. [Sliced-Regularized Optimal Transport](https://arxiv.org/abs/2604.23944). arXiv:2604.23944, 2026.

[^chen2022augmented]: X. Chen, Y. Yang, Y. Li. [Augmented Sliced Wasserstein Distances](https://arxiv.org/abs/2006.08812). ICLR 2022.

[^peyre2019computational]: G. Peyré, M. Cuturi. [Computational Optimal Transport](https://arxiv.org/abs/1803.00567). Foundations and Trends in Machine Learning 11(5-6), 2019.
