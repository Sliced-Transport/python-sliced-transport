# 1D optimal transport on the circle

```{index} ! circular data, ! angles
```

{func}`~sliced_transport.solve_circle` solves optimal transport between angles, times of day or any periodic data. The
coordinates are fractions of a turn, in $[0, 1)$:

```python
import numpy as np
import sliced_transport as st

u, v = np.array([23.5, 1.0]) / 24, np.array([0.5, 2.0]) / 24      # hours of the day
res = st.solve_circle(u, v, cost=1.0, return_plan=True)
24 * res.cost            # 1.0: each point moves by one hour, across midnight
res.plan.to_dense()      # [[0.5, 0. ], [0. , 0.5]]
```

For angles in radians, divide by $2\pi$. An application is in the example
[times of day on the circle](../examples/circular_times.md).

## Conventions

The circle is $[0, 1)$ with period 1, and inputs are reduced modulo 1. Divide degrees by 360, radians by $2\pi$ and hours of
the day by 24: the cost for `cost=1` is then a fraction of a turn, for example times 24 h. The ground cost is
$c(x, y) = h(d(x, y))$ with the geodesic (shortest) distance

$$
d(x, y) = \min(|x - y|,\ 1 - |x - y|).
$$

$h$ must be **convex and even** (checked on the CPU, and on a GPU [on request](backends.md#check-the-values-on-a-gpu)). For
$h(z) = |z|^p$ the cost is $\mathrm{W}_p^p$ on the circle.

```python
res = st.solve_circle(u, v, cost=2.0, return_plan=True)      # weights: st.solve_circle(u, v, a, b)
res.cost     # (...,)  OT_h on the circle
res.plan     # Plan1D, K = n + m entries (K = n without weights and with n == m)
res.shift    # (...,)  optimal cut s* (in units of mass), not a shift of the positions
```

Some plan entries can have a weight of about 1e-16, from rounding: keep `plan.w > 1e-12` to list the matches.
`plan.barycentric` averages coordinates as numbers, so it is wrong for matches on both sides of 0. For the signed
displacement of each pair, use `(v[plan.j] - u[plan.i] + 0.5) % 1 - 0.5`.

Projecting points on the sphere onto great circles ({class}`~sliced_transport.SphereToCircle`) gives coordinates in this
convention, and so the spherical sliced Wasserstein distance [^bonet2023spherical]
(`st.spherical_sliced_wasserstein`, {doc}`choose`).

## Methods

`method="auto"` picks the fastest exact method ([details](#cut-formulation-and-algorithms)):

- `"levmed"` (level median): `cost=1` (W1) only.
- `"shift"` (integer shift): uniform weights (`a = b = None`) and $n = m$ only, else a `ValueError`.
- `"dss"` (bisection): the other cases; can be forced for any cost.

All of them work under `jax.jit`.

## Gradients

The optimal cut $s^*$, where the circle is cut to make a line, is searched on detached inputs and carries no gradient.
Position gradients are computed at this fixed cut. For `p = 1`, they are not 0 where points of the two measures coincide,
even for equal measures. As on the line, weight gradients are only meaningful for changes that keep
the total mass.

## Against the uniform measure

{func}`sliced_transport.semidiscrete_w2_uniform_circle` returns $\mathrm{W}_2^2$ between weighted points and the uniform
measure on the circle, in closed form [^bonet2023spherical] ([formula](#semidiscrete-formula)). The weights `a` must sum to
1. For points on the sphere, `st.spherical_sliced_wasserstein_uniform(X)` averages it over great circles.

## Linear circular OT

`st.LinearCircleSolver(p)` replaces the search of the best cut by the cut $s = \sum_i a_i u_i - \sum_j b_j v_j$, with the
coordinates in $[0, 1)$: the difference of the means for weights with sum 1 [^martin2023lcot]. Each matched pair then
costs $h$ of its distance around the circle. This cut comes from matching each cloud to the uniform measure, optimally for
the squared distance. It is used for every `p`, and can differ from the best cut between the two clouds. With random great
circles it gives linear spherical sliced OT [^liu2025linear], `st.linear_spherical_sliced_ot(X, Y)`.

```python
rng = np.random.default_rng(0)
u, v = rng.uniform(size=(10, 200)), rng.uniform(size=(10, 150))
st.LinearCircleSolver(2).solve(u, v).cost                      # (10,)
```

Notebook: [Optimal transport on the circle and the sphere](../tutorials/03_circle_ot.ipynb).

## Details

### Cut formulation and algorithms

Following Delon, Salomon and Sobolevski [^delon2010fast], let $F_\mu$, $F_\nu$ be the
cumulative distribution functions (levels in $[0, M]$, $M$ the total mass) and
lift $\nu$ periodically, $F_\nu^{-1}(t + kM) = F_\nu^{-1}(t) + k$. For a level shift
$s$,

$$
J(s) = \int_0^M h\big(F_\mu^{-1}(t) - F_\nu^{-1}(t + s)\big)\,dt
$$

is a problem on the line, and $\mathrm{OT}_h(\mu, \nu) = \min_s J(s)$,
attained in $[-M, M]$. $J$ is convex and piecewise linear in $s$, with kinks
where a jump level of the rotated $v$ meets a level of $u$. For fixed $s$
the rotated $v$ sequence is a cyclic gather of the sorted $v$ (no re-sort), and
$J(s)$ is evaluated by the same merge as on the line.

Since $h$ is convex and even, $c(x, y) = \min_{k \in \mathbb{Z}} h(x - y + k)$, which is what the algorithms use.

| method | used when | algorithm |
|---|---|---|
| level median (`"levmed"`) | $h(z) = \lvert z\rvert$ (W1), `auto` | $\mathrm{W}_1 = \int_0^1 \lvert F_\mu - F_\nu + s^*\rvert\,dx$ with $-s^*$ a weighted median of $F_\mu - F_\nu$ [^hundrieser2022statistics] |
| integer shift (`"shift"`) | uniform weights, $n = m$, `auto` | all kinks are at multiples of $1/n$, so the search runs exactly over the cyclic shift $k \in [-n, n]$, $J(k/n) = \frac1n\sum_i h(u_{(i)} - v_{(i+k)})$ (lifted), by bisection in $O(\log n)$ evaluations |
| DSS bisection (`"dss"`) | otherwise | fixed `n_iter` bisection of $s$ on $[-M, M]$ driven by the sign of the right derivative $J'_+(s)$ ([^delon2010fast], eqs. 6.3/6.4, generalized from $\lvert z\rvert^p$ to $h$); the minimizer is the kink closest to the middle of the final bracket |

The DSS precision is about $|J'| \cdot 2M / 2^{n_\text{iter}}$; the default
`n_iter` is 55, the number of mantissa bits of float64 plus 3, also for float32 points, or fewer with uniform weights. JAX
without x64 has only float32 and uses 26. The number of iterations is fixed, so
the solver is `jit`-compatible and has no host synchronization. With `"shift"`, `res.shift` is $k/n$ for the optimal
integer shift $k$.

`Solve1DResult.shift` (circle only; `None` on the line) is the optimal cut
$s^*$ in units of mass: the coupling matches level $t$ of `u` with
level $t + s^*$ of the periodically lifted `v`. It carries no gradient.

### Weight gradients

The gradient in the weights is a pair of dual potentials, which the solver builds from the plan. It also works for weights
equal to 0 and for equal weights passed as an array, e.g. `softmax(zeros)`. At a weight equal to 0, adding mass can increase the
cost faster than the gradient says. The potentials are defined up to a constant that
moves between $f$ and $g$.

### Semidiscrete formula

With $x$ sorted in $[0, 1)$, cumulative weights $A_i = a_1 + \dots + a_i$ and $\mu = \sum_i a_i\delta_{x_i}$, $\mathrm{W}_2^2$
to the uniform measure is

$$
\sum_i a_i x_i^2 - \Big(\sum_i a_i x_i\Big)^2 + \sum_i a_i x_i (1 - a_i - 2 A_{i-1}) + \tfrac{1}{12}.
$$

## References

[^liu2025linear]: X. Liu, Y. Bai, R. Díaz Martín, K. Shi, A. Shahbazi, B. A. Landman, C. Chang, S. Kolouri. [Linear Spherical Sliced Optimal Transport: A Fast Metric for Comparing Spherical Data](https://arxiv.org/abs/2411.06055). ICLR 2025.

[^martin2023lcot]: R. Diaz Martin, I. Medri, Y. Bai, X. Liu, K. Yan, G. K. Rohde, S. Kolouri. [LCOT: Linear Circular Optimal Transport](https://arxiv.org/abs/2310.06002). ICLR 2024.

[^bonet2023spherical]: C. Bonet, P. Berg, N. Courty, F. Septier, L. Drumetz, M.-T. Pham. [Spherical Sliced-Wasserstein](https://arxiv.org/abs/2206.08780). ICLR 2023.

[^delon2010fast]: J. Delon, J. Salomon, A. Sobolevski. [Fast Transport Optimization for Monge Costs on the Circle](https://arxiv.org/abs/0902.3527). SIAM Journal on Applied Mathematics 70(7), 2010.

[^hundrieser2022statistics]: S. Hundrieser, M. Klatt, A. Munk. [The Statistics of Circular Optimal Transport](https://arxiv.org/abs/2103.15426). Directional Statistics for Innovative Applications, pages 57-82, Springer, 2022.
